"""Finishes an upload: joins its chunks, checks them and hands the delta over for processing."""
import hashlib
import json
import logging
import os
import shutil
import threading
import time
import traceback
from typing import Any, Callable, Dict, Optional

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse

from crowdgpt_server.auth.dependencies import get_client_key
from crowdgpt_server.auth.store import UserStore
from crowdgpt_server.client_ip import get_client_ip
from crowdgpt_server.uploads.owners import assert_owner, caller_owns, upload_owner
from crowdgpt_server.uploads.sessions import UploadSessions

log = logging.getLogger(__name__)

RESULT_TTL_S = 1800


def _entry_response(entry):
    if entry.get("result") is not None: return JSONResponse(entry["result"])
    return JSONResponse({"detail": entry.get("error_detail")}, status_code=entry.get("error_status", 500))


class UploadFinalizer:
    def __init__(self, sessions: UploadSessions, *, users: UserStore, submissions: Optional[Any], objects: Optional[Any],
                 process: Callable[..., Any], already_submitted: Callable[[str, Optional[str]], bool],
                 duplicate_response: Callable[[str, str], dict], limits: Dict[str, Any]):
        self.sessions = sessions
        self.users = users
        self.submissions = submissions              # the orchestrator's SubmissionService, or None
        self.objects = objects                      # the orchestrator's LocalObjectStore, or None
        self.process = process                      # checks a delta and stores it in its pool
        self.already_submitted = already_submitted
        self.duplicate_response = duplicate_response
        self.limits = limits
        # Async finalize registry: uploadId -> {"done": bool, "result": dict|None,
        #   "error_status": int, "error_detail": object, "finished_at": float,
        #   "owner_uuid": str|None, "owner_key": str|None}
        # Success stores a terminal (done) entry. Failures store NON-terminal error
        # entries (done=False + error fields): the failed upload reverts to "open" with
        # its chunks intact, so a later async finalize clears the entry and respawns.
        # A proxied finalize is cut by the proxy timeout (~100s, HTTP 524) while the
        # coordinator keeps working. Answering 202 and letting the client poll the
        # stored outcome keeps the heavy processing but moves the wait off the
        # proxied request; the synchronous path below is unchanged for older clients.
        self.results: Dict[str, dict] = {}
        # Bounds background finalizes (one assembled multi-GB file each, held across the
        # async slot wait) at the same concurrency the sync upload lane allows.
        self.slots = threading.BoundedSemaphore(max(1, limits["MAX_CONCURRENT_UPLOADS"]))

    def purge(self):
        """Drop finished entries past TTL. Takes sessions.lock: callers invoke it
        outside the lock while finalize threads insert under it."""
        now = time.time()
        with self.sessions.lock:
            for _id in [k for k, v in self.results.items()
                        if (v.get("done") or v.get("error_status") is not None)
                        and now - v.get("finished_at", now) > RESULT_TTL_S]:
                self.results.pop(_id, None)

    def start(self, request: Request, data: dict, upload_id: str):
        """Register + spawn finalize processing. Returns 202 while it runs, or the
        terminal replay when this upload already finished."""
        self.purge()
        client_key = get_client_key(request)
        with self.sessions.lock:
            entry = self.results.get(upload_id)
            up = self.sessions.by_id.get(upload_id)
        if entry is not None:
            # The registry is not a capability: only the upload's owner may read or
            # respawn its entry (404 for anyone else — no existence oracle).
            _ou, _ok = entry.get("owner_uuid"), entry.get("owner_key")
            if _ou is None and _ok is None and up is not None:
                _ou, _ok = upload_owner(up)
            if not caller_owns(request, self.users, _ou, _ok):
                return JSONResponse({"detail": "Unknown uploadId"}, status_code=404)
            if entry.get("done"): return _entry_response(entry)
            if entry.get("error_status") is None:
                return JSONResponse({"status": "finalizing"}, status_code=202)
            with self.sessions.lock:  # errored entries are non-terminal: clear and respawn below
                self.results.pop(upload_id, None)
        if up is None:
            # Database lookup outside self.sessions.lock: it runs SQLite I/O under the store lock.
            if self.submissions is not None:
                _replay = self.submissions.get_upload_result(upload_id, client_key=client_key)
                if _replay is not None: return JSONResponse(_replay)
            if data.get("taskId") and self.already_submitted(client_key, str(data["taskId"])):
                return JSONResponse(self.duplicate_response("already_submitted", client_key))
            raise HTTPException(404, "Unknown uploadId")
        # Ownership is validated BEFORE registering/spawning: a third party who knows
        # the uploadId must not be able to poison the victim's entry (the spawn thread
        # would store its own 403 as the upload's outcome).
        assert_owner(up, request, self.users)
        with self.sessions.lock:
            if self.results.get(upload_id) is not None:
                return JSONResponse({"status": "finalizing"}, status_code=202)
            up = self.sessions.by_id.get(upload_id)
            if up is None: raise HTTPException(404, "Unknown uploadId")
            if up.get("status") == "finalizing":
                return JSONResponse({"status": "finalizing"}, status_code=202)
            if up.get("status") != "open": raise HTTPException(409, "Upload not open")
            # Bound background finalizes BEFORE assembly (each holds an assembled
            # multi-GB file): beyond the budget, fail fast instead of spawning.
            if not self.slots.acquire(blocking=False):
                raise HTTPException(503, "Server busy", headers={"Retry-After": "30"})
            # Register pending and flip the status under the same lock so a racing
            # sync finalize or chunk upload cannot process the upload twice.
            self.results[upload_id] = {"done": False, "owner_uuid": up.get("user_uuid"),
                                       "owner_key": up.get("client_key")}
            up["status"] = "finalizing"; up["last_activity"] = time.time()
        try:
            threading.Thread(target=self._run, args=(request, data, upload_id),
                             daemon=True, name=f"crowd-finalize-{upload_id[:8]}").start()
        except Exception:
            self.slots.release()
            with self.sessions.lock:
                self.results.pop(upload_id, None)
                _cur = self.sessions.by_id.get(upload_id)
                if _cur is not None and _cur.get("status") == "finalizing": _cur["status"] = "open"
            raise HTTPException(503, "Server busy", headers={"Retry-After": "30"})
        return JSONResponse({"status": "finalizing"}, status_code=202)

    def _run(self, request: Request, data: dict, upload_id: str):
        # Errors are stored NON-terminal (done=False + error fields): finalize's
        # finally reverts the upload to "open" with its chunks intact, so the upload is
        # retryable — a later async finalize clears the errored entry and respawns, and
        # the poll surfaces the error immediately instead of a stale terminal replay.
        try:
            try:
                result = self.finalize(request, data, upload_id, slot_wait_s=self.limits["UPLOAD_SLOT_WAIT_ASYNC_S"],
                                       claimed=True)
                if isinstance(result, JSONResponse):  # finalize replayed a stored outcome
                    try: payload = json.loads(bytes(result.body))
                    except Exception: payload = {"status": "success"}
                else:
                    payload = result
                if isinstance(payload, dict) and payload.get("duplicate") and \
                        payload.get("reason") in ("round_ended_during_upload", "stale_round"):
                    # The async slot wait outlasts the round: surface a retryable
                    # 503 (retry next round) instead of a success-shaped duplicate the
                    # client cannot act on.
                    raise HTTPException(status_code=503,
                                        detail={"reason": payload["reason"],
                                                "message": "Round ended during upload; retry next round"},
                                        headers={"Retry-After": "120"})
                entry = {"done": True, "result": payload, "finished_at": time.time()}
            except HTTPException as e:
                entry = {"done": False, "result": None, "error_status": e.status_code,
                         "error_detail": e.detail, "finished_at": time.time()}
            except Exception as e:
                log.error(f"❌ Async finalize failed for {upload_id}: {e}")
                entry = {"done": False, "result": None, "error_status": 500,
                         "error_detail": f"Finalize failed: {e}", "finished_at": time.time()}
            with self.sessions.lock:
                _prev = self.results.get(upload_id) or {}
                entry.setdefault("owner_uuid", _prev.get("owner_uuid"))
                entry.setdefault("owner_key", _prev.get("owner_key"))
                self.results[upload_id] = entry
        finally:
            self.slots.release()

    def status(self, upload_id: str, request: Request, task_id: Optional[str] = None):
        """Poll outcome for an async finalize: stored result/error, 202 while running, else 404/replay."""
        self.purge()
        client_key = get_client_key(request)
        with self.sessions.lock:
            entry = self.results.get(upload_id)
            up = self.sessions.by_id.get(upload_id)
        if entry is not None:
            # Only the upload's owner may read its entry — 404 for anyone else, so the
            # poll cannot be used as a cross-client read or existence oracle.
            _ou, _ok = entry.get("owner_uuid"), entry.get("owner_key")
            if _ou is None and _ok is None and up is not None:
                _ou, _ok = upload_owner(up)
            if not caller_owns(request, self.users, _ou, _ok):
                return JSONResponse({"detail": "Unknown uploadId"}, status_code=404)
            if entry.get("done") or entry.get("error_status") is not None:
                return _entry_response(entry)
            return JSONResponse({"status": "finalizing"}, status_code=202)
        if self.submissions is not None:
            _replay = self.submissions.get_upload_result(upload_id, client_key=client_key)
            if _replay is not None: return JSONResponse(_replay)
        if up is not None:
            if not caller_owns(request, self.users, *upload_owner(up)):
                return JSONResponse({"detail": "Unknown uploadId"}, status_code=404)
            return JSONResponse({"status": "finalizing"}, status_code=202)
        if task_id and self.already_submitted(client_key, str(task_id)):
            return JSONResponse(self.duplicate_response("already_submitted", client_key))
        return JSONResponse({"detail": "Unknown uploadId"}, status_code=404)

    def finalize(self, request: Request, data: dict, upload_id: str, slot_wait_s: Optional[float] = None,
                         claimed: bool = False):
        # claimed=True: the async starter already flipped the upload to "finalizing"
        # under self.sessions.lock when it registered the pending entry, so the open-check
        # below must not re-refuse the starter's own thread.
        if self.submissions is not None:
            _replay = self.submissions.get_upload_result(upload_id, client_key=get_client_key(request))
            if _replay is not None:
                log.info(f"♻️ replaying finalized upload {upload_id}")
                return JSONResponse(_replay)
        if data.get("objectKey") and self.objects is not None:
            with self.sessions.lock:
                up = self.sessions.by_id.get(upload_id)
            if not up: raise HTTPException(404, "Unknown uploadId")
            if up.get("status") != "open" and not claimed: raise HTTPException(409, "Upload not open")
            assert_owner(up, request, self.users)
            object_key = up.get("object_key")
            if not object_key or data["objectKey"] != object_key:
                raise HTTPException(400, {"reason": "object_key_mismatch"})
            expected = str(up.get("checksum") or "").lower()
            if len(expected) != 64:
                raise HTTPException(400, {"reason": "object_hash_missing"})
            if not self.objects.verify_file(str(object_key), expected):
                raise HTTPException(400, {"reason": "object_hash_mismatch"})
            client_ip = get_client_ip(request)
            client_key = up.get("client_key") or get_client_key(request)
            up["status"] = "finalizing"; up["last_activity"] = time.time()
            try:
                result = self.process(str(self.objects.path_for(str(object_key))),
                                      client_ip, client_key, request, up["meta"], slot_wait_s=slot_wait_s)
                if self.submissions is not None:
                    try: self.submissions.complete_upload(upload_id, result)
                    except Exception as e: log.warning(f"⚠️ finalize result persist failed: {e}")
                self.objects.delete(str(object_key))
                with self.sessions.lock:
                    self.sessions.by_id.pop(upload_id, None)
                try: shutil.rmtree(up["dir"], ignore_errors=True)
                except Exception: pass
                return result
            finally:
                with self.sessions.lock:
                    current = self.sessions.by_id.get(upload_id)
                    if current and current.get("status") == "finalizing":
                        current["status"] = "open"
        with self.sessions.lock:
            up = self.sessions.by_id.get(upload_id)
            if not up:
                # A retried finalize after a lost response: the upload is gone once
                # completed, so replay from the pool when the client names its task.
                _fb_task = data.get("taskId")
                if _fb_task and self.already_submitted(get_client_key(request), str(_fb_task)):
                    log.info(f"♻️ finalize retry for completed upload {upload_id}; replaying already_submitted")
                    return self.duplicate_response("already_submitted", get_client_key(request))
                raise HTTPException(404, "Unknown uploadId")
            if up.get("status") != "open" and not claimed: raise HTTPException(409, "Upload not open")
            assert_owner(up, request, self.users)
            if len(up["received"]) != up["chunks"]: raise HTTPException(400, "Missing chunks")
            up["status"] = "finalizing"; up["last_activity"] = time.time()
        client_ip = get_client_ip(request)
        client_key = up.get("client_key") or get_client_key(request)
        compressed_path = self.sessions.directory / f"{upload_id}_compressed.bin.gz"
        completed = False
        try:
            h = hashlib.sha256(); total = 0
            with open(compressed_path, 'wb') as out:
                for i in range(up["chunks"]):
                    part = up["dir"] / f"part_{i:06d}.bin"
                    if not part.exists(): raise HTTPException(400, f"Missing chunk {i}")
                    with open(part, 'rb') as inp:
                        while True:
                            b = inp.read(4 * 1024 * 1024)
                            if not b: break
                            total += len(b)
                            if total > up["total_bytes"]: raise HTTPException(400, "Too large")
                            out.write(b); h.update(b)
            if total != up["total_bytes"]: raise HTTPException(400, "Size mismatch")
            if h.hexdigest() != up["checksum"]: raise HTTPException(400, "Checksum mismatch")
            result = self.process(str(compressed_path), client_ip, client_key, request, up["meta"], slot_wait_s=slot_wait_s)
            completed = True
            if self.submissions is not None:
                try: self.submissions.complete_upload(upload_id, result)
                except Exception as e: log.warning(f"⚠️ finalize result persist failed: {e}")
            return result
        except HTTPException: raise
        except Exception as e:
            log.error(f"❌ Finalize failed: {e}")
            traceback.print_exc()
            raise HTTPException(400, f"Finalize failed: {e}")
        finally:
            try:
                if os.path.exists(compressed_path): os.unlink(compressed_path)
            except Exception: pass
            with self.sessions.lock:
                up2 = self.sessions.by_id.get(upload_id)
                if up2:
                    if completed:
                        try: shutil.rmtree(up2["dir"], ignore_errors=True)
                        except Exception: pass
                        del self.sessions.by_id[upload_id]
                    else:
                        up2["status"] = "open"; up2["last_activity"] = time.time()
