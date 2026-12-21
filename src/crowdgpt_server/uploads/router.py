"""The /fl/submit routes: a client sends its delta in one request, or in chunks that it can resume."""
import hashlib
import logging
import os
import tempfile
import time
from typing import Optional

from fastapi import APIRouter, HTTPException, Request
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect

from crowdgpt_server.auth.dependencies import Users, banned_reason, get_client_key, remember_signing_key, user_id_from_key
from crowdgpt_server.client_ip import get_client_ip
from crowdgpt_server.dependencies import Orch, Versions
from crowdgpt_server.geo.dependencies import Live
from crowdgpt_server.uploads.dependencies import Finalizer, Intake, Lane, Sessions
from crowdgpt_server.uploads.owners import assert_owner
from crowdgpt_server.uploads.sessions import valid_upload_id

log = logging.getLogger(__name__)
router = APIRouter()


@router.post("/fl/submit")
async def submit_delta(request: Request, orch: Orch, versions: Versions, live: Live, uploads: Sessions, intake: Intake,
                       finalizer: Finalizer, lane: Lane):
    _reason = banned_reason(request)
    if _reason: raise HTTPException(status_code=403, detail=_reason)
    _gate = versions.check(request)
    if _gate is not None: return _gate
    if live.round_state.get("is_aggregating", False):
        raise HTTPException(status_code=503, detail="Server aggregating", headers={"Retry-After": "120"})
    client_ip = get_client_ip(request)
    client_key = get_client_key(request)
    remember_signing_key(orch, client_key, request)
    live.active[client_key] = time.time()
    uploads.check_space()
    # The ticket is inside the body, so it can only be checked once the whole body is on disk.
    # Admit before reading: refuse an oversized body from its Content-Length, and cap the direct
    # uploads one sender holds at once. The client switches to the chunked path on 413/429.
    try: declared = int(request.headers.get("content-length") or 0)
    except ValueError: declared = 0
    if declared > intake.sizes.direct_bytes:
        raise HTTPException(status_code=413, detail="Too large; use /fl/submit/init")
    sender = user_id_from_key(client_key) or client_ip
    if not uploads.take_direct_slot(sender):
        raise HTTPException(status_code=429, detail="Too many direct uploads at once; use /fl/submit/init",
                            headers={"Retry-After": "30"})
    temp_compressed = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".bin.gz") as tmp_file:
            temp_compressed = tmp_file.name
        size = 0
        try:
            with open(temp_compressed, 'wb') as f:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > intake.sizes.direct_bytes:
                        raise HTTPException(status_code=413, detail="Too large; use /fl/submit/init")
                    f.write(chunk)
        except ClientDisconnect:
            raise HTTPException(status_code=499, detail="Client disconnected during upload")
        if size == 0: raise HTTPException(status_code=400, detail="Empty upload")
        return await lane.run(finalizer.process, temp_compressed, client_ip, client_key, request, None)
    finally:
        uploads.give_direct_slot(sender)
        if temp_compressed and os.path.exists(temp_compressed):
            try: os.unlink(temp_compressed)
            except Exception: pass


@router.post("/fl/submit/init")
async def submit_init(request: Request, orch: Orch, versions: Versions, live: Live, uploads: Sessions, intake: Intake, lane: Lane):
    _reason = banned_reason(request)
    if _reason: raise HTTPException(status_code=403, detail=_reason)
    _gate = versions.check(request)
    if _gate is not None: return _gate
    if live.round_state.get("is_aggregating", False):
        raise HTTPException(status_code=503, detail="Server aggregating", headers={"Retry-After": "120"})
    client_ip = get_client_ip(request)
    client_key = get_client_key(request)
    remember_signing_key(orch, client_key, request)
    live.active[client_key] = time.time()
    uploads.check_space()
    try: data = await request.json()
    except ClientDisconnect: raise HTTPException(status_code=499, detail="Client disconnected before init body")
    except Exception: raise HTTPException(status_code=400, detail="Invalid JSON")
    # Validation takes pools.lock and uploads.lock (threading locks); keep them off the event loop.
    return await lane.run(intake.begin, request, data, client_ip, client_key)


@router.post("/fl/submit/chunk")
async def submit_chunk(request: Request, orch: Orch, users: Users, uploads: Sessions, uploadId: str, index: int):
    _reason = banned_reason(request)
    if _reason: raise HTTPException(status_code=403, detail=_reason)
    if not valid_upload_id(uploadId): raise HTTPException(400, "Invalid uploadId")
    with uploads.lock:
        up = uploads.by_id.get(uploadId)
        if not up: raise HTTPException(404, "Unknown uploadId")
        if up.get("status") != "open": raise HTTPException(409, "Upload not open")
        if index < 0 or index >= up["chunks"]: raise HTTPException(400, "Chunk out of range")
        assert_owner(up, request, users)
        up_dir = up["dir"]; up["last_activity"] = time.time()
        chunk_limit = up["chunk_size"]
    part_tmp = up_dir / f"part_{index:06d}.tmp"
    part_final = up_dir / f"part_{index:06d}.bin"
    h = hashlib.sha256(); size = 0
    try:
        with open(part_tmp, 'wb') as f:
            try:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > chunk_limit: raise HTTPException(413, "Chunk larger than declared chunkSize")
                    f.write(chunk); h.update(chunk)
            except ClientDisconnect:
                raise HTTPException(status_code=499, detail="Client disconnected during chunk upload")
        if size == 0: raise HTTPException(400, "Empty chunk")
        expected_sha = request.headers.get("X-Chunk-Sha256")
        if expected_sha and expected_sha.lower() != h.hexdigest():
            raise HTTPException(400, "Checksum mismatch")
        try:
            os.replace(part_tmp, part_final)
        except FileNotFoundError:
            # Concurrent retry for the same (uploadId, index) already won the race
            # and renamed the file. If the resulting .bin looks right, treat this
            # request as a successful duplicate instead of a 500.
            if not (part_final.exists() and part_final.stat().st_size == size):
                raise
            with uploads.lock:
                up = uploads.by_id.get(uploadId)
                if up:
                    old = up["chunk_sizes"].get(index, 0)
                    up["chunk_sizes"][index] = size
                    up["bytes_received"] = up["bytes_received"] - old + size
                    up["received"].add(index)
                    up["last_activity"] = time.time()
            return {"ok": True, "index": index, "size": size, "duplicate": True,
                    "receivedChunks": len(up["received"]) if up else 0,
                    "totalChunks": up["chunks"] if up else 0}
        with uploads.lock:
            up = uploads.by_id.get(uploadId)
            if not up: raise HTTPException(404, "Unknown uploadId")
            old = up["chunk_sizes"].get(index, 0)
            if up["bytes_received"] - old + size > up["total_bytes"]:
                part_final.unlink(missing_ok=True)
                raise HTTPException(413, "Upload larger than declared totalBytes")
            up["chunk_sizes"][index] = size
            up["bytes_received"] = up["bytes_received"] - old + size
            up["received"].add(index); up["last_activity"] = time.time()
        if orch is not None:
            try: orch.submission.mark_chunk(uploadId, index, size=size)
            except Exception as e: log.warning(f"⚠️ chunk persist failed: {e}")
        return {"ok": True, "index": index, "size": size,
                "receivedChunks": len(up["received"]), "totalChunks": up["chunks"]}
    finally:
        try:
            if part_tmp.exists(): part_tmp.unlink()
        except Exception: pass


@router.post("/fl/submit/finalize")
async def submit_finalize(request: Request, live: Live, finalizer: Finalizer, lane: Lane):
    _reason = banned_reason(request)
    if _reason: raise HTTPException(status_code=403, detail=_reason)
    if live.round_state.get("is_aggregating", False):
        raise HTTPException(status_code=503, detail="Round ended; retry next round", headers={"Retry-After": "120"})
    try: data = await request.json()
    except ClientDisconnect: raise HTTPException(status_code=499, detail="Client disconnected before finalize body")
    except Exception: raise HTTPException(400, "Invalid JSON")
    upload_id = data.get("uploadId")
    if not valid_upload_id(upload_id): raise HTTPException(400, "Invalid uploadId")
    if data.get("async"):
        # Registering/spawning is a dict write + thread start — keep it off the bounded
        # upload executor so a burst of heavy submits cannot delay the 202.
        return await run_in_threadpool(finalizer.start, request, data, upload_id)
    # Assembling and hashing the upload reads up to several GB; do it in a worker thread.
    return await lane.run(finalizer.finalize, request, data, upload_id)


@router.get("/fl/submit/status")
async def submit_status(request: Request, finalizer: Finalizer, uploadId: str, taskId: Optional[str] = None):
    _reason = banned_reason(request)
    if _reason: raise HTTPException(status_code=403, detail=_reason)
    if not valid_upload_id(uploadId): raise HTTPException(400, "Invalid uploadId")
    # The poll must answer while the coordinator is busy: never queue it behind
    # whole-delta processing on the bounded upload executor.
    return await run_in_threadpool(finalizer.status, uploadId, request, taskId)
