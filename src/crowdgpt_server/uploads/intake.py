"""Starts a chunked upload: refuses what cannot be a delta for one of the caller's tasks, before any byte is sent."""
import logging
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict, Optional

from fastapi import HTTPException, Request

from crowdgpt_server.auth.dependencies import get_current_user
from crowdgpt_server.auth.store import UserStore
from crowdgpt_server.pools.state import PoolState
from crowdgpt_server.uploads.sessions import UploadSessions

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class UploadLimits:
    direct_bytes: int           # POST /fl/submit; anything larger is sent in chunks
    total_bytes: int
    chunk_bytes: int
    chunks: int
    engram_rows: int            # rows in the model's engram table
    require_q4_engram: bool     # refuse bf16 engram deltas


class UploadIntake:
    def __init__(self, sessions: UploadSessions, *, sizes: UploadLimits, tasks: Dict[str, dict], pools: PoolState,
                 users: UserStore, round_state: Dict[str, Any], submissions: Optional[Any], objects: Optional[Any]):
        self.sessions = sessions
        self.sizes = sizes
        self.tasks = tasks                  # task id -> what its clients were asked to do
        self.pools = pools
        self.users = users
        self.round_state = round_state
        self.submissions = submissions      # the orchestrator's SubmissionService, or None
        self.objects = objects              # the orchestrator's LocalObjectStore, or None

    def begin(self, request: Request, data: dict, client_ip: str, client_key: str) -> dict:
        required = ["taskId", "totalBytes", "chunkSize", "chunks", "checksum", "weightFormat", "hasEngram", "engramSparseCount"]
        for k in required:
            if k not in data: raise HTTPException(status_code=400, detail=f"Missing field: {k}")
        task_id = str(data["taskId"])
        if task_id not in self.tasks: raise HTTPException(status_code=404, detail="Task expired")

        # NEW: fail fast if the submitter is not a member of the task's pool.
        # Without this, an attacker holding one slot could use submit_init to
        # start uploading deltas from other identities. Fail here (before any
        # chunks are accepted) rather than at finalize time, so the attack
        # never wastes server disk or bandwidth.
        _task_meta = self.tasks[task_id]
        with self.pools.lock:
            _pool = self.pools.by_id.get(_task_meta.get("poolId"))
            if not _pool or _pool["status"] != "training" or client_key not in _pool["clients"]:
                log.warning(f"🚫 {client_key}: submit_init for {task_id} rejected — not a pool member")
                raise HTTPException(status_code=403, detail="Not a member of this pool")
        try:
            total_bytes = int(data["totalBytes"]); chunk_size = int(data["chunkSize"])
            chunks = int(data["chunks"]); engram_sparse_count = int(data.get("engramSparseCount", 0) or 0)
        except Exception: raise HTTPException(status_code=400, detail="Invalid numeric init fields")
        if total_bytes <= 0 or total_bytes > self.sizes.total_bytes: raise HTTPException(400, "Invalid totalBytes")
        if chunk_size <= 0 or chunk_size > self.sizes.chunk_bytes: raise HTTPException(400, "Invalid chunkSize")
        if chunks <= 0 or chunks > self.sizes.chunks: raise HTTPException(400, "Invalid chunks")
        if (chunks - 1) * chunk_size >= total_bytes or chunks * chunk_size < total_bytes:
            raise HTTPException(400, "Inconsistent chunks/chunkSize/totalBytes")
        checksum = str(data["checksum"]).lower()
        if len(checksum) != 64 or not all(c in "0123456789abcdef" for c in checksum):
            raise HTTPException(400, "Invalid checksum")
        fmt = str(data.get("weightFormat", "bf16"))
        if fmt not in ("bf16", "fp16", "fp8", "fp32"): raise HTTPException(400, f"Unsupported format: {fmt}")
        has_engram = bool(data.get("hasEngram", False))
        if engram_sparse_count < 0 or engram_sparse_count > self.sizes.engram_rows: raise HTTPException(400, "Invalid engramSparseCount")
        engram_codec = str(data.get("engramCodec") or "bf16").strip().lower()
        if engram_codec not in ("bf16", "q4"):
            raise HTTPException(400, f"Unsupported engram codec: {engram_codec}")
        if has_engram and engram_sparse_count > 0 and engram_codec != "q4" and self.sizes.require_q4_engram:
            raise HTTPException(status_code=426, detail={
                "status": "update_required",
                "reason": "engram_q4_required",
                "detail": "bf16 engram deltas are refused: update client.py (engramCodec=q4)",
                "requires": {"engramCodec": "q4"}})
        self.sessions.check_admission(total_bytes)
        auth_user = get_current_user(request, self.users)
        upload_id = uuid.uuid4().hex
        up_dir = self.sessions.directory / upload_id
        up_dir.mkdir(parents=True, exist_ok=True)
        meta = {"taskId": task_id, "totalBytes": total_bytes, "chunkSize": chunk_size, "chunks": chunks,
            "checksum": checksum, "weightFormat": fmt, "hasEngram": has_engram,
            "engramSparseCount": engram_sparse_count, "engramCodec": engram_codec, "loss": data.get("loss"),
            "localSteps": data.get("localSteps"), "tokensProcessed": data.get("tokensProcessed"),
            "optimizerSteps": data.get("optimizerSteps"), "accum": data.get("accum"),
            "loraRank": data.get("loraRank"), "isDelta": data.get("isDelta", True),
            "crossCheckUsed": data.get("crossCheckUsed", False),
            "actualSeed": data.get("actualSeed"), "actualSteps": data.get("actualSteps"),
            "actualBatchSize": data.get("actualBatchSize"),
            "actualOptimizer": data.get("actualOptimizer"),
            "paradigm": data.get("paradigm") or "backprop",
            "dilocoInner": data.get("dilocoInner") or 0,
            "ticketId": data.get("ticketId"),
            "checksum": checksum,
            "receipt": data.get("receipt"),
            "receiptSig": data.get("receiptSig"),
            "clientPubkey": data.get("clientPubkey") or request.headers.get("X-Client-Pubkey")}
        with self.sessions.lock:
            self.sessions.by_id[upload_id] = {"dir": up_dir, "created": time.time(), "last_activity": time.time(),
                "status": "open", "client_key": client_key, "client_ip": client_ip,
                "user_uuid": auth_user["uuid"] if auth_user else None,
                "chunks": chunks, "chunk_size": chunk_size, "total_bytes": total_bytes,
                "checksum": checksum, "meta": meta, "received": set(),
                "chunk_sizes": {}, "bytes_received": 0}
        if self.submissions is not None:
            try:
                self.submissions.begin_upload(client_key, upload_id=upload_id,
                    expected_bytes=total_bytes, chunk_size=chunk_size, chunks=chunks,
                    ticket_id=data.get("ticketId"), content_sha256=checksum,
                    ttl_s=self.sessions.ttl_s)
            except Exception as e:
                log.warning(f"⚠️ upload persist failed: {e}")
        response = {"uploadId": upload_id, "chunkSize": chunk_size, "chunks": chunks,
                    "totalBytes": total_bytes}
        if self.objects is not None:
            try:
                key = f"deltas/r{self.round_state['current_round']}/{client_key.replace(':', '_')}/{upload_id}.bin"
                response["object"] = self.objects.grant_put(
                    key, checksum, expires_s=self.sessions.ttl_s).as_dict()
                with self.sessions.lock:
                    self.sessions.by_id[upload_id]["object_key"] = key
            except Exception as e:
                log.warning(f"⚠️ object grant failed: {e}")
        return response
