"""Uploads in progress: who is sending what, and whether there is room for more."""
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict

from fastapi import HTTPException


def valid_upload_id(uid) -> bool:
    if not isinstance(uid, str) or len(uid) != 32: return False
    return all(c in "0123456789abcdef" for c in uid.lower())


class UploadSessions:
    def __init__(self, directory: Path, *, ttl_s: float, limits: Dict[str, Any], free_bytes: Callable[[], int]):
        self.directory = directory              # one folder of chunks per upload
        self.ttl_s = ttl_s                      # an upload idle for longer is dropped
        self.limits = limits
        self.free_bytes = free_bytes            # free disk space
        self.by_id: Dict[str, dict] = {}        # upload id -> its size, owner and the chunks received
        self.lock = threading.RLock()           # guards by_id; held for dict updates only, never for large IO
        # Direct uploads in flight per sender (account id, or address for anonymous peers). Only touched
        # on the event loop, so it needs no lock.
        self.direct: Dict[str, int] = {}

    def expire(self):
        now = time.time()
        with self.lock:
            for uid, up in list(self.by_id.items()):
                if up.get("status") == "finalizing": continue
                if now - up.get("last_activity", up.get("created", 0)) > self.ttl_s:
                    try: shutil.rmtree(up["dir"], ignore_errors=True)
                    except Exception: pass
                    del self.by_id[uid]
        try:
            for p in self.directory.iterdir():
                if p.is_dir():
                    if now - p.stat().st_mtime > self.ttl_s: shutil.rmtree(p, ignore_errors=True)
                else:
                    if now - p.stat().st_mtime > self.ttl_s: p.unlink(missing_ok=True)
        except Exception: pass

    def buffered_bytes(self) -> int:
        """Buffered/in-flight bytes of chunked uploads that have not been finalised.

        Supports both legacy in-memory chunk lists (`chunks: [bytes, ...]`) and
        disk-backed chunked upload records (`chunks: int`, `bytes_received: int`).
        """
        total = 0
        for entry in list(self.by_id.values()):
            try:
                chunks = entry.get("chunks")
                if isinstance(chunks, (list, tuple)):
                    total += sum(len(b) for b in chunks)
                else:
                    total += int(entry.get("bytes_received", 0) or 0)
            except Exception:
                total += 0
        return total

    def check_space(self):
        if self.free_bytes() < self.limits["MIN_FREE_DISK_UPLOAD_BYTES"]:
            raise HTTPException(status_code=503, detail="Storage full, try later", headers={"Retry-After": "600"})

    def check_admission(self, total_bytes: int = 0):
        """Called before an upload is accepted. With 20 clients finishing together, unbounded uploads each hold
        ~3x their size on disk (chunks + assembled file + decompressed copy) and filled the disk."""
        now = time.time()
        with self.lock:
            n_open = sum(1 for u in self.by_id.values()
                         if u.get("status") == "finalizing" or (u.get("status") == "open" and now - u.get("last_activity", 0) < 600))
        cap = self.limits["MAX_OPEN_UPLOADS"]
        if cap > 0 and n_open >= cap:
            raise HTTPException(status_code=503, detail="Upload queue full, retry shortly",
                                headers={"Retry-After": "90", "X-Status": "wait"})
        need = self.limits["MIN_FREE_DISK_UPLOAD_BYTES"] + 2 * max(0, int(total_bytes or 0))   # floor + room for this one upload only
        if self.free_bytes() < need:
            raise HTTPException(status_code=503, detail="Storage low, try later", headers={"Retry-After": "300", "X-Status": "wait"})

    def take_direct_slot(self, sender: str) -> bool:
        cap = self.limits["DIRECT_UPLOADS_PER_SENDER"]
        n = self.direct.get(sender, 0)
        if cap > 0 and n >= cap: return False
        self.direct[sender] = n + 1
        return True

    def give_direct_slot(self, sender: str) -> None:
        n = self.direct.get(sender, 0) - 1
        if n > 0: self.direct[sender] = n
        else: self.direct.pop(sender, None)
