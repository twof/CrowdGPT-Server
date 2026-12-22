"""What takes up the disk."""
import os
import shutil
from pathlib import Path
from typing import Any, Dict

from crowdgpt_server.pools.state import PoolState
from crowdgpt_server.uploads.sessions import UploadSessions


def dir_size(path) -> int:
    """Bytes under a directory, hard links counted once."""
    total = 0; seen = set()
    try:
        for root, _d, files in os.walk(str(path)):
            for fn in files:
                try:
                    st = os.lstat(os.path.join(root, fn))
                    if (st.st_dev, st.st_ino) in seen: continue
                    seen.add((st.st_dev, st.st_ino)); total += st.st_size
                except OSError: pass
    except Exception: pass
    return total


class DiskUsage:
    def __init__(self, base: Path, *, checkpoints: Path, deltas: Path, upload_dir: Path, work: Path, uploads: UploadSessions, pools: PoolState,
                 limits: Dict[str, Any], max_checkpoints: int):
        self.base = base
        self.checkpoints = checkpoints
        self.deltas = deltas                # inside checkpoints
        self.upload_dir = upload_dir
        self.work = work
        self.uploads = uploads
        self.pools = pools
        self.limits = limits                # MAX_OPEN_UPLOADS and MIN_FREE_DISK_*
        self.max_checkpoints = max_checkpoints

    def report(self) -> dict:
        gb = lambda n: round(n / 1024**3, 2)
        try: du = shutil.disk_usage(str(self.checkpoints)); free, tot = du.free, du.total
        except Exception: free = tot = 0
        parts = {"pending_deltas": dir_size(self.deltas), "pending_uploads": dir_size(self.upload_dir),
                 "work_tmp": dir_size(self.work), "checkpoints": dir_size(self.checkpoints) - dir_size(self.deltas),
                 "hf_cache": dir_size(self.checkpoints / "hf_cache")}
        with self.uploads.lock: n_up = len(self.uploads.by_id)
        with self.pools.lock:
            n_pd = sum(len(p.get("deltas", {})) for p in self.pools.by_id.values()); n_rp = sum(len(e.get("deltas", [])) for e in self.pools.ready)
        return {"freeGB": gb(free), "totalGB": gb(tot), **{k + "GB": gb(v) for k, v in parts.items()},
                "baseDirTotalGB": gb(dir_size(self.base)), "openUploads": n_up, "deltasInPools": n_pd, "deltasReady": n_rp,
                "limits": {"maxOpenUploads": self.limits["MAX_OPEN_UPLOADS"], "maxCheckpoints": self.max_checkpoints,
                           "minFreeUploadGB": gb(self.limits["MIN_FREE_DISK_UPLOAD_BYTES"]), "minFreeTaskGB": gb(self.limits["MIN_FREE_DISK_TASK_BYTES"])}}
