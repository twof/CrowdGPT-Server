"""How much memory is left, and giving freed memory back to the system."""
import ctypes
import logging
import os
from typing import TYPE_CHECKING, Optional

from crowdgpt_server.pools.state import PoolState

try: import psutil
except ImportError: psutil = None

if TYPE_CHECKING:       # these modules are handed functions of this one
    from crowdgpt_server.model.snapshots import WeightSnapshots
    from crowdgpt_server.model.streaming import WeightStreams
    from crowdgpt_server.uploads.sessions import UploadSessions

log = logging.getLogger(__name__)

CGROUP_DIR = "/sys/fs/cgroup"
PROC_CGROUP = "/proc/self/cgroup"


def rss_mb() -> float:
    """Resident set size in MB — the number an OOM actually measures."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass  # no /proc outside Linux (macOS dev machines); psutil covers it below
    if psutil is not None:
        return psutil.Process().memory_info().rss / (1024.0 * 1024.0)
    return 0.0


def drop_page_cache(path_or_fd, sync: bool = False) -> None:
    """Advise the Linux kernel to drop file pages from the page cache.

    In Docker/cgroup containers, file pages from multi-GB checkpoints, bf16
    snapshots, safetensors uploads, EMA files, and the outer-momentum memmap
    count toward cgroup `memory.current`. On Linux, `POSIX_FADV_DONTNEED`
    silently ignores dirty pages, so write paths pass ``sync=True`` to
    `fdatasync` before advising eviction.
    """
    fadvise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    fdatasync = getattr(os, "fdatasync", None) or getattr(os, "fsync", None)
    if fadvise is None or dontneed is None:
        return
    try:
        if isinstance(path_or_fd, int):
            if sync and fdatasync is not None:
                fdatasync(path_or_fd)
            fadvise(path_or_fd, 0, 0, dontneed)
            return
        mode = "r+b" if sync else "rb"
        try:
            _f = open(path_or_fd, mode)
        except OSError:
            _f = open(path_or_fd, "rb")
        with _f:
            fd = _f.fileno()
            if sync and fdatasync is not None:
                fdatasync(fd)
            fadvise(fd, 0, 0, dontneed)
    except Exception:
        pass


def cgroup_available_gb() -> Optional[float]:
    """Return available RAM in GiB inside a Linux cgroup v2 or v1 container, or None."""
    cands = []
    # cgroup v2: walk from process cgroup path up to /sys/fs/cgroup
    try:
        v2_dirs = []
        if os.path.exists(PROC_CGROUP):
            with open(PROC_CGROUP, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split(":", 2)
                    if len(parts) == 3 and parts[0] == "0" and parts[1] == "":
                        rel = parts[2].lstrip("/")
                        cur = os.path.join(CGROUP_DIR, rel) if rel else CGROUP_DIR
                        while True:
                            v2_dirs.append(cur)
                            if os.path.normpath(cur) == CGROUP_DIR:
                                break
                            parent = os.path.dirname(cur)
                            if parent == cur:
                                break
                            cur = parent
                        break
        if CGROUP_DIR not in v2_dirs and os.path.exists(f"{CGROUP_DIR}/memory.max"):
            v2_dirs.append(CGROUP_DIR)
        for d in v2_dirs:
            max_p = os.path.join(d, "memory.max")
            cur_p = os.path.join(d, "memory.current")
            if not (os.path.exists(max_p) and os.path.exists(cur_p)):
                continue
            raw_max = open(max_p, "r", encoding="utf-8").read().strip()
            if not raw_max or raw_max == "max":
                continue
            limit = int(raw_max)
            if limit <= 0 or limit >= (1 << 60):
                continue
            current = int(open(cur_p, "r", encoding="utf-8").read().strip())
            reclaimable = 0
            stat_p = os.path.join(d, "memory.stat")
            if os.path.exists(stat_p):
                with open(stat_p, "r", encoding="utf-8") as sf:
                    for sline in sf:
                        sp = sline.split()
                        if len(sp) == 2 and sp[0] == "inactive_file":
                            reclaimable = int(sp[1])
                            break
            used = max(0, current - reclaimable)
            cands.append(max(0.0, (limit - used) / (1024.0 ** 3)))
    except Exception:
        pass
    # cgroup v1 fallback
    try:
        lim_p = f"{CGROUP_DIR}/memory/memory.limit_in_bytes"
        use_p = f"{CGROUP_DIR}/memory/memory.usage_in_bytes"
        if os.path.exists(lim_p) and os.path.exists(use_p):
            limit = int(open(lim_p, "r", encoding="utf-8").read().strip())
            if 0 < limit < (1 << 60):
                usage = int(open(use_p, "r", encoding="utf-8").read().strip())
                reclaimable = 0
                stat_p = f"{CGROUP_DIR}/memory/memory.stat"
                if os.path.exists(stat_p):
                    with open(stat_p, "r", encoding="utf-8") as sf:
                        stats = {}
                        for sline in sf:
                            sp = sline.split()
                            if len(sp) == 2:
                                stats[sp[0]] = int(sp[1])
                        reclaimable = stats.get("total_inactive_file", stats.get("inactive_file", 0))
                used = max(0, usage - reclaimable)
                cands.append(max(0.0, (limit - used) / (1024.0 ** 3)))
    except Exception:
        pass
    return min(cands) if cands else None


def available_gb() -> float:
    """Available RAM in GiB, respecting host, Linux cgroup v1/v2, and CROWDGPT_MEM_LIMIT_GB."""
    cands = []
    if psutil is not None:
        try:
            cands.append(psutil.virtual_memory().available / (1024.0 ** 3))
        except Exception:
            pass
    if not cands:
        try:
            with open('/proc/meminfo') as f:
                for line in f:
                    if line.startswith('MemAvailable:'):
                        cands.append(int(line.split()[1]) / (1024.0 * 1024.0))
                        break
        except Exception:
            pass
    cg = cgroup_available_gb()
    if cg is not None:
        cands.append(cg)
    try:
        env_lim = float(os.getenv("CROWDGPT_MEM_LIMIT_GB", "0") or 0)
        if env_lim > 0:
            cands.append(max(0.0, env_lim - rss_mb() / 1024.0))
    except Exception:
        pass
    return min(cands) if cands else 999.0


def mem_guard(min_gb: float, context: str) -> bool:
    """Whether there is room for `min_gb` more. Logs the answer, naming what it is for."""
    avail = available_gb()
    if avail < min_gb:
        log.warning(f"⚠️ Memory guard: '{context}' needs ~{min_gb:.1f} GB, only {avail:.1f} GB free — SKIPPING")
        return False
    log.info(f"✅ Memory guard: '{context}' has {avail:.1f} GB free (need {min_gb:.1f} GB)")
    return True


class MemoryMonitor:
    """Trims the heap at round boundaries, and logs what may be holding on to memory."""

    def __init__(self, pools: PoolState):
        self.pools = pools
        self.uploads: Optional["UploadSessions"] = None
        self.snapshots: Optional["WeightSnapshots"] = None
        self.streams: Optional["WeightStreams"] = None
        self.last_rss = 0.0

    def watch(self, *, uploads: "UploadSessions", snapshots: "WeightSnapshots", streams: "WeightStreams") -> None:
        """Include these in the report. They are built with trim_heap, so they cannot be constructor arguments."""
        self.uploads, self.snapshots, self.streams = uploads, snapshots, streams

    def trim_heap(self) -> float:
        """Return freed arenas to the OS instead of keeping them in the heap.

        A round boundary allocates and drops several full-model buffers: a delta read
        is ~1.3 GB raw plus ~1.3 GB converted plus a 2.5 GB fp32 view, and a
        checkpoint save is another 2.5 GB fp32. CPython frees them and glibc keeps the
        arena, so VmRSS ratchets a few GB per round while the live heap stays flat —
        which is how a 2.5 GB model walks into OOM after three rounds. malloc_trim(0)
        releases the free tops back to the kernel. Returns the RSS afterwards, in MB.
        """
        try: ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception: pass      # musl / non-Linux
        return self.report("trim")

    def report(self, stage: str) -> float:
        """One line per round boundary: RSS, its delta, container headroom, and retainers."""
        rss = rss_mb()
        delta, self.last_rss = rss - self.last_rss, rss
        uploads, snapshots, streams = self.uploads, self.snapshots, self.streams
        log.info("📈 memory %s: RSS %.0f MB (delta %+.0f MB), avail=%.1f GB, uploads=%d buffered=%.0f MB, pools=%d, snaps=%d, serving=%d",
                 stage, rss, delta, available_gb(), len(uploads.by_id) if uploads else 0,
                 uploads.buffered_bytes() / (1024.0 * 1024.0) if uploads else 0.0,
                 len(self.pools.by_id), len(snapshots.by_step) if snapshots else 0, streams.serving if streams else 0)
        return rss
