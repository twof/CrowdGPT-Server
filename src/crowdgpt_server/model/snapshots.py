"""Fixed bf16 copies of the live weights, on disk, so a download never mixes two model steps."""
import gc
import logging
import os
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import torch

from crowdgpt_server.model.state import ModelState

log = logging.getLogger(__name__)


@dataclass(eq=False)
class WeightSnapshot:
    step: int
    model_path: Optional[str]       # None once the file is deleted
    engram_path: Optional[str]
    refs: int = 0                   # downloads that are reading it
    evicted: bool = False           # delete the files when the last of those ends


class WeightSnapshots:
    def __init__(self, directory: Path, *, model: ModelState, lock: Any, ring_max: int, free_disk: Callable[[], int],
                 drop_cache: Callable[[Any], None], trim_heap: Callable[[], float]):
        self.directory = directory
        self.model = model
        self.lock = lock
        self.ring_max = ring_max        # how many steps to keep
        self.free_disk = free_disk
        self.drop_cache = drop_cache
        self.trim_heap = trim_heap
        self.current: Optional[WeightSnapshot] = None       # the newest, until an aggregation makes it stale
        self.by_step: Dict[int, WeightSnapshot] = {}

    def for_step(self, step: Optional[int] = None) -> Optional[WeightSnapshot]:
        """The snapshot of `step` if it is still kept, so all members of a pool train from the same
        weights. Otherwise one of the live weights, or None if that cannot be made."""
        with self.lock:
            pinned = self._kept(step)
            if pinned is not None: return pinned
            if self.current is None or self.current.model_path is None or self.current.step != self.model.step:
                if not self.publish(): return None
            return self._kept(step) or self.current

    def holds(self, step: int) -> bool:
        return int(step) in self.by_step

    def publish(self) -> bool:
        """Copy the live weights to disk. Hold the lock."""
        if self.model.weights is None: return False
        step = int(self.model.step)
        # On reset/rollback, discard snapshots from invalidated future or same steps.
        for old_step in [s for s in self.by_step if s >= step]:
            self._unlink(self.by_step.pop(old_step))
        if self.ring_max <= 1 and ((self.current is not None and self.current.model_path is not None) or self.by_step):
            self._drop_all()
            gc.collect(); self.trim_heap()
        snap = self._write(step)
        if snap is None: return False
        self.current = self.by_step[step] = snap
        while len(self.by_step) > self.ring_max:
            oldest = min(self.by_step)
            if oldest == step: break
            self._unlink(self.by_step.pop(oldest))
        return True

    def release(self) -> None:
        """The live weights changed: the next download needs a new snapshot. Hold the lock."""
        if not ((self.current is not None and self.current.model_path is not None) or (self.ring_max <= 1 and self.by_step)): return
        if self.ring_max <= 1: self._drop_all()
        self.current = None
        gc.collect(); self.trim_heap()

    def restore(self, step: int) -> bool:
        """Put the weights of `step` back into the live model, if they are still kept."""
        snap = self.by_step.get(int(step))
        if snap is None or not snap.model_path or not os.path.exists(snap.model_path): return False
        if not self._read_into(snap.model_path, self.model.weights): return False
        if self.model.engram_weights is not None and snap.engram_path and os.path.exists(snap.engram_path):
            self._read_into(snap.engram_path, self.model.engram_weights)
        return True

    def acquire(self, snap: WeightSnapshot) -> bool:
        """Keep the files of `snap` until `let_go`. False if they are already gone."""
        with self.lock:
            if snap.evicted or not snap.model_path: return False
            snap.refs += 1
            return True

    def let_go(self, snap: WeightSnapshot) -> None:
        with self.lock:
            snap.refs = max(0, snap.refs - 1)
            if snap.refs == 0 and snap.evicted: self._unlink(snap)

    def sweep(self, now: float) -> int:
        """Delete files that no snapshot uses and that are over 30 minutes old. Returns how many."""
        if not self.directory.exists(): return 0
        with self.lock:
            used = {p for s in [self.current, *self.by_step.values()] if s is not None for p in (s.model_path, s.engram_path) if p}
        n = 0
        for f in self.directory.iterdir():
            try:
                if f.is_file() and str(f) not in used and now - f.stat().st_mtime > 1800:
                    f.unlink(); n += 1
            except Exception:
                pass
        return n

    def _kept(self, step: Optional[int]) -> Optional[WeightSnapshot]:
        snap = self.by_step.get(int(step)) if step is not None else None
        return snap if snap is not None and snap.model_path is not None else None

    def _drop_all(self) -> None:
        if self.current is not None: self._unlink(self.current)
        for old in self.by_step.values(): self._unlink(old)
        self.current = None
        self.by_step.clear()

    def _unlink(self, snap: WeightSnapshot) -> None:
        """Mark a snapshot evicted, and delete its files unless a download still reads them."""
        snap.evicted = True
        if snap.refs > 0: return
        for path in (snap.model_path, snap.engram_path):
            if path:
                try: os.unlink(path)
                except Exception: pass
        snap.model_path = snap.engram_path = None

    def _write(self, step: int) -> Optional[WeightSnapshot]:
        """About 24 MB of RAM while writing, and none afterwards."""
        model_t, engram_t = self.model.weights, self.model.engram_weights
        need_bytes = int(model_t.numel()) * 2 + (int(engram_t.numel()) * 2 if engram_t is not None else 0)
        min_free = max(need_bytes * 2, 4 * 1024**3)
        if self.free_disk() < min_free:
            log.warning(f"⚠️ Low disk for bf16 weight snapshot ({self.free_disk() / 1024**3:.1f} GB free)")
            return None
        self.directory.mkdir(parents=True, exist_ok=True)
        nonce = secrets.token_hex(6)
        mp = self.directory / f"snap_s{step}_{nonce}_model.bf16"
        ep = (self.directory / f"snap_s{step}_{nonce}_engram.bf16") if engram_t is not None else None
        try:
            self._write_tensor(mp, model_t)
            if ep is not None: self._write_tensor(ep, engram_t)
        except Exception as e:
            for p in (mp, ep):
                if p is not None:
                    try: p.unlink(missing_ok=True)
                    except Exception: pass
            log.warning(f"⚠️ Disk bf16 weight snapshot failed: {e}")
            return None
        return WeightSnapshot(step, str(mp), str(ep) if ep is not None else None)

    def _write_tensor(self, path: Path, tensor: torch.Tensor, chunk_elems: int = 4_000_000) -> None:
        tmp = Path(str(path) + ".tmp")
        flat = tensor.detach().reshape(-1)
        n = int(flat.numel())
        fdatasync = getattr(os, "fdatasync", None) or getattr(os, "fsync", None)
        fadvise = getattr(os, "posix_fadvise", None)
        dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
        dirty = 0
        try:
            with open(tmp, "wb") as f:
                fd = f.fileno()
                for i in range(0, n, chunk_elems):
                    c = flat[i:i + chunk_elems].to(dtype=torch.bfloat16).contiguous()
                    raw = c.view(torch.uint16).numpy().tobytes()
                    f.write(raw)
                    dirty += len(raw)
                    del c, raw
                    if dirty >= 128 * 1024 * 1024:
                        f.flush()
                        if fdatasync is not None:
                            try: fdatasync(fd)
                            except Exception: pass
                        if fadvise is not None and dontneed is not None:
                            try: fadvise(fd, 0, f.tell(), dontneed)
                            except Exception: pass
                        dirty = 0
                f.flush()
                if fdatasync is not None:
                    try: fdatasync(fd)
                    except Exception: pass
                self.drop_cache(fd)
            os.replace(tmp, path)
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass
            raise

    def _read_into(self, path: str, target: torch.Tensor, chunk_elems: int = 4_000_000) -> bool:
        """Restore a resident fp32 weight tensor from a disk bf16 snapshot in bounded 16 MB chunks."""
        flat = target.view(-1)
        n = int(flat.numel())
        with open(path, "rb") as f:
            off = 0
            while off < n:
                take = min(chunk_elems, n - off)
                raw = f.read(take * 2)
                if len(raw) < take * 2:
                    return False
                c = torch.frombuffer(bytearray(raw), dtype=torch.uint16).view(torch.bfloat16).to(dtype=flat.dtype)
                flat[off:off + take].copy_(c)
                del c, raw
                off += take
            self.drop_cache(f.fileno())
        return True
