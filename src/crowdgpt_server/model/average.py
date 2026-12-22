"""A moving average of the weights, kept on disk and never in memory. It is steadier than the live weights,
so it is what evaluations and releases can use."""
import json
import logging
import math
import os
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch

from crowdgpt_server.model.state import ModelState

log = logging.getLogger(__name__)


class WeightAverage:
    def __init__(self, directory: Path, *, model: ModelState, model_size: int, decay: float, min_dt: float, online: bool,
                 mem_guard: Callable[[float, str], bool], free_disk: Callable[[], int], disk_reserve: int,
                 drop_cache: Callable[..., None], chunk: int = 4_000_000):
        self.path = directory / "ema_weights.f32"
        self.engram_path = directory / "ema_engram.f32"
        self.model = model
        self.model_size = model_size
        self.default_decay = decay
        self.default_min_dt = min_dt
        self.online = online
        self.mem_guard = mem_guard
        self.free_disk = free_disk
        self.disk_reserve = disk_reserve        # bytes that must stay free next to the files
        self.drop_cache = drop_cache
        self.chunk = chunk                      # parameters in memory at a time
        self.updates = 0
        self.step = 0                           # model step of the last update
        self.pending = 0.0                      # share of an outer step applied since then
        self._ready = False
        self._has_engram = False

    def decay(self) -> float:
        """Configured per-outer-step weight EMA decay in ``[0.0, 0.9999]`` (0 disables EMA)."""
        raw = os.getenv("CROWDGPT_WEIGHT_EMA_DECAY")
        src = raw if (raw is not None and raw != "") else self.default_decay
        try:
            val = float(src)
        except (TypeError, ValueError):
            return 0.0
        if not math.isfinite(val) or val <= 0.0:
            return 0.0
        return min(0.9999, val)

    def min_dt(self) -> float:
        """Minimum accumulated effective step fraction before streaming an EMA disk pass (0 = every step)."""
        raw = os.getenv("CROWDGPT_WEIGHT_EMA_MIN_DT")
        src = raw if (raw is not None and raw != "") else self.default_min_dt
        try:
            val = float(src)
        except (TypeError, ValueError):
            return 0.5
        if not math.isfinite(val) or val <= 0.0:
            return 0.0
        return min(4.0, val)

    def load_counters(self) -> bool:
        """Restore persisted EMA counters from disk at boot without touching/seeding weight files."""
        if not self.path.exists():
            return False
        try:
            if self.path.stat().st_size != self.model_size * 4:
                return False
            if self._meta.exists():
                m = json.loads(self._meta.read_text(encoding="utf-8"))
                self.updates = int(m.get("updates") or 0)
                self.step = int(m.get("step") or 0)
                self.pending = float(m.get("pending_dt") or 0.0)
            eng_n = int(self.model.engram_weights.numel()) if self.model.engram_weights is not None else 0
            self._has_engram = bool(eng_n > 0 and self.engram_path.exists() and self.engram_path.stat().st_size == eng_n * 4)
            self._ready = True
            return True
        except Exception as e:
            log.warning(f"⚠️ Could not read EMA metadata on startup: {e}")
            return False

    def update(self, step_fraction: float, step_now: int) -> Optional[float]:
        """Stream-update disk EMA weights in bounded chunks (~16 MB working set, zero mmap RSS).

        In online mode, accumulates small per-pool ``step_fraction`` increments and only runs the
        full disk pass once ``pending >= min_dt()`` (default 0.5 effective steps,
        ~25M tokens / ~10 pools), cutting SSD wear & I/O by ~10x with exact ``decay ** pending``.
        Hold the aggregation lock, but not ``shard_lock`` or ``weights_lock``.
        """
        decay = self.decay()
        if decay <= 0.0:
            return None
        if not self._ready_files():
            return None
        dt = max(1e-6, min(1.0, float(step_fraction)))
        pending_dt = self.pending + dt
        min_dt = self.min_dt() if self.online else 0.0
        if min_dt > 0.0 and pending_dt + 1e-9 < min_dt:
            self.pending = pending_dt
            return None
        d_eff = float(decay) ** pending_dt
        alpha = 1.0 - d_eff
        try:
            self._stream(self.path, self.model.weights, d_eff, alpha)
            if self._has_engram and self.model.engram_weights is not None:
                self._stream(self.engram_path, self.model.engram_weights, d_eff, alpha)
            self.updates += 1
            self.step = int(step_now)
            self.pending = 0.0
            try:
                self._meta.write_text(
                    json.dumps({"decay": decay, "step": int(step_now), "updates": self.updates, "pending_dt": 0.0}),
                    encoding="utf-8",
                )
            except Exception:
                pass
            return d_eff
        except Exception as e:
            log.warning(f"⚠️ Weight EMA update failed: {e}")
            return None

    def available(self) -> bool:
        return self.path.exists() and self.path.stat().st_size == self.model_size * 4

    def copy_to_model(self) -> bool:
        """Overwrite the live weights. Hold weights_lock."""
        return self._read_into(self.path, self.model.weights)

    def copy_engram_to_model(self) -> bool:
        return self.model.engram_weights is not None and self._read_into(self.engram_path, self.model.engram_weights)

    def reset(self) -> None:
        """Start over: the weights it followed were replaced."""
        self._ready = False
        self._has_engram = False
        self.updates = 0
        self.step = 0
        self.pending = 0.0
        for p in (self.path, self.engram_path, self._meta):
            try:
                if p.exists():
                    p.unlink()
            except Exception as e:
                log.warning(f"could not remove {p.name}: {e}")

    @property
    def _meta(self) -> Path:
        return self.path.with_suffix(".meta.json")

    def _ready_files(self) -> bool:
        """Lazy-init disk EMA files (pure chunked file I/O, zero permanent mmap / 0 GB resident RAM)."""
        eng_n = int(self.model.engram_weights.numel()) if self.model.engram_weights is not None else 0
        need_create_m = (not self.path.exists()) or (self.path.stat().st_size != self.model_size * 4)
        need_create_e = (eng_n > 0) and ((not self.engram_path.exists()) or (self.engram_path.stat().st_size != eng_n * 4))
        if self._ready and not need_create_m and not need_create_e:
            return True
        need_bytes = (self.model_size + eng_n) * 4
        if not self.mem_guard(0.3, "weight EMA buffer (disk-backed)"):
            return False
        if (need_create_m or need_create_e) and self.free_disk() < need_bytes + self.disk_reserve:
            log.warning(f"⚠️ Weight EMA disabled: {need_bytes / 2**30:.2f} GB disk buffer would eat into reserve")
            return False
        try:
            if need_create_m:
                self._seed(self.path, self.model.weights)
                self.updates = 0
                self.pending = 0.0
                log.info(f"💾 Weight EMA seeded from step {self.model.step}: {self.path.name} ({self.model_size * 4 / 2**30:.2f} GiB on disk, streamed I/O)")
            elif not self._ready and self._meta.exists():
                try:
                    m = json.loads(self._meta.read_text(encoding="utf-8"))
                    self.updates = int(m.get("updates") or 0)
                    self.step = int(m.get("step") or 0)
                    self.pending = float(m.get("pending_dt") or 0.0)
                except Exception:
                    pass
            if eng_n > 0:
                if need_create_e:
                    self._seed(self.engram_path, self.model.engram_weights)
                self._has_engram = True
            else:
                self._has_engram = False
            self._ready = True
            return True
        except Exception as e:
            log.warning(f"⚠️ Weight EMA unavailable: {e}")
            self._ready = False
            self._has_engram = False
            return False

    def _seed(self, path: Path, src: torch.Tensor) -> None:
        """Write ``src`` as flat little-endian fp32 to ``path`` via chunked I/O (no mmap, ~16 MB peak RAM)."""
        n = int(src.numel())
        flat = src.detach().reshape(-1)
        tmp = path.with_suffix(".f32.tmp")
        fdatasync = getattr(os, "fdatasync", None) or getattr(os, "fsync", None)
        fadvise = getattr(os, "posix_fadvise", None)
        dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
        dirty = 0
        with open(tmp, "wb") as f:
            fd = f.fileno()
            for i in range(0, n, self.chunk):
                j = min(n, i + self.chunk)
                raw = flat[i:j].to(device="cpu", dtype=torch.float32).numpy().astype("<f4", copy=False).tobytes()
                f.write(raw)
                dirty += len(raw)
                if dirty >= 256 * 1024 * 1024:
                    f.flush()
                    if fdatasync is not None:
                        try: fdatasync(fd)
                        except Exception: pass
                    if fadvise is not None and dontneed is not None:
                        try: fadvise(fd, 0, j * 4, dontneed)
                        except Exception: pass
                    dirty = 0
            f.flush()
            self.drop_cache(fd, sync=True)
        os.replace(tmp, path)

    def _stream(self, path: Path, src: torch.Tensor, d_eff: float, alpha: float) -> None:
        """In-place chunked sequential EMA update on a disk fp32 file (zero mmap, <=256 MB page cache)."""
        flat = src.detach().reshape(-1)
        n = int(flat.numel())
        fdatasync = getattr(os, "fdatasync", None) or getattr(os, "fsync", None)
        fadvise = getattr(os, "posix_fadvise", None)
        dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
        dirty = 0
        with open(path, "r+b") as f:
            fd = f.fileno()
            for i in range(0, n, self.chunk):
                j = min(n, i + self.chunk)
                nbytes = (j - i) * 4
                off = i * 4
                f.seek(off)
                raw = f.read(nbytes)
                if len(raw) < nbytes:
                    raise RuntimeError(f"short read on {path.name} at {off}: got {len(raw)} of {nbytes}")
                ema_c = torch.from_numpy(np.frombuffer(raw, dtype="<f4").copy())
                ema_c.mul_(d_eff).add_(flat[i:j].to(device="cpu", dtype=torch.float32), alpha=alpha)
                f.seek(off)
                f.write(ema_c.numpy().astype("<f4", copy=False).tobytes())
                del ema_c, raw
                dirty += nbytes
                if dirty >= 256 * 1024 * 1024:
                    f.flush()
                    if fdatasync is not None:
                        try: fdatasync(fd)
                        except Exception: pass
                    if fadvise is not None and dontneed is not None:
                        try: fadvise(fd, 0, off + nbytes, dontneed)
                        except Exception: pass
                    dirty = 0
            f.flush()
            self.drop_cache(fd, sync=True)

    def _read_into(self, path: Path, dst: torch.Tensor) -> bool:
        """Stream a flat little-endian float32 file into ``dst`` in bounded ~16 MB chunks."""
        flat = dst.detach().reshape(-1)
        n = int(flat.numel())
        if not path.exists() or path.stat().st_size != n * 4:
            return False
        fadvise = getattr(os, "posix_fadvise", None)
        dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
        with open(path, "rb") as f:
            fd = f.fileno()
            for i in range(0, n, self.chunk):
                j = min(n, i + self.chunk)
                nbytes = (j - i) * 4
                raw = f.read(nbytes)
                if len(raw) < nbytes:
                    return False
                arr = torch.from_numpy(np.frombuffer(raw, dtype="<f4").copy())
                flat[i:j].copy_(arr.to(dtype=flat.dtype))
                del arr, raw
                if fadvise is not None and dontneed is not None:
                    try: fadvise(fd, i * 4, nbytes, dontneed)
                    except Exception: pass
            self.drop_cache(fd)
        return True
