"""The outer optimizer's momentum: the velocity carried from one aggregation to the next (DiLoCo).

The server never holds a mean of the deltas, so it keeps sum(eff * delta) here. See outer_step.py
for the arithmetic.
"""
import json
import logging
import mmap
import os
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import numpy as np
import torch

from crowdgpt_server.outer_step import resolve_momentum
from crowdgpt_server.pools.sizing import LEGACY_CLIENT_LR

log = logging.getLogger(__name__)


class OuterMomentum:
    def __init__(self, path: Path, *, model_size: int, config: Dict[str, Any], default: float, wte_default: float,
                 cross_check: Dict[str, Any], step_tokens: int, mem_guard: Callable[[float, str], bool],
                 free_disk: Callable[[], int], disk_reserve: int, drop_cache: Callable[..., None]):
        self.path = path
        self.model_size = model_size
        self.wte_end = _embedding_end(config, model_size)
        self.default = default
        self.wte_default = wte_default
        self.cross_check = cross_check
        self.step_tokens = step_tokens
        self.mem_guard = mem_guard
        self.free_disk = free_disk
        self.disk_reserve = disk_reserve        # bytes that must stay free next to the buffer
        self.drop_cache = drop_cache
        self.velocity: Optional[torch.Tensor] = None    # a view of the file; None until `buffer` opens it
        self.wte_zeroed = False                 # the embedding part is known to be all zeros
        self._file: Optional[np.memmap] = None

    def beta(self) -> float:
        """Configured outer momentum for the round, re-read each time: ``CROWDGPT_OUTER_MOMENTUM`` or the default."""
        raw = os.getenv("CROWDGPT_OUTER_MOMENTUM")
        return resolve_momentum(raw if (raw is not None and raw != "") else self.default)

    def wte_beta(self) -> float:
        """Outer momentum for the leading ``wte`` embedding slice.

        Set env ``CROWDGPT_WTE_OUTER_MOMENTUM`` to ``"inherit"`` (or ``"same"``) to match `beta`.
        """
        raw = os.getenv("CROWDGPT_WTE_OUTER_MOMENTUM")
        if raw is not None and raw.strip().lower() in ("inherit", "same"):
            return self.beta()
        return resolve_momentum(raw if (raw is not None and raw != "") else self.wte_default)

    def buffer(self) -> Optional[torch.Tensor]:
        """The carried gradient, memory-mapped to disk instead of held in RAM. None if there is no room for it.

        The kernel keeps its pages in cache while memory is free and evicts them after writeback
        when it is not, so holding it costs reclaimable page cache rather than 2.45 GiB of
        anonymous resident memory, which could starve the memory guard of the following rounds
        and silently skip aggregation.

        The buffer survives restarts under an unchanged schedule, and automatically re-zeros if
        ``momentum``, ``TARGET_LR``, or ``ONLINE_STEP_TOKENS`` changed so stale velocity from an
        older LR/momentum regime cannot overshoot the new one.
        """
        if self.velocity is not None:
            return self.velocity
        size_bytes = self.model_size * 4
        need = size_bytes / (1024 ** 3)
        if not self.mem_guard(0.3, "outer momentum buffer (disk-backed)"):
            return None
        if self.free_disk() < size_bytes + self.disk_reserve:
            log.warning(f"⚠️ Outer momentum disabled this round: {need:.2f} GB buffer "
                        f"would eat into the disk reserve")
            return None
        schedule = self._schedule()
        need_zero = (not self.path.exists()) or (self.path.stat().st_size != size_bytes)
        if not need_zero:
            previous = None
            try:
                if self._meta.exists():
                    previous = json.loads(self._meta.read_text(encoding="utf-8"))
            except Exception:
                previous = None
            if previous != schedule:
                need_zero = True
                log.info(f"🔄 Outer momentum schedule changed ({previous} → {schedule}); "
                         f"zeroing {self.path.name} to drop stale velocity")
        if need_zero:
            try:
                # truncate() leaves a sparse file: logical zeros, no 2.45 GB of writes
                with open(self.path, "wb") as f:
                    f.truncate(size_bytes)
            except Exception as e:
                log.warning(f"⚠️ Outer momentum disabled this round: cannot create "
                            f"{self.path.name}: {e}")
                return None
            log.info(f"💾 Outer momentum buffer: {self.path.name} "
                     f"({need:.2f} GiB on disk, zeroed)")
        try:
            self._meta.write_text(json.dumps(schedule, sort_keys=True), encoding="utf-8")
        except Exception as e:
            log.warning(f"⚠️ Could not write {self._meta.name}: {e}")
        try:
            self._file = np.memmap(self.path, dtype=np.float32, mode="r+", shape=(self.model_size,))
            self.velocity = torch.from_numpy(self._file)
        except Exception as e:
            log.warning(f"⚠️ Outer momentum disabled this round: mmap failed: {e}")
            return None
        self.wte_zeroed = need_zero
        return self.velocity

    def reset(self, why: str = "") -> None:
        """The weights were replaced, so the velocity belongs to a trajectory that no longer exists."""
        self.velocity = self._file = None
        self.wte_zeroed = False
        try:
            if self.path.exists(): self.path.unlink()
            if self._meta.exists(): self._meta.unlink()
        except Exception as e:
            log.warning(f"could not remove {self.path.name}{' ' + why if why else ''}: {e}")

    def flush(self) -> None:
        if self._file is not None:
            try: self._file.flush()
            except Exception: pass

    def evict(self) -> None:
        """Flush the buffer to disk, unmap its PTEs, and evict its page cache. It stays usable.

        Calling `posix_fadvise(DONTNEED)` alone does NOT release dirty or actively
        mapped `np.memmap` pages from Linux cgroup `memory.current` / VmRSS.
        Flushing (`msync`), then advising `MADV_DONTNEED` on the underlying
        `MAP_SHARED` mapping, then `fdatasync` + `POSIX_FADV_DONTNEED` returns the
        multi-GB backing pages to the OS while keeping the tensor handle valid.
        """
        self.flush()
        try:
            dontneed = getattr(mmap, "MADV_DONTNEED", None)
            backing = getattr(self._file, "_mmap", None)
            if dontneed is not None and backing is not None and hasattr(backing, "madvise"):
                backing.madvise(dontneed)
        except Exception:
            pass
        self.drop_cache(self.path, sync=True)

    @property
    def _meta(self) -> Path:
        return self.path.with_suffix(".meta.json")

    def _schedule(self) -> dict:
        """What the stored velocity depends on."""
        beta = round(float(self.beta()), 6)
        sig = {
            "momentum": beta,
            "target_lr": float(self.cross_check.get("TARGET_LR", LEGACY_CLIENT_LR)),
            "online_step_tokens": int(self.step_tokens),
        }
        if self.wte_end > 0:
            wte = round(float(self.wte_beta()), 6)
            if abs(wte - beta) > 1e-9:
                sig["wte_momentum"] = wte
        return sig


def _embedding_end(config: Dict[str, Any], model_size: int) -> int:
    """End offset of the leading tied ``wte`` table inside the flat base parameter vector.

    Returns 0 when ``model_size <= vocabSize * dim`` (e.g. tiny synthetic unit-test models)
    so decoupled ``wte`` momentum only activates on real full-model layouts.
    """
    try:
        n_wte = int(config.get("vocabSize", 0)) * int(config.get("dim", 0))
    except Exception:
        return 0
    return n_wte if (0 < n_wte < model_size) else 0
