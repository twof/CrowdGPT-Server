"""The model on disk: the latest checkpoint, one per step, and the state that goes with them."""
import gc
import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import numpy as np
import torch

from crowdgpt_server.model.state import ModelState
from crowdgpt_server.model.stats import RunStats

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelFiles:
    """Where the checkpoints are, and how many float32 parameters each kind holds."""
    directory: Path
    latest: Path
    engram_latest: Path
    size: int
    engram_size: int


class Checkpoints:
    def __init__(self, files: ModelFiles, *, model: ModelState, stats: RunStats, config: Dict[str, Any], keep: int,
                 drop_cache: Callable[[Any], None], trim_heap: Callable[[], float]):
        self.files = files
        self.state_file = files.directory / "global_state.json"
        self.model = model
        self.stats = stats
        self.config = config
        self.keep = keep                # how many step checkpoints to keep
        self.drop_cache = drop_cache
        self.trim_heap = trim_heap
        self.saved_step: Optional[int] = None       # step of the last `save` by this process

    def load_state(self) -> None:
        if not self.state_file.exists():
            log.warning("⚠️ global_state.json not found. Starting fresh."); return
        try:
            with open(self.state_file, 'r', encoding='utf-8') as f: state = json.load(f)
            self.model.step = state.get("globalStep", 0)
            totals, lora = self.stats.totals, self.stats.lora
            if "globalStats" in state:
                totals.clear(); totals.update(state["globalStats"])
                totals["lossHistory"] = totals.get("lossHistory", [])[-100:]
            if "loraStats" in state:
                lora.clear(); lora.update(state["loraStats"])
            log.info(f"✅ Loaded state → step {self.model.step}, tokens {totals.get('totalTokens', 0):,}")
        except Exception as e: log.error(f"❌ Failed to parse global_state.json: {e}")

    def save_state(self) -> None:
        try:
            state_data = {"globalStep": self.model.step, "savedAt": datetime.now(timezone.utc).isoformat(),
                "modelSize": self.files.size, "engramParams": self.files.engram_size, "modelConfig": self.config,
                "globalStats": self.stats.totals, "loraStats": self.stats.lora}
            temp_file = self.state_file.with_suffix('.tmp')
            with open(temp_file, 'w', encoding='utf-8') as f: json.dump(state_data, f, indent=2)
            os.replace(temp_file, self.state_file)
        except Exception as e: log.error(f"❌ Failed to save global_state.json: {e}")

    def load_model(self) -> bool:
        path, size = self.files.latest, self.files.size
        if not path.exists():
            log.warning("⚠️ model_latest.bin not found. Weights will be random."); return False
        try:
            file_bytes = path.stat().st_size
            if file_bytes != size * 4:
                log.error(f"❌ model_latest.bin corrupted: expected {size}, got {file_bytes // 4}")
                return False
            if self.model.weights is not None:
                self.model.weights = None
                gc.collect(); self.trim_heap()
            # np.fromfile already returns a fresh owned writable ndarray — no .copy() (saves 2.63 GB peak!)
            buf = np.fromfile(path, dtype=np.float32)
            if len(buf) == size:
                self.model.weights = torch.from_numpy(buf)
                del buf
                self.drop_cache(path)
                log.info("✅ Loaded base model weights"); return True
            log.error(f"❌ model_latest.bin corrupted: expected {size}, got {len(buf)}")
        except Exception as e: log.error(f"❌ Failed to load base model weights: {e}")
        return False

    def load_engram(self) -> bool:
        path, size = self.files.engram_latest, self.files.engram_size
        if not path.exists():
            log.warning("⚠️ engram_latest.bin not found. Engram will be random."); return False
        try:
            file_bytes = path.stat().st_size
            if file_bytes != size * 4:
                log.error(f"❌ engram_latest.bin corrupted: expected {size}, got {file_bytes // 4}")
                return False
            if self.model.engram_weights is not None:
                self.model.engram_weights = None
                gc.collect(); self.trim_heap()
            buf = np.fromfile(path, dtype=np.float32)
            if len(buf) == size:
                self.model.engram_weights = torch.from_numpy(buf)
                del buf
                self.drop_cache(path)
                log.info("✅ Loaded engram weights"); return True
            log.error(f"❌ engram_latest.bin corrupted: expected {size}, got {len(buf)}")
        except Exception as e: log.error(f"❌ Failed to load engram weights: {e}")
        return False

    def save_model(self) -> None:
        try:
            temp_file = self.files.latest.with_suffix('.tmp')
            self._write(temp_file, self.model.weights, self.files.size)
            gc.collect(); self.trim_heap(); os.replace(temp_file, self.files.latest)
        except Exception as e: log.error(f"❌ Failed to save base model weights: {e}")

    def save_engram(self) -> None:
        try:
            temp_file = self.files.engram_latest.with_suffix('.tmp')
            self._write(temp_file, self.model.engram_weights, self.files.engram_size)
            gc.collect(); self.trim_heap(); os.replace(temp_file, self.files.engram_latest)
        except Exception as e: log.error(f"❌ Failed to save engram weights: {e}")

    def save(self) -> None:
        """Write the state and the latest checkpoint."""
        self.save_state(); self.save_model(); self.save_engram()
        self.saved_step = int(self.model.step)

    def save_step(self) -> None:
        """Write a checkpoint for this step, make it the latest one, and delete the oldest."""
        directory, step = self.files.directory, self.model.step
        try:
            # Step files may be hard links of *_latest.bin; writing them in place would truncate the
            # only good checkpoint, so write a new file and rename it over the old name.
            fp = directory / f"model_step_{step}.bin"
            self._write(fp.with_suffix('.bin.tmp'), self.model.weights, self.files.size)
            os.replace(fp.with_suffix('.bin.tmp'), fp)
            fp_eng = directory / f"engram_step_{step}.bin"
            self._write(fp_eng.with_suffix('.bin.tmp'), self.model.engram_weights, self.files.engram_size)
            os.replace(fp_eng.with_suffix('.bin.tmp'), fp_eng)
            gc.collect(); self.trim_heap()
            if not (_link(fp, self.files.latest) and _link(fp_eng, self.files.engram_latest)):
                self.save_model(); self.save_engram()      # filesystem without hard links: old behaviour
            with open(directory / f"model_step_{step}.json", 'w', encoding='utf-8') as f:
                json.dump({"globalStep": step, "savedAt": datetime.now(timezone.utc).isoformat(),
                           "modelSize": self.files.size, "engramParams": self.files.engram_size}, f, indent=2)
            files = sorted([f for f in directory.iterdir() if f.name.startswith("model_step_") and f.suffix == ".bin"],
                           key=lambda f: int(f.stem.split("_")[2]))
            while len(files) > self.keep:
                old = files.pop(0); old.unlink()
                old_eng = directory / old.name.replace("model_", "engram_")
                if old_eng.exists(): old_eng.unlink()
                meta = directory / f"{old.stem}.json"
                if meta.exists(): meta.unlink()
        except Exception as e: log.error(f"❌ checkpoint: {e}")

    def ensure_rollback_point(self) -> None:
        f = self.files
        ok = (f.latest.exists() and f.engram_latest.exists()
              and f.latest.stat().st_size == f.size * 4
              and f.engram_latest.stat().st_size == f.engram_size * 4)
        if not ok:
            log.info("💾 Writing pre-round rollback point"); self.save_model(); self.save_engram()

    def _write(self, path: Path, weights: torch.Tensor, n: int) -> None:
        """Write float32 weights in pieces, and keep them out of the page cache."""
        fdatasync = getattr(os, "fdatasync", None) or getattr(os, "fsync", None)
        fadvise = getattr(os, "posix_fadvise", None)
        dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
        with open(path, 'wb') as f:
            fd = f.fileno()
            for idx, i in enumerate(range(0, n, 10_000_000), 1):
                weights[i:i+10_000_000].cpu().float().numpy().tofile(f)
                if idx % 3 == 0:
                    f.flush()
                    if fdatasync is not None:
                        try: fdatasync(fd)
                        except Exception: pass
                    if fadvise is not None and dontneed is not None:
                        try: fadvise(fd, 0, f.tell(), dontneed)
                        except Exception: pass
            f.flush()
            if fdatasync is not None:
                try: fdatasync(fd)
                except Exception: pass
            self.drop_cache(fd)


def _link(src: Path, dst: Path) -> bool:
    """dst becomes a hard link to src (atomic replace). Saves one full copy (4 GB) per step."""
    tmp = Path(str(dst) + ".lnk")
    try:
        try: tmp.unlink()
        except FileNotFoundError: pass
        os.link(src, tmp); os.replace(tmp, dst)
        return True
    except Exception:
        try: tmp.unlink()
        except Exception: pass
        return False
