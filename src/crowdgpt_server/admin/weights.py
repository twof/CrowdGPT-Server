"""Replaces the live weights with others: a checkpoint, the moving average, a published commit, or a fresh start.

Everything that belongs to the old weights (momentum, average, held-out loss) is dropped with them.
Admin routes run on worker threads, so each replacement takes the locks an aggregation takes."""
import gc
import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, List

import numpy as np
import torch
from fastapi import HTTPException

from crowdgpt_server.aggregation.budget import RoundBudget
from crowdgpt_server.aggregation.momentum import OuterMomentum
from crowdgpt_server.dataset.chunks import ChunkSchedule
from crowdgpt_server.dataset.state import DatasetState
from crowdgpt_server.evaluation.ratchet import LossRatchet
from crowdgpt_server.model.average import WeightAverage
from crowdgpt_server.model.checkpoints import Checkpoints
from crowdgpt_server.model.norm import WeightNorm, flat_norm
from crowdgpt_server.model.snapshots import WeightSnapshots
from crowdgpt_server.model.state import ModelState
from crowdgpt_server.model.stats import RunStats, no_lora, no_totals
from crowdgpt_server.pools.state import PoolState

log = logging.getLogger(__name__)

PIECE = 10_000_000      # parameters written at a time


@dataclass(frozen=True)
class Promotion:
    norm_before: float
    norm_after: float
    engram: bool        # whether the engram had an average too


@dataclass(kw_only=True)
class WeightAdmin:
    model: ModelState
    checkpoints: Checkpoints
    momentum: OuterMomentum
    average: WeightAverage
    snapshots: WeightSnapshots
    ratchet: LossRatchet
    budget: RoundBudget
    weight_norm: WeightNorm
    stats: RunStats
    round_state: dict
    dataset: DatasetState
    chunks: ChunkSchedule
    pools: PoolState
    tickets: dict                               # client key -> its open task ticket
    init_weights: Callable[[], torch.Tensor]    # the base weights of a new run
    fetch: Callable[[str, str], str]            # downloads (filename, revision) from Hugging Face, returns the path
    persist_round: Callable[[str], Any]
    queue_lock: Any                             # AggregationQueue.lock. Lock order: this, shard_lock, weights_lock
    shard_lock: Any
    weights_lock: Any
    stats_lock: Any
    drop_cache: Callable[[Any], None]
    trim_heap: Callable[[], Any]

    def reload(self, step: int = -1) -> None:
        """Load the checkpoint of `step`, or the latest with -1."""
        with self.shard_lock:
            self._refuse_during_aggregation()
            with self.weights_lock:
                if step == -1: self.checkpoints.load_state(); self.checkpoints.load_model(); self.checkpoints.load_engram()
                else: self._load_step(step)
                self.momentum.reset("on reload")     # momentum from the replaced weights would push the reloaded ones
                self.average.reset()
                self.ratchet.forget()
                self.checkpoints.save()

    def promote_average(self) -> Promotion:
        """Make the moving average the live weights."""
        if not self.average.available():
            raise HTTPException(404, "EMA weights file missing or size mismatch")
        if self.model.weights is None:
            raise HTTPException(400, "Model weights not loaded")
        with self.queue_lock:
            with self.shard_lock:
                self._refuse_during_aggregation()
                with self.weights_lock:
                    norm_before = flat_norm(self.model.weights)
                    if not self.average.copy_to_model():
                        raise HTTPException(500, "Failed to read EMA base weights")
                    engram = self.average.copy_engram_to_model()
                    norm_after = flat_norm(self.model.weights)
                    self.momentum.reset("on promote_ema")
                    self.average.pending = 0.0
                    gc.collect(); self.trim_heap()
                self.snapshots.release()
                self.ratchet.forget()
            self.checkpoints.save()
        return Promotion(norm_before, norm_after, engram)

    def restore(self, revision: str, step: int = -1) -> int:
        """Load the weights of a published commit, as `step` or else the step it says it holds. Returns the latter."""
        files = self.checkpoints.files
        try:
            with open(self.fetch("training_state.json", revision), 'r', encoding='utf-8') as f: published = json.load(f)
            hub_step = int(published.get("globalStep", -1))
            if hub_step < 0: raise ValueError("no globalStep in training_state.json")
        except Exception as e: raise HTTPException(500, f"training_state.json at {revision}: {e}")
        if step < 0: step = hub_step
        elif step != hub_step:
            log.warning(f"⚠️ Requested step={step} but training_state.json says {hub_step}; using requested")
        try:
            weights = self._fetch_tensor("model_bf16.safetensors", revision).to(torch.float32, copy=True)
            if weights.numel() != files.size: raise ValueError(f"numel mismatch: {weights.numel():,} vs {files.size:,}")
            gc.collect(); self.trim_heap()
        except Exception as e: raise HTTPException(500, f"weights at {revision}: {e}")
        path = files.directory / f"model_step_{step}.bin"
        try:
            self._write_f32(path, weights)
            log.info(f"💾 Wrote {path} ({path.stat().st_size / 1024**2:.1f} MB)")
        except Exception as e: raise HTTPException(500, f"write .bin: {e}")
        with self.shard_lock:
            self.model.weights = weights
            with self.stats_lock: self.model.step = step
        log.warning(f"🔧 global_weights ← step {step} (revision {revision[:12]})")
        gc.collect(); self.trim_heap()
        try:
            engram = self._fetch_tensor("engram_bf16.safetensors", revision)
            if engram.numel() == files.engram_size:
                with self.shard_lock: self.model.engram_weights = engram.float().cpu()
                self._write_f32(files.directory / f"engram_step_{step}.bin", self.model.engram_weights)
                log.info(f"🧠 Restored engram step {step}")
        except Exception as e: log.warning(f"⚠️ Engram restore skipped: {e}")
        self.checkpoints.save()
        return hub_step

    def reset(self) -> None:
        """Weights back to init; step, tokens, contributions and loss state to 0."""
        with self.shard_lock: self._start_over()
        self.checkpoints.save()

    def reset_run(self, *, dataset: bool, pools_and_round: bool) -> List[str]:
        """A fresh run: `reset`, and optionally the dataset position and the live pools and round. Returns what was cleared."""
        cleared = ["weights", "step", "tokens", "contributions", "loss_state"]
        with self.shard_lock:
            self._start_over()
            if dataset:
                self.dataset.position.update({"currentChunkIdx": 0, "epoch": 0, "totalSamplesSeen": 0,
                                              "permutation": [], "permutationPos": 0, "consumed_through_pos": -1})
                self.dataset.stats.update({"totalShardsProcessed": 0, "epochsCompleted": 0, "samplesProcessed": 0, "lastUpdate": None})
                try: self.chunks.save()
                except Exception as e: log.warning(f"save_dataset_state: {e}")
                cleared.append("dataset_position")
            if pools_and_round:
                with self.pools.lock:
                    self.pools.by_id.clear(); self.pools.by_client.clear(); self.pools.ready.clear()
                self.tickets.clear()
                self.round_state.update({"current_round": 1, "round_start_time": time.time(),
                                         "participating_clients": {}, "last_aggregation_time": 0.0, "force_end_at": None})
                cleared.append("pools_and_round")
        try: self.persist_round("open")
        except Exception: pass
        self.checkpoints.save()
        return cleared

    def _refuse_during_aggregation(self) -> None:
        if self.round_state.get("is_aggregating"): raise HTTPException(409, "Aggregation in progress, retry in a minute")

    def _start_over(self) -> None:
        self._refuse_during_aggregation()
        with self.weights_lock:
            self.model.weights = self.init_weights()
            torch.manual_seed(43)          # same stream as FreshWeights.fill: must match it
            self.model.engram_weights = (torch.randn(self.checkpoints.files.engram_size) * 0.02).float()
            self.model.step = 0
            self.budget.reset()
            self.ratchet.forget(history=True)
            self.stats.totals, self.stats.lora = no_totals(), no_lora()
            self.weight_norm.reset()
            # A reset must not resurrect the momentum from before the reset: the carried gradient
            # belongs to a weight trajectory that no longer exists.
            self.momentum.reset()
            self.average.reset()

    def _load_step(self, step: int) -> None:
        files = self.checkpoints.files
        path, engram_path = files.directory / f"model_step_{step}.bin", files.directory / f"engram_step_{step}.bin"
        if not path.exists(): raise HTTPException(404, "Not found")
        if path.stat().st_size != files.size * 4: raise HTTPException(400, "Size mismatch")
        self.model.weights = None       # freed before the file is read: there is no room for both
        self.model.weights = self._read_f32(path)
        if engram_path.exists() and engram_path.stat().st_size == files.engram_size * 4:
            self.model.engram_weights = None
            self.model.engram_weights = self._read_f32(engram_path)
        self.model.step = step

    def _read_f32(self, path: Path) -> torch.Tensor:
        gc.collect(); self.trim_heap()
        weights = torch.from_numpy(np.fromfile(path, dtype=np.float32))
        self.drop_cache(path)
        return weights

    def _write_f32(self, path: Path, weights: torch.Tensor) -> None:
        tmp = path.with_suffix('.bin.tmp')
        try:
            with open(tmp, 'wb') as f:
                for i in range(0, weights.numel(), PIECE): weights[i:i + PIECE].numpy().tofile(f)
            os.replace(tmp, path)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise

    def _fetch_tensor(self, filename: str, revision: str) -> torch.Tensor:
        from safetensors.torch import load_file
        tensors = load_file(self.fetch(filename, revision))
        if "weights" not in tensors: raise ValueError(f"no 'weights' key; keys={list(tensors.keys())[:5]}")
        return tensors["weights"]
