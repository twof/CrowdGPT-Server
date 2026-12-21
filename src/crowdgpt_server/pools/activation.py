"""Starts a pool's training: gives it a chunk and a task that fits its members and the time left."""
import hashlib
import logging
import time
from typing import Any, Callable, Dict, Optional

from crowdgpt_server.dataset.chunks import ChunkSchedule
from crowdgpt_server.dataset.state import DatasetState
from crowdgpt_server.model.state import ModelState
from crowdgpt_server.pools.compat import Compatibility
from crowdgpt_server.pools.sizing import TaskSizer
from crowdgpt_server.pools.store import PoolStore
from crowdgpt_server.public_log import PublicLog

log = logging.getLogger(__name__)


def cohort_seed(shard_id: str) -> int:
    return int(hashlib.sha256(f"crowdgpt_cohort:{shard_id}".encode()).hexdigest()[:8], 16) % (2**31)


class PoolActivator:
    """Hold the pool lock to use it."""

    def __init__(self, hardware: Dict[str, dict], *, round_state: Dict[str, Any], tasks: Dict[str, dict],
                 dataset: DatasetState, chunks: ChunkSchedule, compat: Compatibility, sizer: TaskSizer, store: PoolStore,
                 publog: PublicLog, model: ModelState, cross_check: Dict[str, Any],
                 keep_snapshot: Optional[Callable[[int], Any]] = None):
        self.hardware = hardware                # client key -> reported hardware
        self.round_state = round_state
        self.tasks = tasks                      # task id -> what its clients were asked to do
        self.dataset = dataset
        self.chunks = chunks
        self.compat = compat
        self.sizer = sizer
        self.store = store
        self.publog = publog
        self.model = model
        self.cross_check = cross_check
        self.keep_snapshot = keep_snapshot      # keeps the weights of this step for the pool to download, if set

    def activate(self, pool: dict) -> bool:
        """Starts the pool's training. False, with nothing taken, if it could not finish or there is no chunk yet."""
        pool_id = pool["pool_id"]
        task_id = f"round_{self.round_state['current_round']}_{pool_id}"
        target_seed = cohort_seed(pool_id)
        # Bounds scale with the configured target; the default 500 keeps the old 100-2500 range.
        BASE_STEPS = self.cross_check["TARGET_LOCAL_STEPS"]
        slowest_client = min(pool["clients"], key=lambda c: self.hardware.get(c, {}).get("vram_gb", 100.0))
        hw = self.hardware.get(slowest_client, {})
        vram_gb = hw.get("vram_gb", 8.0)
        client_bs = max(1, hw.get("bs", 1))
        hw_multiplier = max(0.25, vram_gb / 8.0)
        scaled_steps = int(BASE_STEPS * hw_multiplier)
        target_steps = max(max(1, BASE_STEPS // 5), min(BASE_STEPS * 5, scaled_steps))
        vram_steps = target_steps
        pool_autocast = self.compat.target_autocast(pool)
        target_steps, slowest_tok_s, tok_s_assumed, step_note = self.sizer.throughput_step_cap(pool_id, pool["clients"], target_steps, precision=pool_autocast)
        # Then the round boundary, and this must happen BEFORE a chunk is taken: a pool that
        # cannot finish inside the round must not consume a chunk or open a task.
        pre_round_steps = target_steps
        target_steps, round_note = self.sizer.round_step_cap(pool_id, pool["clients"], target_steps, precision=pool_autocast)
        step_note += round_note
        accum = max(1, self.cross_check["TARGET_ACCUM_STEPS"])
        if target_steps <= 0 or (target_steps < pre_round_steps and target_steps < 2 * accum):
            log.info(f"⏳ Pool {pool_id} leaves {self.sizer.round_time_left_s() / 60:.0f} min in round "
                     f"{self.round_state['current_round']}: not activating, clients stay waiting")
            return False
        # Matchmaking and cleanup hold the pool lock here. Only get_task (before
        # matchmaking) or the background refresh may fetch missing indices.
        chunk_idx = self.chunks.take()
        if chunk_idx is None:
            log.warning(f"⚠️ Pool {pool_id}: dataset chunks unavailable (HF discovery pending); "
                        f"not activating, clients stay waiting")
            return False
        pool_optimizer = self.compat.target_optimizer(pool)
        pool_warmup = self.sizer.target_warmup_steps(pool)
        pool_lr = self.sizer.target_lr(pool)
        pool_dn_kernel = self.compat.target_deltanet_kernel(pool, pool_autocast)
        pool["target_autocast"] = pool_autocast
        pool["target_optimizer"] = pool_optimizer
        pool["target_lr"] = pool_lr
        pool["target_warmup_steps"] = pool_warmup
        if pool_dn_kernel is not None:
            pool["target_deltanet_kernel"] = pool_dn_kernel
        base_step = int(self.model.step)
        pool["base_step"] = base_step
        if self.keep_snapshot is not None:
            try: self.keep_snapshot(base_step)
            except Exception: pass
        log.info(f"⚙️ Pool {pool_id} pacing: Slowest VRAM={vram_gb:.1f}GB{step_note} → "
                 f"targetLocalSteps={target_steps}; targetAutocast={pool_autocast}; "
                 f"targetOptimizer={pool_optimizer}; targetLr={pool_lr:g}; warmup={pool_warmup}")
        pool.update({"status": "training", "chunk_idx": chunk_idx, "task_id": task_id,
            "target_seed": target_seed, "activated_at": time.time(), "target_steps": target_steps})
        self.tasks[task_id] = {
            "poolId": pool_id, "shardId": pool_id, "chunkIdx": chunk_idx,
            "round": self.round_state["current_round"], "createdAt": int(time.time() * 1000),
            "poolClients": list(pool["clients"]), "targetSeed": target_seed,
            "targetLocalSteps": target_steps, "targetBatchSize": self.cross_check["TARGET_BATCH_SIZE"],
            "targetAccumSteps": self.cross_check["TARGET_ACCUM_STEPS"],
            "targetAutocast": pool_autocast,
            "targetOptimizer": pool_optimizer,
            "targetLr": pool_lr,
            "targetWarmupSteps": pool_warmup,
            **({"targetDeltaNetKernel": pool_dn_kernel} if pool_dn_kernel is not None else {}),
            "baseStep": base_step,
        }
        with self.chunks.lock:
            self.dataset.current_shard.update({"chunkIdx": chunk_idx, "shardId": pool_id,
                "assignedClients": list(pool["clients"]), "createdAt": int(time.time() * 1000),
                "round": self.round_state["current_round"], "consumed": False})
        self.store.activated(pool)
        pace = {"tok_s": round(slowest_tok_s), "vram_steps": vram_steps} if slowest_tok_s else {}
        if tok_s_assumed: pace["tok_s_assumed"] = True
        self.publog.event("pool_start", pool=pool_id, clients=len(pool["clients"]), chunk=chunk_idx, steps=target_steps, autocast=pool_autocast, target_lr=pool_lr, target_warmup_steps=pool_warmup, power_solo=bool(pool.get("power")), **pace)
        log.info(f"🎯 Pool {pool_id} activated → chunk {chunk_idx}, {len(pool['clients'])} clients, "
                 f"seed {target_seed}, steps={target_steps}, "
                 f"autocast={pool_autocast}, optimizer={pool_optimizer}, lr={pool_lr:g}, warmup={pool_warmup}")
        return True
