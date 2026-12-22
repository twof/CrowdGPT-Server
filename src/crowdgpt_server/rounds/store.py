"""Keeps the open round in the orchestrator's database, so that a restart continues it.

The HTTP layer keeps its fast in-memory view.  Every mutation that matters after a restart is
mirrored to SQLite (pools: pools/store.py); boot reconstructs the in-memory view from there
instead of starting a fresh round with empty pools.
"""
import logging
import os
import time
from typing import Any, Dict, Optional

from crowdgpt_server.geo.dependencies import LiveClients
from crowdgpt_server.model.state import ModelState
from crowdgpt_server.pools.sizing import LEGACY_CLIENT_LR
from crowdgpt_server.pools.state import PoolState
from crowdgpt_server.tasks.tickets import TaskTickets

log = logging.getLogger(__name__)


class RoundStore:
    """Does nothing without an orchestrator. A failed write is logged: the round goes on from memory."""

    def __init__(self, orch: Optional[Any], *, live: LiveClients, model: ModelState, pools: PoolState, tasks: Dict[str, dict],
                 tickets: TaskTickets, cross_check: Dict[str, Any], lock: Any):
        self.orch = orch                    # the Orchestrator, or None without one
        self.live = live
        self.model = model
        self.pools = pools
        self.tasks = tasks                  # task id -> what its clients were asked to do
        self.tickets = tickets
        self.cross_check = cross_check
        self.lock = lock                    # the coordinator's shard_lock

    def save(self) -> None:
        if self.orch is None: return
        try:
            with self.lock:
                round_state = self.live.round_state
                self.orch.scheduling.save_round(
                    round_state["current_round"], state="open",
                    started_at=round_state["round_start_time"],
                    duration_hours=round_state["round_duration_hours"],
                    last_aggregation_at=round_state.get("last_aggregation_time", 0.0),
                    force_end_at=round_state.get("force_end_at"),
                    global_step=self.model.step,
                    participating=dict(round_state.get("participating_clients", {})),
                )
        except Exception as e:
            log.warning(f"⚠️ round state persist failed: {e}")

    def close(self, rnd: int, *, started_at: float) -> None:
        """Mark a round that ended as closed. Call it once the next round has started."""
        if self.orch is None: return
        round_state = self.live.round_state
        try: self.orch.scheduling.save_round(rnd, state="closed",
                                             started_at=started_at,
                                             duration_hours=round_state["round_duration_hours"],
                                             last_aggregation_at=round_state["last_aggregation_time"],
                                             force_end_at=None, global_step=self.model.step,
                                             participating=dict(round_state["participating_clients"]))
        except Exception as e: log.warning(f"⚠️ close-round persist failed: {e}")

    def last_number(self) -> Optional[int]:
        """The number of the newest saved round, open or closed."""
        last = self.orch.scheduling.load_round() if self.orch is not None else None
        return last.round if last else None

    def restore(self) -> bool:
        """Rebuild pools, members, tickets, tasks, and the open round from SQLite."""
        if self.orch is None: return False
        try:
            rnd = self.orch.scheduling.load_round()
            if rnd is None:
                return False
            # Rounds that end without an update advance the round number but not the
            # step, so compare the step saved with the round, not round == step + 1. Online mode
            # advances the step with every batch of pools and the round stays open, so the saved step
            # is usually behind. Ahead means the run was reset or an older checkpoint was put back.
            if rnd.state != "open" or rnd.global_step > self.model.step:
                log.info(f"🗄️ Not restoring round {rnd.round} (state={rnd.state}, "
                         f"savedStep={rnd.global_step}, globalStep={self.model.step})")
                return False
            views = self.orch.scheduling.load_pools(round_no=rnd.round, statuses=("forming", "training"))
            tickets = self.orch.admission.load_all(rnd.round)
            submissions = self.orch.submission.load_submissions(round_no=rnd.round)
            deltas = {}
            for sub in submissions:
                if sub.pool_id and sub.delta_path and os.path.exists(sub.delta_path):
                    deltas.setdefault(sub.pool_id, {})[sub.client_key] = sub.delta_path
            with self.pools.lock:
                self.pools.by_id.clear(); self.pools.by_client.clear(); self.pools.ready.clear()
                for view in views: self._restore_pool(view, dict(deltas.get(view.pool_id, {})))
            with self.lock:
                self.tickets.restore(tickets, rnd.round)
                self.live.round_state.update(
                    current_round=rnd.round, round_start_time=rnd.started_at, round_duration_hours=rnd.duration_hours,
                    last_aggregation_time=rnd.last_aggregation_at, force_end_at=rnd.force_end_at,
                    participating_clients=dict(rnd.participating), is_aggregating=False)
            log.info(f"🗄️ Restored round {rnd.round}: {len(views)} pool(s), "
                     f"{len(self.tickets.by_client)} live ticket(s), {len(submissions)} submission record(s)")
            return True
        except Exception as e:
            log.error(f"❌ Orchestrator restore failed: {e}")
            import traceback; traceback.print_exc()
            return False

    def _restore_pool(self, view, deltas: Dict[str, str]) -> None:
        lr = view.target_lr if view.target_lr is not None else LEGACY_CLIENT_LR
        warmup = int(view.target_warmup_steps) if view.target_warmup_steps is not None else 0
        kernel = getattr(view, "target_deltanet_kernel", None)
        pool = {
            "pool_id": view.pool_id, "clients": list(view.clients),
            "hardware_sig": tuple(view.hardware_sig), "status": view.status,
            "created_at": view.created_at, "last_activity": view.last_activity,
            "chunk_idx": view.chunk_idx, "task_id": view.task_id,
            "target_seed": view.target_seed, "target_autocast": view.target_autocast,
            "target_optimizer": view.target_optimizer, "target_steps": view.target_steps,
            "target_lr": lr,
            "target_warmup_steps": warmup,
            **({"target_deltanet_kernel": kernel} if kernel is not None else {}),
            "base_step": view.base_step, "weight_step": view.weight_step,
            "restored": True,
            "round": view.round, "deltas": deltas,
            "power": view.power,
        }
        if view.activated_at: pool["activated_at"] = view.activated_at
        self.pools.by_id[view.pool_id] = pool
        for client in view.clients:
            # Nobody could poll while the server was down. Count the silence from now, or
            # the first cleanup pass evicts every member.
            self.live.active[client] = time.time()
            if client not in deltas: self.pools.by_client[client] = view.pool_id
        if view.task_id:
            self.tasks[view.task_id] = {
                "poolId": view.pool_id, "shardId": view.pool_id,
                "chunkIdx": view.chunk_idx, "round": view.round,
                "createdAt": int(view.created_at * 1000), "poolClients": list(view.clients),
                "targetSeed": view.target_seed,
                "targetLocalSteps": view.target_steps or self.cross_check["TARGET_LOCAL_STEPS"],
                "targetBatchSize": self.cross_check["TARGET_BATCH_SIZE"],
                "targetAccumSteps": self.cross_check["TARGET_ACCUM_STEPS"],
                "targetAutocast": view.target_autocast or self.cross_check["TARGET_AUTOCAST"],
                "targetOptimizer": view.target_optimizer or self.cross_check["TARGET_OPTIMIZER"],
                "targetLr": lr,
                "targetWarmupSteps": warmup,
                **({"targetDeltaNetKernel": kernel} if kernel is not None else {}),
                "baseStep": view.base_step,
            }
