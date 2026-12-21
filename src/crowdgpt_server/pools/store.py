"""Writes pool changes to the orchestrator's database, so that a restart can pick the pools up again."""
import logging
from typing import Any, Dict, Optional

log = logging.getLogger(__name__)


class PoolStore:
    """Does nothing without an orchestrator. A failed write is logged: training goes on from memory."""

    def __init__(self, scheduling: Optional[Any], round_state: Dict[str, Any]):
        self.scheduling = scheduling        # the orchestrator's SchedulingService, or None
        self.round_state = round_state

    def created(self, pool: dict):
        if self.scheduling is None: return
        try:
            self.scheduling.create_pool(pool["pool_id"], pool.get("round", self.round_state["current_round"]),
                                        pool["clients"][0], hardware_sig=pool.get("hardware_sig", ()),
                                        status=pool.get("status", "forming"),
                                        created_at=pool.get("created_at"))
            for i, c in enumerate(pool.get("clients", [])[1:], start=1):
                self.scheduling.join_pool(pool["pool_id"], c, i)
            if pool.get("power"): self.scheduling.set_pool_status(pool["pool_id"], pool["status"], power=True)
        except Exception as e:
            log.warning(f"⚠️ pool persist failed for {pool.get('pool_id')}: {e}")

    def joined(self, pool: dict, client_key: str):
        if self.scheduling is None: return
        try:
            self.scheduling.join_pool(pool["pool_id"], client_key, len(pool["clients"]) - 1)
        except Exception as e:
            log.warning(f"⚠️ pool join persist failed: {e}")

    def left(self, pool_id: str, client_key: str) -> None:
        """Unlike the others this one raises: its callers differ in what they do about it."""
        if self.scheduling is not None: self.scheduling.leave_pool(pool_id, client_key)

    def activated(self, pool: dict):
        if self.scheduling is None: return
        try:
            self.scheduling.activate_pool(
                pool["pool_id"], chunk_idx=pool.get("chunk_idx"), task_id=pool.get("task_id"),
                target_seed=pool.get("target_seed"), target_autocast=pool.get("target_autocast"),
                target_optimizer=pool.get("target_optimizer"), target_steps=pool.get("target_steps"),
                target_lr=pool.get("target_lr"),
                target_warmup_steps=pool.get("target_warmup_steps"),
                target_deltanet_kernel=pool.get("target_deltanet_kernel"),
                base_step=pool.get("base_step"))
            if pool.get("power"): self.scheduling.set_pool_status(pool["pool_id"], pool["status"], power=True)
        except Exception as e:
            log.warning(f"⚠️ pool activation persist failed: {e}")

    def weight_step(self, pool: dict):
        if self.scheduling is None: return
        try: self.scheduling.set_pool_weight_step(pool["pool_id"], pool["weight_step"])
        except Exception as e: log.warning(f"⚠️ pool weight step persist failed: {e}")

    def status(self, pool: dict, status: Optional[str] = None):
        if self.scheduling is None: return
        try:
            self.scheduling.set_pool_status(pool["pool_id"], status or pool["status"], power=bool(pool.get("power")))
        except Exception as e:
            log.warning(f"⚠️ pool status persist failed: {e}")

    def removed(self, pool_id: str):
        if self.scheduling is None: return
        try: self.scheduling.remove_pool(pool_id)
        except Exception as e: log.warning(f"⚠️ pool removal persist failed: {e}")
