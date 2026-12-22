"""Ends each round when its time is up, starts the next one, and keeps the published weights recent."""
import logging
import os
import threading
import time
import traceback
from dataclasses import dataclass
from typing import Any, Callable, Dict, List

from crowdgpt_server.aggregation.budget import RoundBudget
from crowdgpt_server.aggregation.queue import AggregationQueue
from crowdgpt_server.aggregation.step import AggregationStep
from crowdgpt_server.dataset.chunks import ChunkSchedule
from crowdgpt_server.dataset.state import DatasetState
from crowdgpt_server.evaluation.ratchet import LossRatchet
from crowdgpt_server.geo.dependencies import LiveClients
from crowdgpt_server.model.checkpoints import Checkpoints
from crowdgpt_server.model.publication import PublicationState
from crowdgpt_server.model.state import ModelState
from crowdgpt_server.pools.completion import PoolCompletion
from crowdgpt_server.pools.state import PoolState
from crowdgpt_server.pools.times import PoolTimes
from crowdgpt_server.publishing.uploader import WeightUploader
from crowdgpt_server.rounds.records import RoundLog
from crowdgpt_server.rounds.store import RoundStore
from crowdgpt_server.status.files import StatusFiles

log = logging.getLogger(__name__)


@dataclass(kw_only=True, eq=False)
class RoundWatchdog:
    live: LiveClients
    pools: PoolState
    times: PoolTimes
    completion: PoolCompletion
    queue: AggregationQueue
    aggregation: AggregationStep
    ratchet: LossRatchet
    checkpoints: Checkpoints
    model: ModelState
    budget: RoundBudget
    dataset: DatasetState
    chunks: ChunkSchedule
    rounds: RoundStore
    round_log: RoundLog
    status_files: StatusFiles
    uploader: WeightUploader
    published: PublicationState
    config: Dict[str, Any]                      # HARDEN: LOSS_CHECK_MODE is read here
    round_config: Dict[str, Any]
    lock: Any                                   # the coordinator's shard_lock
    mem_guard: Callable[[float, str], bool]     # (GB needed, what for) -> is there room
    online: bool                                # pools are applied when they complete, not at the end of the round
    step_tokens: int                            # tokens in one online outer step; 0 uses the adaptive budget
    hf_enabled: bool
    check_every_s: float = 30
    retry_s: float = 10                         # extra wait after an error

    def run_forever(self) -> None:
        while True:
            try:
                time.sleep(self.check_every_s)
                self.tick()
            except Exception as e:
                log.error(f"❌ round_watchdog error: {e}")
                traceback.print_exc()
                time.sleep(self.retry_s)

    def tick(self) -> None:
        round_state = self.live.round_state
        ending = round_state["current_round"]
        with self.lock:
            elapsed_hours = (time.time() - round_state["round_start_time"]) / 3600
            force_end_at = round_state.get("force_end_at")
            force_due = force_end_at is not None and time.time() >= force_end_at
            self._warn_silent_clients(elapsed_hours)
            should_end = not round_state["is_aggregating"] and (elapsed_hours >= round_state["round_duration_hours"] or force_due)
            if should_end:
                round_state["is_aggregating"] = True
                if force_due:
                    round_state["force_end_at"] = None
                    log.warning(f"⏱️ Admin-forced end of round {ending}")
                log.info(f"⏰ Round {ending} ended ({elapsed_hours:.2f}h)")
        if should_end:
            try:
                self._end_round(ending)
            except Exception as agg_err:
                log.error(f"❌ Aggregation Failed: {agg_err}")
                traceback.print_exc()
                self._skip_round()
        elif self.uploader.due(time.time()):
            self.uploader.last_attempt = time.time()
            log.info(f"🤗 Triggering periodic HF bf16 sync (step={self.model.step}, hfStep={self.published.step}, lag={self.model.step - self.published.step})")
            self._upload_in_background()

    def _warn_silent_clients(self, elapsed_hours: float) -> None:
        """Late in a round, clients that went silent get an ultimatum, and are dropped when it runs out."""
        round_state = self.live.round_state
        if elapsed_hours >= round_state["round_duration_hours"] * self.round_config["ULTIMATUM_THRESHOLD"]:
            for client_key, client_data in list(round_state["participating_clients"].items()):
                if not client_data["submitted"] and not client_data.get("ultimatum_sent"):
                    last_seen = self.live.active.get(client_key, 0)
                    if time.time() - last_seen < self.live.config["IP_TIMEOUT_S"]: continue
                    client_data["ultimatum_sent"] = True
                    client_data["ultimatum_time"] = time.time()
        for client_key in list(round_state["participating_clients"].keys()):
            client_data = round_state["participating_clients"][client_key]
            if client_data["submitted"] and client_data.get("ultimatum_sent"):
                client_data["ultimatum_sent"] = False; continue
            if client_data.get("ultimatum_sent"):
                if (time.time() - client_data.get("ultimatum_time", 0)) / 60 > self.round_config["ULTIMATUM_TIMEOUT_MIN"]:
                    del round_state["participating_clients"][client_key]

    def _end_round(self, ending: int) -> None:
        for pool in self._clear_pools():
            log.info(f"⏱️ Force-completing pool {pool['pool_id']} ({len(pool['deltas'])}/{len(pool['clients'])} deltas)")
            self.completion.complete(pool)
            self.times.ended(pool, pool.get("outcome") or "failed", missing="roundEnded")
        with self.pools.lock:
            ready = list(self.pools.ready); self.pools.ready.clear()
            if ready:
                self.queue.protect(ready)
        success = False; loss_rejected = False
        if ready:
            success, loss_rejected = self._aggregate(ready)
        elif self.online:
            # Every pool already applied itself when it completed; this round still
            # did work, so the chunk is consumed and must not be replayed on restart.
            success = self.budget.seen > 0
            if not success: log.warning("⚠️ Round ended with no completed pools")
        else: log.warning("⚠️ Round ended with no completed pools")
        started_at = self.live.round_state["round_start_time"]
        self._start_next_round(chunk_used=success or loss_rejected)
        self.rounds.close(ending, started_at=started_at)
        self.rounds.save()
        if success or loss_rejected: self.chunks.save()
        self.round_log.close(ending, success, loss_rejected, len(ready))
        log.info(f"🚀 Round {self.live.round_state['current_round']} started (step {self.model.step})")
        try: self.status_files.write(push_hf=False)
        except Exception as e: log.error(f"❌ Status write error: {e}")
        if self.hf_enabled and not loss_rejected:
            self._upload_in_background()

    def _clear_pools(self) -> List[dict]:
        """Drop the pools that have no delta to use. Returns those that do, to be completed as they are."""
        to_force = []
        with self.pools.lock:
            for pool in self.pools.by_id.values():
                if pool["status"] == "training" and len(pool["deltas"]) >= 1:
                    pool["status"] = "completing"; to_force.append(pool)
            for pid in list(self.pools.by_id.keys()):
                pool = self.pools.by_id[pid]
                should_drop = (pool["status"] == "forming" or (pool["status"] == "training" and len(pool["deltas"]) == 0))
                if should_drop:
                    if pool["status"] == "training": self.times.ended(pool, "dropped", missing="roundEnded")
                    for p in pool.get("deltas", {}).values():
                        try: os.remove(p)
                        except Exception: pass
                    for c in pool["clients"]:
                        if self.pools.by_client.get(c) == pid: self.pools.by_client.pop(c, None)
                    self.pools.by_id.pop(pid, None)
        return to_force

    def _aggregate(self, ready: List[dict]) -> tuple[bool, bool]:
        """Returns whether the model moved on, and whether the loss check took the update back."""
        step_before = self.model.step
        if self.config["LOSS_CHECK_MODE"] == "enforce": self.checkpoints.ensure_rollback_point()
        try:
            with self.queue.lock:
                self.aggregation.run(ready)
        finally:
            with self.pools.lock:
                self.queue.release(ready)
        if not self.model.step > step_before:
            log.warning("⚠️ Aggregation was a no-op; chunk will NOT advance")
            return False, False
        if self.config["LOSS_CHECK_MODE"] != "off" and not self.ratchet.finish(step_before):
            return False, True
        return True, False

    def _start_next_round(self, *, chunk_used: bool) -> None:
        round_state = self.live.round_state
        with self.lock:
            spent, seen_tokens = self.budget.close_round()
            if self.step_tokens > 0:
                log.info(f"🔢 Round outer steps: {spent:.2f} DiLoCo step(s) applied "
                         f"(unit={self.step_tokens:,} tokens, round={seen_tokens:,} tokens)")
            else:
                log.info(f"🔢 Round budget: {spent:.3f} weight applied of "
                         f"{self.budget.limit:.2f}; next round est="
                         f"{self.budget.estimate:,.0f} tokens")
            if chunk_used:
                self.dataset.current_shard["consumed"] = True
                if self.dataset.position.get("permutation"):
                    self.dataset.position["consumed_through_pos"] = self.dataset.position["permutationPos"] - 1
                    log.info(f"✅ Pools consumed through pos {self.dataset.position['consumed_through_pos']}")
            round_state["current_round"] += 1
            round_state["round_start_time"] = time.time()
            round_state["participating_clients"] = {}
            round_state["aggregations_this_round"] = 0
            round_state["last_aggregation_time"] = time.time()
            round_state["is_aggregating"] = False
            round_state["force_end_at"] = None

    def _skip_round(self) -> None:
        round_state = self.live.round_state
        with self.lock:
            round_state["is_aggregating"] = False
            round_state["force_end_at"] = None
            round_state["current_round"] += 1
            round_state["round_start_time"] = time.time()
            round_state["participating_clients"] = {}
            self.rounds.save()

    def _upload_in_background(self) -> None:
        threading.Thread(target=self.upload_and_status, daemon=True).start()

    def upload_and_status(self) -> None:
        if not self.mem_guard(2.0, "HF weights upload"):
            log.warning("⚠️ Skipping HF weights upload — memory pressure.")
            return
        try:
            if self.uploader.upload(retries=3): log.info("✅ HF weights synced (bg)")
            else: log.warning("❌ HF sync failed (bg)")
        except Exception as e: log.error(f"❌ BG HF upload error: {e}")
        try: self.status_files.write(push_hf=True)
        except Exception as e: log.error(f"❌ BG status update error: {e}")
