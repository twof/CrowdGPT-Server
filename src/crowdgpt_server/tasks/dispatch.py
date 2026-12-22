"""Finds a task for a client that asks for one, or the reason it has to wait."""
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Tuple, Union

from crowdgpt_server.auth.dependencies import user_id_from_key
from crowdgpt_server.auth.store import UserStore
from crowdgpt_server.dataset.chunks import ChunkSchedule
from crowdgpt_server.dataset.state import DatasetState
from crowdgpt_server.geo.dependencies import LiveClients
from crowdgpt_server.pools.gpu import gpu_arch_class, gpu_card_class
from crowdgpt_server.pools.lifecycle import PoolLifecycle
from crowdgpt_server.pools.matchmaker import Matchmaker
from crowdgpt_server.pools.sizing import TaskSizer
from crowdgpt_server.pools.state import PoolState
from crowdgpt_server.pools.times import PoolTimes
from crowdgpt_server.tasks.payload import TaskPayload
from crowdgpt_server.tasks.tickets import TaskTickets

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Wait:
    message: str
    pool: Optional[dict] = None         # the forming pool the client is in


@dataclass(kw_only=True)
class TaskDispatcher:
    live: LiveClients
    pools: PoolState
    users: UserStore
    dataset: DatasetState
    chunks: ChunkSchedule
    sizer: TaskSizer
    lifecycle: PoolLifecycle
    matchmaker: Matchmaker
    times: PoolTimes
    tickets: TaskTickets
    payload: TaskPayload
    limits: Dict[str, Any]              # MIN_FREE_DISK_TASK_BYTES and MAX_TOKENS_PER_SEC
    round_config: Dict[str, Any]        # AGGREGATION_COOLDOWN_SEC
    matchmaking: Dict[str, Any]         # POOL_SIZE
    free_disk: Callable[[], int]
    persist_round: Callable[[], None]
    shard_lock: Any
    shortest_s: float                   # round time a new task needs at least
    hub_only: bool                      # never send the weights from here; clients wait for Hugging Face
    flow: Dict[str, int] = field(default_factory=lambda: {"streams": 0, "metadata_only": 0})

    def assign(self, client_key: str, hw: dict) -> Union[Wait, Tuple[dict, dict]]:
        """(pool, task payload), or why there is no task now. `hw` is the client's entry in live.hardware."""
        self.live.hardware[client_key] = hw
        log.info(f"📡 /fl/task from {client_key} ({hw['client_ip']}) "
                 f"backend={hw['backend']} bs={hw['bs']} vram={hw['vram_gb']:.1f}GB "
                 f"autocast={hw['autocast']} optim={hw['optim']} "
                 f"arch={gpu_arch_class(hw['gpu'])} card={gpu_card_class(hw['gpu'])}")
        round_state = self.live.round_state
        if self.free_disk() < self.limits["MIN_FREE_DISK_TASK_BYTES"]: return Wait("Server storage full")
        cooldown, since = self.round_config["AGGREGATION_COOLDOWN_SEC"], time.time() - round_state["last_aggregation_time"]
        if since < cooldown: return Wait(f"Aggregating, wait {int(cooldown - since)}s")
        # Never start a NEW task that cannot finish inside the round: the watchdog would
        # force-complete the pool at the boundary and a one-delta pool is discarded.  However, a
        # client already assigned to a live training pool MUST still be allowed to fetch its task
        # and weights so its partner is not stranded alone.
        training = self.lifecycle.reconcile(client_key, hw["deltanet_kernel"])
        left = self.sizer.round_time_left_s()
        if not training and left < self.shortest_s:
            return Wait(f"Round {round_state['current_round']} closes in {max(0, int(left))}s, too "
                        f"short for a task; waiting for the next round")
        if not training and not self.dataset.info.get("initialized") and not self.chunks.ensure_initialized():
            return Wait("Waiting for dataset chunks")
        if self.users.is_power(user_id_from_key(client_key)):
            with self.pools.lock:      # atomic: nobody can slip into the pool between creation and solo activation
                pool = self.matchmaker.start_solo(client_key, self.matchmaker.match(client_key, power=True))
        else:
            pool = self.matchmaker.match(client_key)
        if pool["status"] == "forming":
            return Wait(f"Matching pool ({len(pool['clients'])}/{self.matchmaking['POOL_SIZE']})", pool)
        self.times.issued(client_key, pool)
        self.tickets.issue(client_key, pool["task_id"])
        metadata = self.payload.build(pool, client_key)
        self._join_round(client_key, pool["pool_id"])
        return pool, metadata

    def _join_round(self, client_key: str, pool_id: str) -> None:
        with self.shard_lock:
            clients = self.live.round_state["participating_clients"]     # a new dict every round
            entry = clients.get(client_key)
            if entry is None:
                clients[client_key] = {"joined": time.time(), "submitted": False, "ultimatum_sent": False, "poolId": pool_id}
                self.persist_round()
            else:
                entry["ultimatum_sent"] = False
                entry["poolId"] = pool_id
