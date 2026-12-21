"""What happens to a pool after its clients are matched: members leave or go quiet, and it completes or is dropped."""
import logging
import time
from typing import Any, Callable, Dict, Optional, Tuple

from crowdgpt_server.auth.dependencies import user_id_from_key
from crowdgpt_server.geo.dependencies import LiveClients
from crowdgpt_server.pools.actors import actor_ip
from crowdgpt_server.pools.rescue import RescueSeats
from crowdgpt_server.pools.state import PoolState
from crowdgpt_server.pools.store import PoolStore
from crowdgpt_server.pools.times import PoolTimes
from crowdgpt_server.public_log import PublicLog

log = logging.getLogger(__name__)


class PoolLifecycle:
    def __init__(self, pools: PoolState, live: LiveClients, *, rescue: RescueSeats, activate: Callable[[dict], bool],
                 store: PoolStore, times: PoolTimes, publog: PublicLog, tasks: Dict[str, dict],
                 matchmaking: Dict[str, Any], cross_check: Dict[str, Any], model_version: str,
                 complete: Callable[[dict], None]):
        self.pools = pools
        self.live = live
        self.rescue = rescue
        self.activate = activate            # starts a pool; False if it can't start now
        self.store = store
        self.times = times
        self.publog = publog
        self.tasks = tasks                  # task id -> what its clients were asked to do
        self.matchmaking = matchmaking
        self.cross_check = cross_check
        self.model_version = model_version
        self.complete = complete            # checks a finished pool's deltas, in the background

    def tick(self):
        """Forming-pool lifecycle.

        Solo-dissolve branches are independent of FORMING_TIMEOUT_S (v2.2 fix).
        With v2.3 solo-pool re-matching, a client that finds no better pool
        stays in its solo pool unchanged (no churn). The pool still dissolves
        at its solo timeout so the client retries with a fresh pool."""
        now = time.time(); to_spawn = []
        with self.pools.lock:
            for pid, pool in list(self.pools.by_id.items()):
                if pool["status"] == "forming":
                    age = now - pool.get("created_at", now)
                    alive = [c for c in pool["clients"] if now - self.live.active.get(c, 0) < self.live.config["IP_TIMEOUT_S"]]
                    if len(alive) != len(pool["clients"]):
                        for c in pool["clients"]:
                            if c not in alive and self.pools.by_client.get(c) == pid:
                                self.pools.by_client.pop(c, None)
                        pool["clients"] = alive
                    pool_ac = str((pool["hardware_sig"][2]
                                   if len(pool["hardware_sig"]) > 2 else "any") or "any").lower()

                    if not alive:
                        log.info(f"🧹 Dissolving empty forming pool {pid} (ac={pool_ac})")
                        self.pools.by_id.pop(pid, None)
                        self.store.removed(pid)
                        continue

                    if len(alive) >= 2:
                        # NEW: refuse to activate a pool with duplicate actors
                        # (defence in depth — the matchmaker should already prevent this).
                        seen_ids = set()
                        has_dup = False
                        for c in alive:
                            uid = user_id_from_key(c)
                            ip  = actor_ip(self.live.hardware, c)
                            if uid and ("u", uid) in seen_ids: has_dup = True; break
                            if ip  and ("i", ip)  in seen_ids: has_dup = True; break
                            if uid: seen_ids.add(("u", uid))
                            if ip:  seen_ids.add(("i", ip))
                        if has_dup:
                            log.warning(f"🚫 Pool {pid}: duplicate actor among members — dissolving")
                            for c in alive:
                                if self.pools.by_client.get(c) == pid: self.pools.by_client.pop(c, None)
                            self.pools.by_id.pop(pid, None)
                            continue
                        if age > self.matchmaking["FORMING_TIMEOUT_S"]:
                            log.info(f"⏱️ Activating {len(alive)}-client pool {pid} (ac={pool_ac})")
                            self.activate(pool)
                        continue

                    # len(alive) == 1 → solo path (independent of FORMING_TIMEOUT_S)
                    solo_timeout = (self.matchmaking["BF16_SOLO_DISSOLVE_S"]
                                    if pool_ac == "bf16"
                                    else self.matchmaking["FP32_SOLO_DISSOLVE_S"])
                    if age > solo_timeout:
                        log.info(f"🧹 Dissolving solo forming pool {pid} "
                                 f"(ac={pool_ac}, age={age:.0f}s > {solo_timeout}s)")
                        self.times.ended(pool, "dissolved", now)
                        for c in pool["clients"]:
                            if self.pools.by_client.get(c) == pid: self.pools.by_client.pop(c, None)
                        self.pools.by_id.pop(pid, None)
                        self.store.removed(pid)

                elif pool["status"] == "training":
                    # A member that stopped polling will never deliver, so counting it in the
                    # completion target makes that target unreachable.  Until now the target was
                    # then only resolved by POOL_TIMEOUT_S (4h) — longer than a round — so the
                    # round watchdog force-completed the pool with one delta and the cross-check
                    # discarded it.  Evicting the ghost lets the duo complete on what it has.
                    alive = [c for c in pool["clients"]
                             if now - self.live.active.get(c, 0) < self.live.config["IP_TIMEOUT_S"]]
                    silent = [c for c in pool["clients"]
                              if c not in alive and c not in pool["deltas"]]
                    if silent:
                        log.info(f"👻 Pool {pid}: evicting {len(silent)} member(s) that stopped "
                                 f"polling: {[c[:32] for c in silent]}")
                        pool["clients"] = [c for c in pool["clients"] if c not in silent]
                        pool.setdefault("left", []).extend(silent)
                        pool.setdefault("left_why", {}).update(dict.fromkeys(silent, "silent"))
                        for c in silent:
                            if self.pools.by_client.get(c) == pid: self.pools.by_client.pop(c, None)
                        if "rescue" in pool and not pool["clients"] and not pool["deltas"]:
                            log.info(f"🧹 Pool {pid}: every member gone and no delta — dropping it and its rescue seat")
                            self.times.ended(pool, "abandoned", now)
                            self.pools.by_id.pop(pid, None)
                            self.store.removed(pid)
                            continue
                        if self._member_left(pool, "silent", now):
                            to_spawn.append(pool); continue
                    age = now - pool.get("activated_at", now)
                    n_deltas = len(pool["deltas"])
                    rescue = pool.get("rescue")
                    if (rescue is None and age > self.matchmaking["POOL_COMPLETE_S"] and n_deltas == 1
                            and self.rescue.open(pool, "deadline", now)):
                        continue   # the slow member keeps going: whoever delivers second first wins
                    if rescue is not None:
                        if now > rescue["deadline"]:
                            if n_deltas < self.matchmaking["POOL_SIZE"] and not rescue.get("expired"):
                                rescue["expired"] = True
                                self.publog.event("pool_rescue", pool=pid, state="expired", reason=rescue["reason"])
                            if self.maybe_complete(pool): to_spawn.append(pool)
                            else:
                                log.warning(f"🧹 Rescue of pool {pid} expired with no delta — "
                                            f"releasing {len(pool['clients'])} client(s)")
                                self.times.ended(pool, "released", now)
                                for c in pool["clients"]:
                                    if self.pools.by_client.get(c) == pid: self.pools.by_client.pop(c, None)
                                self.pools.by_id.pop(pid, None)
                                self.store.removed(pid)
                        continue
                    if age > self.matchmaking["POOL_COMPLETE_S"]:
                        if n_deltas >= 1 and self.maybe_complete(pool): to_spawn.append(pool)
                        else:
                            log.warning(f"🧹 Timed-out training pool {pid} (age={age:.0f}s, deltas={n_deltas}) — releasing {len(pool['clients'])} client(s)")
                            self.times.ended(pool, "released", now)
                            for c in pool["clients"]:
                                if self.pools.by_client.get(c) == pid: self.pools.by_client.pop(c, None)
                            self.pools.by_id.pop(pid, None)
                            self.store.removed(pid)
        for p in to_spawn: self.complete(p)

    def maybe_complete(self, pool: dict) -> bool:
        if pool["status"] != "training": return False
        n = len(pool["deltas"])
        rescue = pool.get("rescue")
        if rescue:
            # The member list no longer says how many deltas to wait for: it can be one short
            # (seat still open) or one long (the slow member races the rescuer).
            if n >= self.matchmaking["POOL_SIZE"] or (n >= 1 and time.time() > rescue["deadline"]):
                pool["status"] = "completing"; return True
            return False
        age = time.time() - pool.get("activated_at", time.time())
        timed_out = age > self.matchmaking["POOL_COMPLETE_S"]
        if n >= len(pool["clients"]):
            pool["status"] = "completing"; return True
        if timed_out and n >= 1:
            pool["status"] = "completing"; return True
        return False

    def _member_left(self, pool: dict, reason: str, now: float) -> bool:
        """A training pool just lost members (they are already out of pool["clients"]).
        Opens the rescue seat when it can; True when the pool should be completed right away."""
        if (pool["clients"] and len(pool["clients"]) < self.matchmaking["POOL_SIZE"]
                and self.rescue.open(pool, reason, now)):
            return False
        if (pool.get("rescue") or {}).get("open"):
            return False   # a taker can still come before the rescue deadline
        n = len(pool["deltas"])
        if n >= 1 and n >= len(pool["clients"]):
            pool["status"] = "completing"; return True
        return False

    def release(self, task_id: str, client_key: str, now: float) -> Tuple[str, Optional[dict]]:
        """A member gives its task back.  Returns ("released" | "not_member" | "already_submitted",
        the pool to complete now or None)."""
        meta = self.tasks.get(task_id)
        if not meta or meta.get("round") != self.live.round_state["current_round"]: return "not_member", None
        with self.pools.lock:
            pool = self.pools.by_id.get(meta.get("poolId"))
            if not pool or pool["status"] != "training" or client_key not in pool["clients"]:
                return "not_member", None
            if client_key in pool["deltas"]: return "already_submitted", None
            pid = pool["pool_id"]
            pool["clients"].remove(client_key)
            pool.setdefault("left", []).append(client_key)
            pool.setdefault("left_why", {})[client_key] = "released"
            if self.pools.by_client.get(client_key) == pid: self.pools.by_client.pop(client_key, None)
            try: self.store.left(pid, client_key)
            except Exception as e: log.warning(f"⚠️ pool leave persist failed: {e}")
            log.info(f"↩️ {client_key}: handed task {task_id} back, leaving pool {pid} "
                     f"({len(pool['deltas'])} delta(s) in, {len(pool['clients'])} member(s) left)")
            if not pool["clients"] and not pool["deltas"]:
                self.times.ended(pool, "abandoned", now)
                self.pools.by_id.pop(pid, None)
                self.store.removed(pid)
                return "released", None
            return "released", (pool if self._member_left(pool, "released", now) else None)

    def reconcile(self, client_key: str, reported_kernel: str) -> bool:
        """Release an incompatible FLA task and report whether a live assignment remains."""
        with self.pools.lock:
            pid = self.pools.by_client.get(client_key)
            pool = self.pools.by_id.get(pid) if pid else None
            current = self.live.round_state["current_round"]
            if not pool or pool["status"] != "training" or pool.get("round", current) != current:
                return False
            task_id = pool.get("task_id")
            task = self.tasks.get(task_id)
            if not task or task.get("round") != current:
                return False

            # A failed /fl/task/release must not pin a Torch-only client to the
            # same FLA task. Preserve submitted work and the other peers' kernel.
            target = pool.get("target_deltanet_kernel") or task.get("targetDeltaNetKernel")
            if (self.model_version != "v1.7" or reported_kernel != "torch" or target != "fla"
                    or (pool.get("target_autocast") or self.cross_check["TARGET_AUTOCAST"]) == "fp32"):
                return True
            # The pool lock is reentrant. Check and release the same assignment atomically.
            status, to_complete = self.release(task_id, client_key, time.time())
        if to_complete is not None:
            self.complete(to_complete)
        return status != "released"

    def task_alive_for(self, task_id: str, client_key: str) -> bool:
        meta = self.tasks.get(task_id)
        if not meta or meta.get("round") != self.live.round_state["current_round"]: return False
        with self.pools.lock:
            pool = self.pools.by_id.get(meta.get("poolId"))
            return bool(pool) and pool["status"] == "training" and client_key in pool["clients"]
