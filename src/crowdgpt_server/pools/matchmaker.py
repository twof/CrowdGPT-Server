"""Puts clients that can train the same chunk into a pool together."""
import logging
import secrets
import time
from typing import Any, Callable, Dict

from crowdgpt_server import pool_policy
from crowdgpt_server.geo.dependencies import LiveClients
from crowdgpt_server.pools.actors import has_same_actor
from crowdgpt_server.pools.compat import Compatibility, autocast_rank
from crowdgpt_server.pools.rescue import RescueSeats
from crowdgpt_server.pools.state import PoolState
from crowdgpt_server.pools.store import PoolStore
from crowdgpt_server.pools.waiting import WaitingClients

log = logging.getLogger(__name__)


class Matchmaker:
    def __init__(self, pools: PoolState, live: LiveClients, *, waiting: WaitingClients, rescue: RescueSeats,
                 compat: Compatibility, store: PoolStore, activate: Callable[[dict], bool], tasks: Dict[str, dict],
                 matchmaking: Dict[str, Any], power: Dict[str, Any]):
        self.pools = pools
        self.live = live
        self.waiting = waiting
        self.rescue = rescue
        self.compat = compat
        self.store = store
        self.activate = activate            # starts a full pool; False if it can't start now
        self.tasks = tasks                  # task id -> what its clients were asked to do
        self.matchmaking = matchmaking
        self.power = power                  # rules for power users, who may train alone

    def match(self, client_key: str, power: bool = False) -> dict:
        """Strict matching, FP32-first, with solo-pool re-matching (v2.3).

        Locked states:
          * pool is 'training'                           → return pool, never touched
          * pool is 'forming' and has 2+ clients         → return pool, never touched
        Solo forming pools:
          * kept as a fallback (no churn, no log)
          * but the client also scans every other forming pool on each poll;
            if a better-compatible pool is found, the solo pool is released
            (or popped if empty) and the client migrates.

        If no candidates and no solo pool → create a new pool from hw_sig."""
        hw_sig = self.compat.signature(client_key)
        self.waiting.mark(client_key, hw_sig)
        my_cc = self.compat.compute_cap(client_key)
        with self.pools.lock:
            pid = self.pools.by_client.get(client_key)
            existing_solo = None
            if pid:
                pool = self.pools.by_id.get(pid)
                if pool is None:
                    # Pool was popped (cleanup, admin dissolve, etc.) — stale mapping
                    self.pools.by_client.pop(client_key, None)
                else:
                    same_round = pool.get("round", self.live.round_state["current_round"]) == self.live.round_state["current_round"]
                    if not same_round:
                        self.pools.by_client.pop(client_key, None)
                    elif pool["status"] == "training":
                        # A training pool can outlive its task (round watchdog, restart, task GC).
                        # Returning it re-issued a taskId missing from the task list, so the client's
                        # heartbeat said "gone" ~25 s in, it aborted the 2 GB download, polled again,
                        # got the same dead task, and looped forever. Only hand out a live task.
                        _tm = self.tasks.get(pool.get("task_id") or "")
                        if _tm and _tm.get("round") == self.live.round_state["current_round"]:
                            self.waiting.clear(client_key)
                            return pool
                        log.warning(f"🧹 Stale training pool {pool['pool_id']}: task "
                                    f"{pool.get('task_id')} is gone — dropping it and re-matching")
                        self.pools.by_id.pop(pool["pool_id"], None)
                        self.pools.by_client.pop(client_key, None)
                        self.store.removed(pool["pool_id"])
                    elif pool["status"] == "forming" and len(pool["clients"]) > 1:
                        return pool
                    elif pool["status"] == "forming" and len(pool["clients"]) == 1:
                        existing_solo = pool
                    else:
                        # Unexpected status; treat as stale
                        self.pools.by_client.pop(client_key, None)

            # A half-done pool's empty seat first: its partner's work is already paid for.
            if not power:
                rescued = self.rescue.take(client_key, hw_sig, existing_solo)
                if rescued is not None:
                    return rescued

            # Scan candidates, EXCLUDING our own solo pool
            candidates = []
            now_mm = time.time()
            fallback_s = float(self.matchmaking.get("FALLBACK_WAIT_S", 90))
            client_waited = self.waiting.waited_s(client_key)
            my_can_fp32, my_8bit = self.compat.opt_caps(client_key)
            for pool in self.pools.by_id.values():
                if pool is existing_solo: continue
                if pool["status"] != "forming": continue
                n_pool = len(pool["clients"])
                if not pool_policy.admits(n_pool, client_waited,
                                          pool_size=self.matchmaking["POOL_SIZE"],
                                          overflow_max=self.matchmaking["POOL_OVERFLOW_MAX"],
                                          starved_s=self.matchmaking["STARVED_ADMIT_S"]):
                    continue
                strict_ok = self.compat.compatible(hw_sig, pool["hardware_sig"])
                used_fallback = False
                if not strict_ok:
                    pool_waited = max(0.0, now_mm - float(pool.get("created_at", now_mm)))
                    if fallback_s <= 0 or (client_waited < fallback_s and pool_waited < fallback_s):
                        continue
                    # Safe starvation fallback: only if both sides can run fp32-AdamW when
                    # downgrading optimizer, and self.compat.target_autocast/target_optimizer
                    # will force a single shared precision + optimizer for all pool members.
                    if not my_can_fp32 or not all(self.compat.opt_caps(c)[0] for c in pool["clients"]):
                        continue
                    if not self.compat.compatible(hw_sig, pool["hardware_sig"], allow_fallback=True):
                        continue
                    used_fallback = True
                # NEW: never let one actor occupy two slots in the same pool.
                # Closes:
                #   - one account + multiple X-Client-Device headers
                #   - N accounts registered from one IP joining the same pool
                #   - one anonymous host on the same IP joining twice
                if has_same_actor(pool, client_key, self.live.hardware):
                    log.info(f"🚫 {client_key}: skipping pool {pool['pool_id']} (same actor already present)")
                    continue
                if power and not self.power["JOIN_ANY_POOL"] and n_pool + 1 < self.matchmaking["POOL_SIZE"]: continue
                candidates.append((pool, used_fallback))

            best = None
            best_fallback = False
            if candidates:
                def _priority(item):
                    p, is_fb = item
                    pccs = self.compat.pool_ccs(p)
                    # 0 = same-cc (all pool members share my cc) → bf16 fast path
                    # 1 = anything else (mixed or unknown) → will be forced to fp32 at activation
                    same_cc = 0 if (pccs and my_cc and pccs == {my_cc}) else 1

                    # NEW v2.7: prefer pools that stay on 8bit if we can do 8bit,
                    # so 8bit-capable clients cluster and fp32-only clients don't
                    # force a whole pool of 8bit-native GPUs down to fp32.
                    pool_all_8bit = all(
                        self.compat.opt_caps(c)[1] for c in p["clients"]
                    )
                    joins_as_8bit = pool_all_8bit and my_8bit
                    if my_8bit:
                        opt_pref = 0 if joins_as_8bit else 1
                    else:
                        # We can only do fp32; any pool we join becomes fp32 anyway.
                        opt_pref = 0

                    # Strict native matches always beat starvation fallbacks; within equal
                    # compatibility, oldest waiting pool (FIFO) is filled first to prevent starvation.
                    return (1 if is_fb else 0, same_cc, opt_pref, autocast_rank(p),
                            -len(p["clients"]), float(p.get("created_at", 0.0)))
                best, best_fallback = min(candidates, key=_priority)

            if best is not None:
                if existing_solo is not None:
                    try: existing_solo["clients"].remove(client_key)
                    except ValueError: pass
                    if not existing_solo["clients"]:
                        self.pools.by_id.pop(existing_solo["pool_id"], None)
                        self.store.removed(existing_solo["pool_id"])
                    else:
                        self.store.joined(existing_solo, existing_solo["clients"][0])
                        self.store.left(existing_solo["pool_id"], client_key)
                    log.info(f"🧹 {client_key}: releasing solo pool {existing_solo['pool_id']} → joining {best['pool_id']}")
                best["clients"].append(client_key)
                best["last_activity"] = time.time()
                self.pools.by_client[client_key] = best["pool_id"]
                self.store.joined(best, client_key)
                n = len(best["clients"])
                if n > self.matchmaking["POOL_SIZE"]:
                    best["overflow"] = int(best.get("overflow", 0)) + 1
                    log.info(f"🪑 {client_key}: rescue seat in pool {best['pool_id']} "
                             f"({n} > {self.matchmaking['POOL_SIZE']}, waited {self.waiting.waited_s(client_key):.0f}s)")
                pool_ac = (best["hardware_sig"][2] if len(best["hardware_sig"]) > 2 else "any")
                log.info(f"👥 {client_key} → pool {best['pool_id']} ({n}/{self.matchmaking['POOL_SIZE']}, "
                         f"backend={hw_sig[0]}, client_ac={hw_sig[2]}, optim={hw_sig[3]}, "
                         f"pool_ac={pool_ac}, priority={'fallback-fp32' if best_fallback else 'fp32-first'})")
                target = pool_policy.activation_target(
                    pool_size=self.matchmaking["POOL_SIZE"],
                    overflow_max=self.matchmaking["POOL_OVERFLOW_MAX"],
                    starved_waiting=self.starved_peer_waiting(best),
                    forming_age_s=time.time() - float(best.get("created_at", time.time())),
                    forming_timeout_s=self.matchmaking["FORMING_TIMEOUT_S"])
                if n >= target:
                    if self.activate(best) is False:
                        # Round boundary is too close for this pair to finish even 2 optimizer steps:
                        # undo the join so we do not jam a 2/2 pool in status='forming'.
                        try: best["clients"].remove(client_key)
                        except ValueError: pass
                        if self.pools.by_client.get(client_key) == best["pool_id"]:
                            self.pools.by_client.pop(client_key, None)
                        try: self.store.left(best["pool_id"], client_key)
                        except Exception: pass
                        if existing_solo is not None:
                            if client_key not in existing_solo["clients"]:
                                existing_solo["clients"].append(client_key)
                            existing_solo["last_activity"] = time.time()
                            self.pools.by_id[existing_solo["pool_id"]] = existing_solo
                            self.pools.by_client[client_key] = existing_solo["pool_id"]
                            self.store.created(existing_solo)
                            return existing_solo
                        return {"pool_id": best["pool_id"], "clients": [], "status": "forming",
                                "round": self.live.round_state["current_round"]}
                return best

            if existing_solo is not None:
                existing_solo["last_activity"] = time.time()
                return existing_solo

            pool_id = f"p{int(time.time()*1000)}_{secrets.token_hex(3)}"
            new_pool = {"pool_id": pool_id, "clients": [client_key], "hardware_sig": hw_sig,
                "status": "forming", "created_at": time.time(), "last_activity": time.time(),
                "chunk_idx": None, "task_id": None, "target_seed": None, "target_autocast": None,
                "round": self.live.round_state["current_round"], "deltas": {}}
            self.pools.by_id[pool_id] = new_pool
            self.pools.by_client[client_key] = pool_id
            self.store.created(new_pool)
            log.info(f"🆕 {client_key} → NEW pool {pool_id} "
                     f"(backend={hw_sig[0]}, autocast={hw_sig[2]}, optim={hw_sig[3]})")
            return new_pool

    def start_solo(self, client_key: str, pool: dict) -> dict:
        """Called under the pool lock. A power user alone in a forming pool starts training right now."""
        if (self.power["SOLO_ENABLED"] and pool["status"] == "forming"
                and pool["clients"] == [client_key] and self.pools.by_id.get(pool["pool_id"]) is pool):
            pool["power"] = True
            log.info(f"⚡ {client_key}: power user, no pool available → training solo in {pool['pool_id']}")
            self.activate(pool)
        return pool

    def starved_peer_waiting(self, pool: dict) -> bool:
        """Is a compatible, distinct peer waiting past the admit threshold?

        Drives the activation target: a pool that reaches its nominal size holds for
        one more seat only while somebody is actually starved and could take it.
        """
        starved = float(self.matchmaking["STARVED_ADMIT_S"])
        for key, entry in list(self.waiting.entries.items()):
            if key in pool["clients"]:
                continue
            if time.time() - float(entry.get("since", time.time())) < starved:
                continue
            if time.time() - self.live.active.get(key, 0) > self.live.config["IP_TIMEOUT_S"]:
                continue  # stopped polling; its entry is pruned by the cleanup loop
            hw = entry.get("hw")
            if hw is None or not self.compat.compatible(hw, pool["hardware_sig"]):
                continue
            if has_same_actor(pool, key, self.live.hardware):
                continue
            return True
        return False
