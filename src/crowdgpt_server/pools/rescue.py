"""Rescue seats: the empty seat of a pool that lost a member, offered to another client so that the
work the others already did is not thrown away."""
import logging
import time
from typing import Any, Dict, Optional

from crowdgpt_server.model.state import ModelState
from crowdgpt_server.pools.actors import has_same_actor
from crowdgpt_server.pools.compat import Compatibility, norm_opt
from crowdgpt_server.pools.sizing import LEGACY_CLIENT_LR, TaskSizer, measured_tok_s
from crowdgpt_server.pools.state import PoolState
from crowdgpt_server.pools.store import PoolStore
from crowdgpt_server.pools.waiting import WaitingClients
from crowdgpt_server.public_log import PublicLog

log = logging.getLogger(__name__)


class RescueSeats:
    """Hold ``pools.lock`` to use it."""

    def __init__(self, pools: PoolState, hardware: Dict[str, dict], *, waiting: WaitingClients, model: ModelState,
                 compat: Compatibility, sizer: TaskSizer, store: PoolStore, publog: PublicLog,
                 round_state: Dict[str, Any], cross_check: Dict[str, Any], matchmaking: Dict[str, Any],
                 max_seq_len: int, max_stale_steps: int, round_end_margin_s: float):
        self.pools = pools
        self.hardware = hardware                      # client key -> reported hardware
        self.waiting = waiting
        self.model = model
        self.compat = compat
        self.sizer = sizer
        self.store = store
        self.publog = publog
        self.round_state = round_state
        self.cross_check = cross_check
        self.matchmaking = matchmaking
        self.max_seq_len = max_seq_len
        self.max_stale_steps = max_stale_steps        # a delta older than this is not applied
        self.round_end_margin_s = round_end_margin_s

    def deadline(self, pool: dict, now: float) -> Optional[float]:
        """When a rescue seat opened now would have to be done, or None if this pool can't have one."""
        if not self.matchmaking.get("RESCUE_ENABLED", False): return None
        # The rescue seat is not saved, so a pool reloaded after a restart may already have had its
        # one: those keep the old rule.
        if pool.get("power") or pool.get("restored") or "rescue" in pool: return None
        base = pool.get("base_step")
        if base is None or self.model.step - int(base) > self.max_stale_steps // 2: return None
        left = self.sizer.round_time_left_s() - self.round_end_margin_s
        if left < self.matchmaking.get("RESCUE_MIN_LEFT_S", 15 * 60): return None
        return min(now + self.matchmaking["POOL_COMPLETE_S"], now + left)

    def open(self, pool: dict, reason: str, now: float) -> bool:
        """Offer the pool's empty seat, with the same task, to another client (once per pool)."""
        deadline = self.deadline(pool, now)
        if deadline is None: return False
        pool["rescue"] = {"reason": reason, "opened_at": now, "deadline": deadline,
                          "open": True, "by": None, "taken_at": None}
        self.publog.event("pool_rescue", pool=pool["pool_id"], state="opened", reason=reason)
        log.info(f"🛟 Pool {pool['pool_id']}: rescue seat open ({reason}), "
                 f"{(deadline - now) / 60:.0f} min to deliver, {len(pool['deltas'])} delta(s) in")
        return True

    def fits(self, pool: dict, client_key: str, hw_sig: tuple, now: float) -> bool:
        """True if client_key can take this pool's open rescue seat and still deliver in time."""
        rescue = pool.get("rescue") or {}
        if pool.get("status") != "training" or not rescue.get("open"): return False
        if pool.get("round") != self.round_state["current_round"]: return False
        if not pool["clients"]: return False
        if client_key in pool.get("left", ()) or client_key in pool["clients"]: return False
        if now >= rescue["deadline"]: return False
        # The joiner gets the pool's own base, but the live weights move on while the seat waits and
        # _stale_pool_scale damps the result for every step of that.
        base = pool.get("base_step")
        if base is None or self.model.step - int(base) > self.max_stale_steps // 2: return False
        # The task is already fixed: the joiner has to train it exactly as the members did.  An
        # fp32 pool accepts any precision, and the optimizer is checked against the target below.
        if not self.compat.compatible(hw_sig, pool["hardware_sig"],
                                      allow_fallback=(pool.get("target_autocast") == "fp32")):
            return False
        can_fp32, can_8bit = self.compat.opt_caps(client_key)
        target_opt = norm_opt(pool.get("target_optimizer"))
        if (target_opt == "adamw8bit" and not can_8bit) or (target_opt == "adamw_fp32" and not can_fp32):
            return False
        if has_same_actor(pool, client_key, self.hardware): return False
        hw = self.hardware.get(client_key) or {}
        if pool.get("target_deltanet_kernel") == "fla" and (hw.get("deltanet_kernel") or "").strip().lower() != "fla":
            return False
        # The pool's LR schedule was negotiated with its members (TaskSizer.target_lr, target_warmup_steps): an
        # older client that can't follow it would train a different schedule than its partner.
        if int(pool.get("target_warmup_steps") or 0) > 0 and not hw.get("supports_target_warmup"):
            return False
        _lr = pool.get("target_lr")
        if _lr is not None and abs(float(_lr) - LEGACY_CLIENT_LR) > 1e-12 and not hw.get("supports_target_lr"):
            return False
        tok_s = measured_tok_s(hw, pool.get("target_autocast"))
        if not tok_s: return False   # unmeasured: no way to tell whether it makes the deadline
        bs = self.cross_check["TARGET_BATCH_SIZE"] or max(1, int(hw.get("bs") or 1))
        need_s = (int(pool.get("target_steps") or 0) * bs * self.max_seq_len / tok_s
                  + self.matchmaking.get("RESCUE_DL_MARGIN_S", 300))
        return need_s <= rescue["deadline"] - now

    def take(self, client_key: str, hw_sig: tuple, existing_solo: Optional[dict]) -> Optional[dict]:
        """Give client_key the oldest open rescue seat it fits, or None.  Caller holds the pool lock."""
        now = time.time()
        seats = sorted((p for p in self.pools.by_id.values() if (p.get("rescue") or {}).get("open")),
                       key=lambda p: p["rescue"]["opened_at"])
        pool = next((p for p in seats if self.fits(p, client_key, hw_sig, now)), None)
        if pool is None: return None
        if existing_solo is not None and existing_solo is not pool:
            try: existing_solo["clients"].remove(client_key)
            except ValueError: pass
            if not existing_solo["clients"]:
                self.pools.by_id.pop(existing_solo["pool_id"], None)
                self.store.removed(existing_solo["pool_id"])
        pool["clients"].append(client_key)
        pool["last_activity"] = now
        self.pools.by_client[client_key] = pool["pool_id"]
        pool["rescue"].update(open=False, by=client_key, taken_at=now)
        self.store.joined(pool, client_key)
        self.waiting.clear(client_key)
        self.publog.event("pool_rescue", pool=pool["pool_id"], state="taken", reason=pool["rescue"]["reason"])
        log.info(f"🛟 {client_key}: takes the rescue seat in pool {pool['pool_id']} "
                 f"({(pool['rescue']['deadline'] - now) / 60:.0f} min left, "
                 f"{len(pool['deltas'])} delta(s) in)")
        return pool
