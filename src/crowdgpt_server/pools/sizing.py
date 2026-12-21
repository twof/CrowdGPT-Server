"""How much a pool trains and by when: step count, learning rate, warmup and deadline."""
import logging
import math
import time
from typing import Any, Dict, Optional, Tuple

log = logging.getLogger(__name__)

LEGACY_CLIENT_LR = 1e-4
MAX_TARGET_LR = 1e-2
DEFAULT_TARGET_WARMUP_STEPS = 10
MAX_TARGET_WARMUP_STEPS = 32


def measured_tok_s(hw, precision: Optional[str] = None) -> Optional[float]:
    """Measured training throughput for one member in `precision` ('bf16' or 'fp32'), or None.

    Reads per-precision headers (X-Client-Tokens-Per-Sec-Bf16 / -Fp32) before falling
    back to the legacy X-Client-Tokens-Per-Sec header:
    - For 'bf16': prefer tok_s_bf16; if absent, fall back to legacy tok_s (or tok_s_fp32),
      which is a conservative lower bound on bf16-native GPUs.
    - For 'fp32': prefer tok_s_fp32; if absent and tok_s_bf16 is present, return None so
      an unmeasured fp32 rate is not overestimated from a ~2x faster bf16 measurement;
      otherwise (legacy client without per-precision headers) fall back to tok_s.
    - For None / other: legacy tok_s, or min of any present per-precision rates.
    """
    hw = hw or {}
    def _valid(v):
        if v is None or isinstance(v, bool): return None
        try: r = float(v)
        except Exception: return None
        return r if math.isfinite(r) and r > 0 else None
    prec = str(precision or "").strip().lower()
    r_bf16 = _valid(hw.get("tok_s_bf16"))
    r_fp32 = _valid(hw.get("tok_s_fp32"))
    r_legacy = _valid(hw.get("tok_s"))
    if prec == "bf16":
        if r_bf16 is not None: return r_bf16
        return r_legacy if r_legacy is not None else r_fp32
    if prec == "fp32":
        if r_fp32 is not None: return r_fp32
        if r_bf16 is not None: return None
        return r_legacy
    if r_legacy is not None: return r_legacy
    rates = [r for r in (r_bf16, r_fp32) if r is not None]
    return min(rates) if rates else None


class TaskSizer:
    """Reads the live round clock and client hardware, which server.py keeps updating."""

    def __init__(self, hardware: Dict[str, dict], round_state: Dict[str, Any], cross_check: Dict[str, Any],
                 matchmaking: Dict[str, Any], max_seq_len: int, round_end_margin_s: float):
        self.hardware = hardware            # client key -> reported hardware
        self.round_state = round_state
        self.cross_check = cross_check      # CROSS_CHECK settings
        self.matchmaking = matchmaking      # MATCHMAKING settings
        self.max_seq_len = max_seq_len
        self.round_end_margin_s = round_end_margin_s    # kept free at the end of a round for uploads and the merge

    def effective_tok_s(self, hw, precision: Optional[str] = None) -> Tuple[Optional[float], bool]:
        """(tok/s, assumed) for one pool member: its measured rate for `precision` ('bf16'
        or 'fp32', or legacy tok_s when None), or the assumed UNMEASURED_* rate when it sent
        none.  An unmeasured member must still bind the step caps at a conservative rate --
        ignoring it sized the pool by its fastest measured peer and discarded the unmeasured
        member's unfinished work.  (None, False) only when no rate is measured and the
        assumed rate is configured off (0)."""
        hw = hw or {}
        rate = measured_tok_s(hw, precision)
        if rate is not None:
            return rate, False
        defaults = {"UNMEASURED_TOK_S": 450.0, "UNMEASURED_CPU_TOK_S": 150.0}
        key = "UNMEASURED_CPU_TOK_S" if str(hw.get("backend") or "").upper() == "CPU" else "UNMEASURED_TOK_S"
        try: assumed = float(self.matchmaking.get(key, defaults[key]))
        except Exception: return None, False
        if not math.isfinite(assumed) or assumed <= 0: return None, False
        return assumed, True

    def throughput_step_cap(self, pool_id: str, clients: list, steps: int, precision: Optional[str] = None) -> Tuple[int, Optional[float], bool, str]:
        """Lower a pool's micro-step count so its slowest member finishes in time.

        `steps` is the VRAM-based count.  The budget is STEP_BUDGET_FRACTION x POOL_COMPLETE_S of
        training; a member fits floor(budget_s x tok_s / tokens per micro-step) micro-steps, and
        the pool takes the smallest fit.  tok_s is the member's measured rate for the pool's
        `precision` ('bf16' or 'fp32'), or the assumed UNMEASURED_TOK_S when it sent none (see
        effective_tok_s).  A capped count is rounded down to whole accumulation windows (the
        client scales every micro-step by 1/accum, so a partial last window would be an
        under-weighted optimizer step) and never drops below two optimizer steps.  The result is
        never above `steps`.
        Returns (steps, tok/s of the binding member or None, binding rate was assumed,
        note for the pacing log).
        """
        frac = self.matchmaking["STEP_BUDGET_FRACTION"]
        if frac <= 0: return steps, None, False, ""
        budget_s = frac * self.matchmaking["POOL_COMPLETE_S"]
        fit, tok_s, assumed = None, None, False
        for c in clients:
            hw = self.hardware.get(c) or {}
            rate, is_assumed = self.effective_tok_s(hw, precision)
            if not rate: continue
            # Strict mode trains every member at TARGET_BATCH_SIZE; per_client_bs (0) at its own bs.
            bs = self.cross_check["TARGET_BATCH_SIZE"] or max(1, int(hw.get("bs") or 1))
            n = int(budget_s * rate // (bs * self.max_seq_len))
            if fit is None or n < fit: fit, tok_s, assumed = n, rate, is_assumed
        if fit is None: return steps, None, False, ""
        budget_min = budget_s / 60
        label = f"slowest assumed {tok_s:,.0f} tok/s (unmeasured)" if assumed else f"slowest {tok_s:,.0f} tok/s"
        if fit >= steps:
            return steps, tok_s, assumed, f", {label} fits {steps} in {budget_min:.0f} min"
        accum = max(1, self.cross_check["TARGET_ACCUM_STEPS"])
        capped = min(steps, max(2 * accum, fit // accum * accum))
        if capped > fit:
            log.warning(f"⚠️ Pool {pool_id}: {label} fits only {fit} "
                        f"micro-steps in {budget_min:.0f} min; using {capped} (floor: 2 optimizer steps)")
        return capped, tok_s, assumed, f", {label} caps {steps}→{capped} ({budget_min:.0f} min budget)"

    def round_time_left_s(self) -> float:
        """Seconds until the round the coordinator is serving closes (inf if unconfigured)."""
        try:
            if "round_duration_hours" not in self.round_state or "round_start_time" not in self.round_state:
                return float("inf")
            return (self.round_state["round_duration_hours"] * 3600.0
                    - (time.time() - self.round_state["round_start_time"]))
        except Exception:
            return float("inf")

    def round_step_cap(self, pool_id: str, clients: list, steps: int, precision: Optional[str] = None) -> Tuple[int, str]:
        """Cut a pool's micro-steps so its training ends before the round does.

        The completion deadline (75 min) and the round boundary are two different clocks, and a
        pool that respects the first can still cross the second: the watchdog force-completes it
        with one delta and the cross-check discards both.  Sizing the pool to the time left, minus
        the upload margin, is what keeps a duo alive across a round end.  Rates are effective
        rates (effective_tok_s for the pool's precision): an unmeasured member binds at the
        assumed UNMEASURED_TOK_S instead of being ignored, so conversion to seconds always has a
        rate unless the assumption is configured off.
        """
        left_raw = self.round_time_left_s()
        if not math.isfinite(left_raw):
            return steps, ""
        left = left_raw - self.round_end_margin_s
        if left <= 0: return 0, f", round closes in {left_raw / 60:.0f} min"
        rate, rate_assumed = None, False
        for c in clients:
            r, is_assumed = self.effective_tok_s(self.hardware.get(c) or {}, precision)
            if r and (rate is None or r < rate): rate, rate_assumed = r, is_assumed
        if not rate: return steps, ""
        bs = self.cross_check["TARGET_BATCH_SIZE"] or max(1, int((self.hardware.get(clients[0]) or {}).get("bs") or 1))
        accum = max(1, self.cross_check["TARGET_ACCUM_STEPS"])
        fit = int(left * rate // (bs * self.max_seq_len)) // accum * accum
        if fit >= steps: return steps, ""
        if fit < 2 * accum:
            log.info(f"⏳ Pool {pool_id}: {left / 60:.0f} min of training left in the round — too "
                     f"short for {2 * accum} optimizer steps, not activating")
        note = f", {left / 60:.0f} min left caps {steps}→{max(0, fit)}"
        if rate_assumed: note += f" (unmeasured assumed {rate:,.0f} tok/s)"
        return fit, note

    def pool_deadline(self, pool: dict, now: float) -> float:
        """When the coordinator stops waiting for this pool's deltas (epoch seconds)."""
        rescue = pool.get("rescue")
        if rescue: return float(rescue["deadline"])
        return min(float(pool.get("activated_at", now)) + self.matchmaking["POOL_COMPLETE_S"],
                   now + self.round_time_left_s())

    def target_warmup_steps(self, pool: dict) -> int:
        """Pool-wide cold-start linear LR warmup (in optimizer steps), negotiated by capability.
        - Every member advertised `X-Client-Target-Warmup: 1` → use `self.cross_check["TARGET_WARMUP_STEPS"]`.
        - Any member is an older client (<= 4.22, no warmup) → return `0` so mixed rolling-upgrade
          cohorts stay aligned for cross-check.
        """
        configured = int(self.cross_check.get("TARGET_WARMUP_STEPS") or 0)
        if configured <= 0 or configured > MAX_TARGET_WARMUP_STEPS:
            return 0
        clients = pool.get("clients") or []
        if not clients:
            return 0
        for c in clients:
            if not (self.hardware.get(c) or {}).get("supports_target_warmup"):
                return 0
        return configured

    def target_lr(self, pool: dict) -> float:
        """Pool-wide inner learning rate, negotiated by client capability.
        - Every member advertised `X-Client-Target-Lr: 1` → eligible for `self.cross_check["TARGET_LR"]`.
        - Whenever `TARGET_LR > 1e-4`, unconditionally require `TARGET_WARMUP_STEPS > 0` AND every
          member advertising `X-Client-Target-Warmup: 1`. Cold-start AdamW without warmup diverges
          on step 1 above `1e-4`, so disabling warmup or pairing any `<= 4.22` client always falls
          back safely to `LEGACY_CLIENT_LR` (`1e-4`).
        """
        configured = float(self.cross_check.get("TARGET_LR", LEGACY_CLIENT_LR))
        if not math.isfinite(configured) or configured <= 0.0 or configured > MAX_TARGET_LR:
            configured = LEGACY_CLIENT_LR
        if abs(configured - LEGACY_CLIENT_LR) <= 1e-12:
            return configured
        clients = pool.get("clients") or []
        if not clients:
            return LEGACY_CLIENT_LR
        if configured > LEGACY_CLIENT_LR:
            warmup_cfg = int(self.cross_check.get("TARGET_WARMUP_STEPS") or 0)
            if warmup_cfg <= 0 or warmup_cfg > MAX_TARGET_WARMUP_STEPS:
                return LEGACY_CLIENT_LR
        for c in clients:
            hw = self.hardware.get(c) or {}
            if not hw.get("supports_target_lr"):
                return LEGACY_CLIENT_LR
            if configured > LEGACY_CLIENT_LR and not hw.get("supports_target_warmup"):
                return LEGACY_CLIENT_LR
        return configured
