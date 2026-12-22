"""How much one pool's delta counts in an aggregation."""
import math
from typing import Optional

from crowdgpt_server.deltas.files import delta_opt_steps, pool_token_count


def server_lr(step: int, config: dict) -> float:
    base = config["SERVER_LR"]
    floor = config.get("MIN_LR_MULT", 0.05)
    total = config.get("LR_DECAY_STEPS", 50_000)
    if total <= 0: return base
    progress = min(1.0, max(0.0, step / total))
    mult = floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))
    return base * mult


def stale_pool_scale(weight_step: Optional[int], cur_step: int, half_steps: float) -> float:
    """Smoothly damp online deltas trained from stale base weights: 1 / (1 + lag / half_steps)."""
    if half_steps <= 0.0 or weight_step is None:
        return 1.0
    try:
        lag = max(0, int(cur_step) - int(weight_step))
    except (TypeError, ValueError):
        return 1.0
    return 1.0 / (1.0 + lag / half_steps)


def round_ref_steps(local_steps, cross_check: dict) -> int:
    """Optimizer steps a round of `local_steps` chunks contains (A3's `n_ref`).

    Derived from mainline's own accumulation target: `ceil(chunks / TARGET_ACCUM_STEPS)`,
    i.e. with the shipped default accum of 8: 63 steps for a 500-chunk round and 250 for
    a 2000-chunk round (at accum=32 those are 16 and 63). 0 when unknown.
    """
    try: local = int(local_steps or 0)
    except (TypeError, ValueError): local = 0
    try: accum = max(1, int(cross_check.get("TARGET_ACCUM_STEPS") or 32))
    except (TypeError, ValueError): accum = 32
    return max(1, int(math.ceil(local / accum))) if local > 0 else 0


def step_scale(n_ref: int, md: Optional[dict]) -> float:
    """A3: target optimizer steps / delta optimizer steps, clamped to [0.5, 2.0].

    The clamp keeps bad or hostile metadata from inverting or blowing up a delta; legacy
    deltas (no `optimizerSteps`) are applied unscaled.
    """
    if n_ref <= 0: return 1.0
    n = delta_opt_steps(md)
    if n is None: return 1.0
    return min(2.0, max(0.5, float(n_ref) / float(n)))


def verified_tokens(pool_result: dict, *, cross_check: dict, max_seq_len: int) -> int:
    """Server-bounded unique token count for fixed-unit online weighting.

    Client-reported ``tokensProcessed`` is untrusted and summed across duplicate
    cross-check peers. Bounding per-peer reported tokens by the server-assigned
    ``target_steps * target_bs * max_seq_len`` prevents inflated client headers from
    scaling up the pool weight without reintroducing a fleet-size cap.
    """
    raw = pool_token_count(pool_result)
    n_deltas = max(1, len(pool_result.get("deltas") or []))
    per_peer = (raw // n_deltas) if raw > 0 else 0
    t_steps = int(pool_result.get("target_steps") or 0)
    t_bs = int(pool_result.get("target_bs") or cross_check.get("TARGET_BATCH_SIZE") or 2)
    if t_steps <= 0:
        t_steps = int(cross_check.get("TARGET_LOCAL_STEPS") or 500)
    assigned = max(1, t_steps * max(1, t_bs) * max(1, max_seq_len))
    return min(per_peer, assigned) if per_peer > 0 else 0
