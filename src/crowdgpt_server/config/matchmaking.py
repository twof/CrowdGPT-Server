"""Settings for matchmaking: pool size and timeouts, the end of a round, and power users."""
import math
import os
from typing import Any, Dict, NamedTuple

from crowdgpt_server.pool_policy import resolve_overflow_max, resolve_starved_s

from .env import env_float, env_int


class RoundEnd(NamedTuple):
    margin_s: int
    min_train_s: int


# A pool whose training runs past the round boundary is force-completed by the watchdog with
# however many deltas arrived, and a single delta is never merged: that is how ~25% of pools
# were discarded (a 30-45 min task started at a uniform point in a 180 min round crosses the
# end one time in four).  So a pool is only activated with a step count that fits the round
# that is left, and no task is handed out when the remaining time cannot hold training plus
# the upload.  MARGIN is the reserve for the delta upload and the merge; MIN_TRAIN is the
# shortest training that is still worth a pool.
def round_end() -> RoundEnd:
    return RoundEnd(margin_s=env_int("CROWDGPT_ROUND_END_MARGIN_S", 300), min_train_s=env_int("CROWDGPT_ROUND_END_MIN_TRAIN_S", 600))


def matchmaking_settings() -> Dict[str, Any]:
    settings = {
        # A pool is a DUO.  The rescue seat made it a trio whenever anybody was starved, and a
        # trio needs 3/3 deltas before it can complete: measured on 2026-12-02 with 22 clients,
        # 4 of the 6 training pools were trios and none of them completed, while every
        # submission landed as "1/3" or "2/3".  A third client only has a job when the two
        # members DISAGREE (arbitration), never as an up-front seat.
        "POOL_SIZE":         env_int("CROWDGPT_POOL_SIZE", 2),
        "POOL_OVERFLOW_MAX": env_int("CROWDGPT_POOL_OVERFLOW_MAX", 0),
        "STARVED_ADMIT_S":   env_int("CROWDGPT_STARVED_ADMIT_S", 600),
        # POOL_TIMEOUT_S is the *ticket* TTL and stays longer than a round on purpose: a CPU peer
        # legitimately needs hours, and shortening it here would answer its upload with 403
        # ticket_expired.  POOL_COMPLETE_S is the separate completion deadline: a duo must
        # resolve inside its round instead of waiting for a member that will never deliver.
        "POOL_TIMEOUT_S":    env_int("CROWDGPT_POOL_TIMEOUT_S", 4 * 60 * 60),
        "POOL_COMPLETE_S":   env_int("CROWDGPT_POOL_COMPLETE_S", 75 * 60),
        # Share of POOL_COMPLETE_S a pool's slowest MEASURED member may spend training (clients
        # that send X-Client-Tokens-Per-Sec).  The rest is for the weight download, the upload
        # and the partner.  0 turns the throughput cap off; values above 1 are clamped to 1.
        "STEP_BUDGET_FRACTION": env_float("CROWDGPT_STEP_BUDGET_FRACTION", 0.6),
        # Assumed tok/s for a member that sent NO measured throughput (first task on a
        # device, or a client too old to send X-Client-Tokens-Per-Sec).  Such a member
        # used to be ignored by both step caps, so a fast-looking peer (or nobody)
        # sized its task and a slow unmeasured member trained flat-out into the
        # round/pool deadline and had its work discarded.  Now it BINDS at this
        # assumed rate -- the slowest GPU/CPU measured in the fleet (890M iGPU ~450
        # tok/s, CPU ~150 tok/s) -- until its first measured task replaces the
        # assumption.  0 restores the old ignore-unmeasured behaviour.
        "UNMEASURED_TOK_S": env_float("CROWDGPT_UNMEASURED_TOK_S", 450.0),
        "UNMEASURED_CPU_TOK_S": env_float("CROWDGPT_UNMEASURED_CPU_TOK_S", 150.0),
        "FORMING_TIMEOUT_S": env_int("CROWDGPT_FORMING_TIMEOUT_S", 30 * 60),
        "HW_BS_TOLERANCE":   env_float("CROWDGPT_HW_BS_TOLERANCE", 1.0),
        # v2.2: solo BF16 pools dissolve after BF16_SOLO_DISSOLVE_S.
        "BF16_SOLO_DISSOLVE_S": env_int("CROWDGPT_BF16_SOLO_DISSOLVE_S", 30 * 60),
        # v2.2: solo FP32 pools dissolve after FP32_SOLO_DISSOLVE_S.
        # Default = 60 min so bf16 clients in solo bf16 pools (dissolving at 30 min)
        # have time to free up and join a still-forming fp32 pool before it dissolves.
        # Prevents the pathological loop where 1 fp32 + 1 bf16 client both dissolve
        # at the same time, both retry, both create solo pools, repeat forever.
        "FP32_SOLO_DISSOLVE_S": env_int("CROWDGPT_FP32_SOLO_DISSOLVE_S", 60 * 60),
        # After waiting solo for FALLBACK_WAIT_S, allow cross-generation bf16 peers to pair in
        # forced-fp32 and adamw8bit/adamw_fp32 peers to pair in forced-adamw_fp32 so multi-GPU
        # and mixed-hardware fleets don't deadlock for 30 min. Same-actor guard and mandatory
        # cross-check remain strictly enforced. 0 disables fallback.
        "FALLBACK_WAIT_S": env_int("CROWDGPT_MATCH_FALLBACK_S", 90),
        # When a duo is left with one useful member (the other went silent, handed its task back,
        # or is too slow for POOL_COMPLETE_S), the empty seat is offered with the SAME task to
        # another client instead of discarding the delta already delivered.  Unlike the old
        # overflow seat this never grows the pool's target: it still closes at POOL_SIZE deltas.
        "RESCUE_ENABLED":     os.getenv("CROWDGPT_POOL_RESCUE", "1") != "0",
        # Round time a rescue seat needs to be worth opening, after the margin of round_end().
        "RESCUE_MIN_LEFT_S":  env_int("CROWDGPT_RESCUE_MIN_LEFT_S", 15 * 60),
        # Added to a candidate's projected training time for the weight download.
        "RESCUE_DL_MARGIN_S": env_int("CROWDGPT_RESCUE_DL_MARGIN_S", 300),
    }
    if settings["FALLBACK_WAIT_S"] < 0: settings["FALLBACK_WAIT_S"] = 0
    if settings["POOL_SIZE"] < 2: settings["POOL_SIZE"] = 2
    if settings["BF16_SOLO_DISSOLVE_S"] < 60: settings["BF16_SOLO_DISSOLVE_S"] = 60
    if settings["FP32_SOLO_DISSOLVE_S"] < 60: settings["FP32_SOLO_DISSOLVE_S"] = 60
    _sbf = settings["STEP_BUDGET_FRACTION"]
    settings["STEP_BUDGET_FRACTION"] = min(1.0, max(0.0, _sbf)) if math.isfinite(_sbf) else 0.6
    for _uk, _ud in (("UNMEASURED_TOK_S", 450.0), ("UNMEASURED_CPU_TOK_S", 150.0)):
        _uv = settings[_uk]
        settings[_uk] = _uv if (math.isfinite(_uv) and _uv >= 0) else _ud
    # Sanity: fp32 solo must outlast bf16 solo, otherwise the mixed-client
    # infinite-loop case comes back. If someone configured them backwards,
    # bump FP32 to BF16 + FORMING_TIMEOUT_S.
    if settings["FP32_SOLO_DISSOLVE_S"] <= settings["BF16_SOLO_DISSOLVE_S"]:
        settings["FP32_SOLO_DISSOLVE_S"] = (
            settings["BF16_SOLO_DISSOLVE_S"] + settings["FORMING_TIMEOUT_S"]
        )
    settings["POOL_OVERFLOW_MAX"] = resolve_overflow_max(settings["POOL_OVERFLOW_MAX"])
    settings["STARVED_ADMIT_S"] = resolve_starved_s(settings["STARVED_ADMIT_S"])
    return settings


# Admin-designated accounts (see /api/admin/power_user).  They behave exactly like everybody else when a pool is
# available, but never have to wait for peers: with no suitable pool they train SOLO immediately and can submit
# back-to-back.  Solo deltas skip the cohort cross-check (there is nobody to compare with), so they are fenced:
#   * only logged-in accounts can be power users (never anonymous ip: clients),
#   * the usual submit-time checks still apply (finite, norm clamp, token clamp, ban/quota),
#   * the aggregation re-checks norms, clips, and the loss ratchet can still roll everything back,
#   * ALL solo power deltas of a round are merged into ONE pseudo-pool, so however often a power user submits,
#     the group counts once, scaled by POWER_SOLO_WEIGHT (default 0.5 = half a cross-checked pool).
def power_settings() -> Dict[str, Any]:
    return {
        "SOLO_WEIGHT": min(1.0, max(0.05, env_float("CROWDGPT_POWER_SOLO_WEIGHT", 1.0))),
        # Solo has no cross-check partner, so it is accepted after the finite/norm sanity check.
        # On by default; set CROWDGPT_POWER_SOLO_ENABLED=0 to require a peer.
        "SOLO_ENABLED": os.getenv("CROWDGPT_POWER_SOLO_ENABLED", "1") == "1",
        # 1 (default): a power user joins ANY compatible forming pool that already has someone in it.
        # 0: only join a pool that their arrival completes; otherwise train solo right away (never waits).
        "JOIN_ANY_POOL": os.getenv("CROWDGPT_POWER_JOIN_ANY_POOL", "0") == "1",
    }
