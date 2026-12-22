"""Settings for the cross-check: what the members of a pool train with, and when their deltas count as different."""
import math
import os
from typing import Any, Dict, NamedTuple

from crowdgpt_server.pools.sizing import DEFAULT_TARGET_WARMUP_STEPS, LEGACY_CLIENT_LR, MAX_TARGET_LR, MAX_TARGET_WARMUP_STEPS

from .env import env_float, env_int


def cross_check_settings() -> Dict[str, Any]:
    settings = {
        "ENABLED": os.getenv("CROWDGPT_CROSS_CHECK_ENABLED", "1") == "1",
        "COHORT_SIZE": env_int("CROWDGPT_COHORT_SIZE", 3),
        "MAX_OVERFLOW": env_int("CROWDGPT_COHORT_MAX_OVERFLOW", 1),
        "TARGET_BATCH_SIZE": env_int("CROWDGPT_TARGET_BATCH_SIZE", 2),
        "TARGET_ACCUM_STEPS": env_int("CROWDGPT_TARGET_ACCUM_STEPS", 8),
        "TARGET_LOCAL_STEPS": env_int("CROWDGPT_TARGET_LOCAL_STEPS", 500),
        "TARGET_AUTOCAST": os.getenv("CROWDGPT_TARGET_AUTOCAST", "any").strip().lower(),
        "TARGET_OPTIMIZER": os.getenv("CROWDGPT_TARGET_OPTIMIZER", "any").strip().lower(),
        "TARGET_LR": env_float("CROWDGPT_TARGET_LR", 1e-4),
        "TARGET_WARMUP_STEPS": env_int("CROWDGPT_TARGET_WARMUP_STEPS", DEFAULT_TARGET_WARMUP_STEPS),
        # v2.0: threshold raised to 5.0 — cross-arch tolerated, same backend/prec/optim
        "DISTANCE_THRESHOLD_RATIO": env_float("CROWDGPT_CROSS_CHECK_THRESHOLD", 5.0),
        "BAN_THRESHOLD": env_int("CROWDGPT_BYZANTINE_BAN_THRESHOLD", 3),
    }
    if settings["COHORT_SIZE"] < 2: settings["COHORT_SIZE"] = 3
    if settings["MAX_OVERFLOW"] < 0: settings["MAX_OVERFLOW"] = 0
    if settings["MAX_OVERFLOW"] > 2: settings["MAX_OVERFLOW"] = 2
    if settings["TARGET_BATCH_SIZE"] < 0: settings["TARGET_BATCH_SIZE"] = 0
    if settings["DISTANCE_THRESHOLD_RATIO"] < 1.01: settings["DISTANCE_THRESHOLD_RATIO"] = 1.01
    if settings["TARGET_AUTOCAST"] not in ("bf16", "fp32", "any"): settings["TARGET_AUTOCAST"] = "bf16"
    if settings["TARGET_OPTIMIZER"] not in ("adamw_fp32", "adamw8bit", "any"):
        settings["TARGET_OPTIMIZER"] = "any"
    if (not math.isfinite(settings["TARGET_LR"])
            or settings["TARGET_LR"] <= 0.0
            or settings["TARGET_LR"] > MAX_TARGET_LR):
        settings["TARGET_LR"] = LEGACY_CLIENT_LR
    if settings["TARGET_WARMUP_STEPS"] < 0 or settings["TARGET_WARMUP_STEPS"] > MAX_TARGET_WARMUP_STEPS:
        settings["TARGET_WARMUP_STEPS"] = DEFAULT_TARGET_WARMUP_STEPS
    return settings


class TwoDeltaLimits(NamedTuple):
    max_norm_ratio: float
    min_cos: float


# Two-delta pools have no core pair to calibrate a 5x threshold against, so judge the two
# failure modes separately instead of on a raw L2 distance:
#   * norm ratio: a delta much smaller than its partner means one client ran far fewer steps,
#     or a 4.12 (full drift) sits next to a projected 4.13 (~5x smaller). Reject above 4x.
#   * cosine: the directions genuinely disagree. Reject below 0.5 (more than 60 degrees).
# A raw distance conflated the two, and after the 4.13 projection the honest deltas are small
# enough that a legitimate step-count difference looked like divergence.
def two_delta_limits() -> TwoDeltaLimits:
    return TwoDeltaLimits(env_float("CROWDGPT_N2_MAX_NORM_RATIO", 4.0), env_float("CROWDGPT_N2_MIN_COS", 0.5))


# bf16 in cross-checked pools. bf16 matmuls differ between GPU models/kernels, and over a few hundred
# steps the tiny differences grow, so honest members get flagged as divergent.
#   "off"    every cross-checked pool trains in fp32 (clients with bf16 are told to disable autocast)
#   "arch"   (default) bf16 only between members of the SAME GPU generation (same arch class AND same compute
#            capability, e.g. Ada with Ada); anything else -> fp32
#   "strict" like "arch" but also the same card model (4090 with 4090 only)
#   "on"     previous behaviour (bf16 pools may mix generations)
# Power-solo pools are not cross-checked, so they keep the client's native precision in every mode.
def pool_bf16() -> str:
    mode = (os.getenv("CROWDGPT_POOL_BF16", "arch") or "arch").strip().lower()
    return mode if mode in ("off", "arch", "strict", "on") else "arch"
