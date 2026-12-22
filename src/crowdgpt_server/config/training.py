"""Settings for the server's side of training: how deltas change the model, and how long a round lasts."""
import os
from typing import Any, Dict

from .env import env_float


def training_settings() -> Dict[str, Any]:
    return {
        "CONSENSUS_REQUIRED": 1, "CHECKPOINT_INTERVAL": 1,
        "MAX_CHECKPOINTS": int(os.getenv("CROWDGPT_MAX_CHECKPOINTS", "1")),
        "DELTA_NORM_BASE": 500.0, "DELTA_NORM_ABSOLUTE_MAX": 5000.0,
        # DiLoCo's standard outer LR with true Nesterov momentum (beta=0.9) is 0.7 (arXiv 2311.08105).
        "SERVER_LR": env_float("CROWDGPT_SERVER_LR", 0.7), "WEIGHT_DECAY": 0.00,
        "MAX_WEIGHT_NORM": 10000000000.0,
        # A3: per-delta clip is a tripwire, not a routine nonlinearity (~10x the norm a normal
        # round produces).  When it fires it is logged; tune it from the sweep's measured ‖Δ‖.
        "MAX_DELTA_APPLY_NORM": env_float("CROWDGPT_MAX_DELTA_APPLY_NORM", 12000.0),
        "LR_DECAY_STEPS": 50_000, "MIN_LR_MULT": 0.05,
        "IP_TIMEOUT_S": 900, "SHARD_TIMEOUT_S": 1800, "CLEANUP_INTERVAL_S": 60,
        "SHUFFLE_CHUNKS": True,
    }


def round_settings() -> Dict[str, Any]:
    return {
        "MAX_ROUND_HOURS": 3.0, "TARGET_SUBMISSION_HOURS": 1.0,
        "MIN_CLIENTS_TO_AGGREGATE": 1, "CLIENT_TIMEOUT_HOURS": 2.5,
        "AGGREGATION_COOLDOWN_SEC": 120, "ULTIMATUM_THRESHOLD": 0.90, "ULTIMATUM_TIMEOUT_MIN": 30,
    }
