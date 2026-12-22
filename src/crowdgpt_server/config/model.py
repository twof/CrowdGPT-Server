"""Settings for the model: ranks, fresh weights and the snapshots kept for slow clients."""
import os
from typing import Any, Dict


def lora_settings(dim: int) -> Dict[str, Any]:
    return {
        "FULL_RANK": dim,
        "RANK_TIERS": {"minimal": 32, "low": 64, "medium": 128, "high": 256,
                       "ultra": 512, "extreme": 1024, "max": 2048, "full": dim},
        "DEFAULT_RANK": dim, "WEIGHT_BY_RANK": True, "LOG_EFFECTIVE_RANK": True,
    }


# Fresh-run initialisation (PLAN.md §4): N(0,0.02) for every weight matrix, LayerNorm
# weight 1 / bias 0.  "flat" keeps the pre-v2 behaviour of drawing N(0,0.02) for *all*
# base parameters, LayerNorm included — that is what v1 actually ran with, and its
# ln1.weight started at rms 0.02 instead of 1.  Kept selectable so the two runs stay
# comparable; the documented init is the default.
def init_mode() -> str:
    mode = (os.getenv("CROWDGPT_INIT_MODE", "ln_identity") or "ln_identity").strip().lower()
    return mode if mode in ("ln_identity", "flat") else "ln_identity"


# Default 1 preserves minimal disk footprint; disk-backed snapshots use ~0 MB anonymous RAM
# even when many slow clients stream overlapping steps simultaneously.
def snapshot_ring() -> int:
    return max(1, int(os.getenv("CROWDGPT_SNAPSHOT_RING", "1")))
