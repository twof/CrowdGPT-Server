"""Running totals over the whole training run."""
from dataclasses import dataclass, field
from typing import Any, Dict


def no_totals() -> Dict[str, Any]:
    return {"totalTokens": 0, "totalSteps": 0, "lastLoss": 0.0, "lossHistory": []}


def no_lora() -> Dict[str, Any]:
    return {"total_submissions": 0, "rank_distribution": {}, "avg_effective_rank": 0, "last_update": None}


@dataclass(eq=False)
class RunStats:
    """One instance for the life of the server. Its dicts are replaced on reset, so read them from
    here each time."""
    totals: Dict[str, Any] = field(default_factory=no_totals)
    lora: Dict[str, Any] = field(default_factory=no_lora)
