"""Running totals over the whole training run."""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Optional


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

    def add(self, *, tokens: int, steps: int, loss: Optional[float], rank: int) -> None:
        """Count one stored delta."""
        self.totals["totalTokens"] += tokens
        self.totals["totalSteps"] += steps
        if loss is not None and loss > 0:
            self.totals["lastLoss"] = loss
            self.totals["lossHistory"].append(loss)
            self.totals["lossHistory"] = self.totals["lossHistory"][-100:]
        self.lora["total_submissions"] += 1
        self.lora["rank_distribution"][str(rank)] = self.lora["rank_distribution"].get(str(rank), 0) + 1
        self.lora["last_update"] = datetime.now(timezone.utc).isoformat()
