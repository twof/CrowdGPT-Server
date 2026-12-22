"""How much work the current round has done, and how much the next one is expected to do."""
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Tuple

log = logging.getLogger(__name__)


class RoundBudget:
    def __init__(self, path: Path, *, target: int, limit: float = 1.0):
        self.path = path
        self.target = target                # tokens a round is expected to bring until one has been measured
        self.limit = limit                  # pool weight one round may apply, in "rounds of work"
        # Tokens per 1.0 of pool weight. It started memory-only, so a restart reset it to the 200 M
        # default. That divided every pool weight by ~26: a restart silently multiplied the learning
        # rate by 1/26. It is now on disk.
        self.estimate = float(target)
        self.seen = 0                       # tokens aggregated this round
        self.spent = 0.0                    # pool weight applied this round

    def load(self) -> None:
        try:
            with open(self.path, encoding="utf-8") as fh:
                est = float(json.load(fh).get("est") or 0.0)
            if est > 0:
                self.estimate = est
                log.info(f"🔢 Round token budget restored: est={est:,.0f} tokens per 1.0 pool weight")
        except FileNotFoundError:
            log.info(f"🔢 No {self.path}; est starts at {self.target:,.0f}")
        except Exception as e:
            log.warning(f"round_tokens: not restored ({e})")

    def close_round(self) -> Tuple[float, int]:
        """Start counting the next round. Returns the weight and the tokens of the one that ended.

        The estimate becomes a 50/50 average of itself and this round, floored at 10% of the target
        so one quiet round cannot collapse it and zero out most of the next round's pools.
        """
        spent, seen = self.spent, self.seen
        if seen > 0:
            floor = max(1.0, 0.1 * float(self.target))
            self.estimate = max(floor, 0.5 * float(self.estimate) + 0.5 * float(seen))
            self._save()
        self.seen, self.spent = 0, 0.0
        return spent, seen

    def reset(self) -> None:
        self.estimate, self.seen, self.spent = float(self.target), 0, 0.0
        try:
            if self.path.exists(): self.path.unlink()
        except OSError: pass

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(self.path.name + ".tmp")
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump({"est": float(self.estimate),
                           "savedAt": datetime.now(timezone.utc).isoformat()}, fh)
            os.replace(tmp, self.path)
        except Exception as e:
            log.warning(f"round_tokens: not persisted ({e})")
