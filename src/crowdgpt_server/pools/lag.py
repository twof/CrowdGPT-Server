"""How stale a pool's delta is when it is applied."""
import time
from typing import Any, Dict, List

WINDOW = 200    # pools summarized


class PoolLag:
    """Pool lag: how many updates the model has taken since a pool's members downloaded their base
    weights, counted when that pool's delta is applied.  It is the number _stale_pool_scale damps
    by, and asynchronous Local-SGD is sensitive to it (arXiv:2401.09135;
    research/V2_STALENESS_CORRECTIONS.md in the client repo), so this measures it.  "outer" is the
    same lag in DiLoCo outer steps: the sum of the dt of the updates in between.  Memory only, so
    a restart starts the window over."""

    def __init__(self, max_stale_steps: int):
        self.max_stale_steps = max_stale_steps
        self.recent: List[Dict[str, Any]] = []
        self.dt: Dict[int, float] = {}      # step an update started at -> outer-step fraction it applied

    def record_dt(self, step, dt):
        """Remember the outer-step fraction applied by the update that started at `step`."""
        hist = self.dt
        step = int(step)
        # >= step: a reverted update re-uses its step number.
        for s in [s for s in hist if s >= step or s < step - 4 * self.max_stale_steps]:
            del hist[s]
        hist[step] = float(dt)

    def lag(self, base_step, step_before):
        """(updates, outer steps) between a pool's base weights and the update that applies it.
        Outer steps is None when the dt history does not reach back to base_step (after a restart)."""
        try:
            base, now = int(base_step), int(step_before)
        except (TypeError, ValueError):
            return None, None
        if base > now:
            return None, None
        hist = self.dt
        steps = range(base, now)
        outer = sum(hist[s] for s in steps) if all(s in hist for s in steps) else None
        return now - base, outer

    def note(self, ready_pool_list, applied_ids, step_before, step_fraction, now=None):
        """Record the lag of each pool the update starting at `step_before` applied, then that
        update's dt.  Returns [(updates, outer), ...] for the log and the public event."""
        now = time.time() if now is None else now
        out = []
        for pr in ready_pool_list:
            if pr.get("pool_id") not in applied_ids: continue
            lag, outer = self.lag(pr.get("base_step"), step_before)
            if lag is None: continue
            act = pr.get("activated_at")
            self.recent.append({"updates": lag, "outer": outer,
                                "ageS": (now - float(act)) if act is not None else None})
            out.append((lag, outer))
        del self.recent[:-WINDOW]
        self.record_dt(step_before, step_fraction)
        return out

    def summary(self):
        """p50/p90/max of the last WINDOW pool lags, for /api/stats."""
        recent = list(self.recent)
        def dist(vals, nd):
            vals = sorted(v for v in vals if v is not None)
            if not vals: return None
            pick = lambda q: vals[min(len(vals) - 1, int(q * len(vals)))]
            return {"p50": round(pick(0.5), nd), "p90": round(pick(0.9), nd), "max": round(vals[-1], nd)}
        return {"pools": len(recent), "maxAllowed": self.max_stale_steps,
                "updates": dist([r["updates"] for r in recent], 0),
                "outerSteps": dist([r["outer"] for r in recent], 3),
                "ageMinutes": dist([r["ageS"] / 60.0 for r in recent if r["ageS"] is not None], 1)}
