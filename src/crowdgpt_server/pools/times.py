"""Where volunteer time goes, for /api/stats."""
import logging
import threading
import time
from typing import Dict, List, Optional

log = logging.getLogger(__name__)

HOURS = 24          # the summary covers this long
MAX_ROWS = 5000


class PoolTimes:
    """How long a client asks for work before it gets a task, how long each pool member takes from
    activation to its delta (download, training and upload), how far apart a pool's deltas land, how
    long completion takes, and how pools end. In memory only. A wait starts when /fl/task first hears
    from a client without a task, so "server aggregating" and "round closing" answers count too. It
    has its own stamp instead of server.py's _WAITERS: the member whose join activates a pool gets its
    task without passing _clear_waiting, so its _WAITERS entry stays."""

    def __init__(self, quiet_s: float):
        self.quiet_s = float(quiet_s)       # a client silent for longer has left
        self.rows: Dict[str, List[tuple]] = {"waits": [], "members": [], "pools": [], "missing": []}
        self.lock = threading.Lock()
        self.waiting: Dict[str, list] = {}  # client -> [first ask, last ask] while it has no task

    def append(self, kind: str, rec: tuple) -> None:
        with self.lock:
            rows = self.rows[kind]
            rows.append(rec)
            if len(rows) > MAX_ROWS:
                del rows[:len(rows) - MAX_ROWS]

    def asked(self, client_key: str, now: Optional[float] = None) -> None:
        """/fl/task heard from a client. Its wait starts at the first ask; one that went quiet for
        longer than quiet_s left, and starts a new wait when it comes back."""
        now = time.time() if now is None else float(now)
        quiet = self.quiet_s
        st = self.waiting.get(client_key)
        if st is None or now - st[1] > quiet:
            self.waiting[client_key] = [now, now]
        else:
            st[1] = now
        if len(self.waiting) > MAX_ROWS:
            for key, (_first, last) in list(self.waiting.items()):
                if now - last > quiet:
                    self.waiting.pop(key, None)

    def issued(self, client_key: str, pool: dict, now: Optional[float] = None) -> None:
        """A client is being handed its pool's task: record how long it asked for work first.
        Fetching the same task again (after a failed download) is not a new wait."""
        now = time.time() if now is None else float(now)
        st = self.waiting.pop(client_key, None)
        issued = pool.setdefault("issued_to", [])
        if client_key in issued:
            return
        issued.append(client_key)
        if st is not None:
            self.append("waits", (now, max(0.0, now - float(st[0]))))

    def ended(self, pool: dict, outcome: str, now: Optional[float] = None,
              missing: Optional[str] = None) -> None:
        """A pool is leaving the table. outcome: complete / partial / discarded / failed (after a
        completion), released (training timed out with no delta), dropped (round ended first),
        dissolved (a solo forming pool that never found a partner), abandoned (every member left
        before a delta came in).
        Each member handed the task that never delivered is counted once with why: silent (stopped
        polling) or released (gave the task back) when it left, else `missing` when given (round
        ended), else deadline (still a member when the pool closed)."""
        now = time.time() if now is None else float(now)
        try:
            act = pool.get("activated_at")
            submitted = pool.get("submitted_at") or {}
            left_why = pool.get("left_why") or {}
            for c in pool.get("issued_to") or ():
                if c not in submitted:
                    self.append("missing", (now, left_why.get(c) or missing or "deadline"))
            subs = sorted(float(t) for t in submitted.values())
            if act is not None:
                for t in subs:
                    self.append("members", (now, max(0.0, t - float(act))))
            spread = subs[-1] - subs[0] if len(subs) > 1 else None
            comp = pool.get("completing_at")
            self.append("pools", (now, outcome, spread, max(0.0, now - float(comp)) if comp is not None else None))
        except Exception as e:
            log.warning(f"⚠️ pool times not recorded for {pool.get('pool_id')}: {e}")

    def summary(self, now: Optional[float] = None) -> dict:
        now = time.time() if now is None else float(now)
        cut = now - HOURS * 3600
        with self.lock:
            waits = [sec for t, sec in self.rows["waits"] if t >= cut]
            members = [sec for t, sec in self.rows["members"] if t >= cut]
            recs = [r for r in self.rows["pools"] if r[0] >= cut]
            missing = [why for t, why in self.rows["missing"] if t >= cut]

        def minutes(vals):
            vals = sorted(v / 60.0 for v in vals if v is not None)
            if not vals:
                return None
            def q(f): return round(vals[min(len(vals) - 1, int(f * len(vals)))], 1)
            return {"p50": q(0.5), "p90": q(0.9), "max": round(vals[-1], 1)}

        outcomes, missed = {}, {}
        for r in recs:
            outcomes[r[1]] = outcomes.get(r[1], 0) + 1
        for why in missing:
            missed[why] = missed.get(why, 0) + 1
        tw, tm = sum(waits), sum(members)
        return {"hours": HOURS, "tasks": len(waits), "deltas": len(members), "pools": len(recs),
                "waitForTaskMinutes": minutes(waits), "activationToDeltaMinutes": minutes(members),
                "deltaSpreadMinutes": minutes([r[2] for r in recs]),
                "completionMinutes": minutes([r[3] for r in recs]), "outcomes": outcomes,
                "missingDeltas": missed,
                # share of member time spent asking for work rather than holding a task
                "waitShare": round(tw / (tw + tm), 3) if tw + tm > 0 else None}
