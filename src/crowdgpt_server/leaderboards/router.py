"""Leaderboards: verified (orchestrator ledger), reported (account stats), all-time and daily."""
import json
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, HTTPException

from crowdgpt_server.auth.dependencies import Users
from crowdgpt_server.auth.store import trust_score
from crowdgpt_server.dependencies import Orch
from crowdgpt_server.leaderboards.dependencies import LeaderboardFile

router = APIRouter()


@router.get("/api/leaderboard/verified")
def get_verified_leaderboard(orch: Orch, limit: int = 100):
    if orch is None:
        return {"source": "verified", "entries": [],
                "totals": {"actors": 0, "tokens": 0, "submissions": 0}}
    return orch.leaderboard.verified(limit)

@router.get("/api/leaderboard/reported")
def get_reported_leaderboard(users: Users, orch: Orch):
    with users.lock:
        entries = [{"uuid": u["uuid"], "username": u["username"],
                    "contributions": u["stats"].get("contributions", 0),
                    "totalTokens": u["stats"].get("totalTokens", 0),
                    "totalSteps": u["stats"].get("totalSteps", 0),
                    "trustScore": trust_score(u["stats"]),
                    "byzantineFlags": u["stats"].get("byzantine_flags", 0),
                    "power": bool(u.get("power", False))}
                   for u in users.db["users"].values()]
    entries.sort(key=lambda x: x["totalTokens"], reverse=True)
    if orch is None:
        return {"source": "reported", "entries": entries}
    return orch.leaderboard.legacy(entries)

@router.get("/api/leaderboard")
def get_leaderboard(users: Users, lb_file: LeaderboardFile):
    if lb_file.exists():
        try:
            with open(lb_file, 'r', encoding='utf-8') as f: return json.load(f)
        except Exception: pass
    with users.lock:
        users_list = [{"uuid": u["uuid"], "username": u["username"],
            "contributions": u["stats"].get("contributions", 0),
            "totalTokens": u["stats"].get("totalTokens", 0),
            "totalSteps": u["stats"].get("totalSteps", 0),
            "trustScore": trust_score(u["stats"]),
            "byzantineFlags": u["stats"].get("byzantine_flags", 0),
            "power": bool(u.get("power", False))} for u in users.db["users"].values()]
    return sorted(users_list, key=lambda x: x["totalTokens"], reverse=True)

@router.get("/api/leaderboard/daily")
def get_daily_leaderboard(users: Users, date: str = "", days: int = 1, limit: int = 100):
    """Tokens processed per user over UTC days. `date=YYYY-MM-DD` (default: today, UTC),
    `days=N` sums that day and the N-1 days before it (1..30), `limit` caps the rows (1..1000).
    Counts what each user's accepted submissions claimed, same basis as the all-time leaderboard.
    History starts when this endpoint was deployed."""
    try: end = datetime.strptime(date, "%Y-%m-%d").replace(tzinfo=timezone.utc) if date else datetime.now(timezone.utc)
    except ValueError: raise HTTPException(400, "date must be YYYY-MM-DD")
    days = max(1, min(int(days), 30)); limit = max(1, min(int(limit), 1000))
    keys = [(end - timedelta(days=i)).strftime("%Y-%m-%d") for i in range(days)]
    rows = []
    with users.lock:
        for u in users.db["users"].values():
            d = (u.get("stats") or {}).get("daily") or {}
            t = st = sub = 0
            for k in keys:
                r = d.get(k)
                if r: t += r.get("tokens", 0); st += r.get("steps", 0); sub += r.get("submissions", 0)
            if t > 0:
                rows.append({"uuid": u["uuid"], "username": u["username"], "tokens": t, "steps": st,
                             "submissions": sub, "trustScore": trust_score(u["stats"]),
                             "byzantineFlags": u["stats"].get("byzantine_flags", 0), "power": bool(u.get("power", False))})
    rows.sort(key=lambda r: r["tokens"], reverse=True)
    total = sum(r["tokens"] for r in rows)
    for i, r in enumerate(rows): r["rank"] = i + 1
    now = datetime.now(timezone.utc)
    nxt = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return {"from": keys[-1], "to": keys[0], "days": days, "timezone": "UTC",
            "totalTokens": total, "participants": len(rows), "resetsAt": nxt.isoformat(), "leaderboard": rows[:limit]}
