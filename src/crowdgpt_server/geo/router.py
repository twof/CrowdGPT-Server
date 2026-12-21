"""/api/geo: how many clients there are per country, for the public map."""
import time
from datetime import datetime, timezone
from typing import Dict

from fastapi import APIRouter

from crowdgpt_server.geo.dependencies import Countries, Live
from crowdgpt_server.geo.lookup import alpha2_to_numeric

router = APIRouter()


@router.get("/api/geo")
def api_geo(countries: Countries, live: Live, mode: str = "active"):
    """
    mode=active      → clients seen within IP_TIMEOUT_S  (live)
    mode=round       → clients participating in current round
    mode=registered  → all client_hardware entries with a country (in-memory)
    mode=all_time    → every client ever seen, dedup'd per user (persisted)
    """
    if mode not in ("active", "round", "registered", "all_time"):
        mode = "active"
    now = time.time()
    alpha_counts: Dict[str, int] = {}

    if mode == "all_time":
        with countries.lock:
            for entry in countries.entries.values():
                cc = entry.get("country")
                if cc:
                    alpha_counts[cc] = alpha_counts.get(cc, 0) + 1
    else:
        if mode == "active":
            keys = [ck for ck, ts in list(live.active.items())
                    if now - ts <= live.config["IP_TIMEOUT_S"]]
        elif mode == "round":
            keys = list(live.round_state.get("participating_clients", {}).keys())
        else:  # registered
            keys = list(live.hardware.keys())
        for ck in keys:
            cc = (live.hardware.get(ck) or {}).get("country")
            if cc:
                alpha_counts[cc] = alpha_counts.get(cc, 0) + 1

    numeric_counts: Dict[str, int] = {}
    for cc, n in alpha_counts.items():
        num = alpha2_to_numeric(cc)
        if num:
            numeric_counts[num] = numeric_counts.get(num, 0) + n

    return {
        "mode": mode,
        "window_s": live.config["IP_TIMEOUT_S"] if mode == "active" else None,
        "total": sum(alpha_counts.values()),
        "by_alpha2":  dict(sorted(alpha_counts.items(),  key=lambda kv: (-kv[1], kv[0]))),
        "by_numeric": dict(sorted(numeric_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "generatedAt": datetime.now(timezone.utc).isoformat(),
    }
