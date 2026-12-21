"""Admin moderation: ban and unban accounts and subnets. Every route here needs the admin secret."""
import logging
import time
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException

from crowdgpt_server.admin.dependencies import Coord, require_admin
from crowdgpt_server.auth.dependencies import Users
from crowdgpt_server.bans import ban_subnet, banned_client_keys, banned_users, blacklisted_subnets, byzantine_flag_counts
from crowdgpt_server.client_ip import get_subnet
from crowdgpt_server.dependencies import Pub
from crowdgpt_server.geo.dependencies import Countries
from crowdgpt_server.pools.dependencies import Pools

log = logging.getLogger(__name__)

router = APIRouter(dependencies=[Depends(require_admin)])


@router.post("/api/admin/ban_user")
def admin_ban_user(users: Users, countries: Countries, coordinator: Coord, pub: Pub, user_id: str = "", reason: str = "",
    hours: int = 0, ban_ip: bool = False, purge_pending: bool = True):
    if not user_id: raise HTTPException(400, "user_id required")
    until = time.time() + hours * 3600 if hours > 0 else 0.0
    purged = 0
    with users.lock:
        user = users.db["users"].get(user_id)
        if not user: raise HTTPException(404, "User not found")
        # Tasks never record the requester's IP; the country tracker keeps the last one seen.
        with countries.lock:
            last_ip = (countries.entries.get(f"user:{user_id}") or {}).get("last_ip")
        ips = {last_ip} if last_ip else set()
        banned_users[user_id] = {"username": user["username"], "reason": reason,
            "bannedAt": time.time(), "until": until, "ips": list(ips)}
        banned_client_keys[f"user:{user_id}"] = until
        for token, owner in list(users.db["tokens"].items()):
            if owner == user_id:
                del users.db["tokens"][token]
        if ban_ip:
            for ip in ips: ban_subnet(pub, ip, f"user {user['username']} banned", hours or 24)
        users.save()
    if purge_pending:
        purged = coordinator.purge_user_work(user_id)
    pub.event("admin_ban", user=pub.who(user_id), hours=hours, reason=reason)
    log.warning(f"🔨 Admin banned {user['username']} ({user_id}) for {hours or 'permanent'}h — {reason} (ips={list(ips)}, purged={purged})")
    return {"status": "banned", "user_id": user_id, "username": user["username"],
        "until": datetime.fromtimestamp(until, tz=timezone.utc).isoformat() if until else "permanent",
        "ips_banned": list(ips) if ban_ip else [], "pending_deltas_purged": purged}

@router.post("/api/admin/unban_user")
def admin_unban_user(users: Users, pub: Pub, user_id: str = ""):
    if not user_id: raise HTTPException(400, "user_id required")
    with users.lock:
        had = banned_users.pop(user_id, None)
        banned_client_keys.pop(f"user:{user_id}", None)
    if had: pub.event("admin_unban", user=pub.who(user_id))
    return {"status": "unbanned" if had else "not_banned", "user_id": user_id}

@router.post("/api/admin/ban_ip")
def admin_ban_ip(pub: Pub, ip: str = "", reason: str = "", hours: int = 24):
    if not ip: raise HTTPException(400, "ip required")
    ban_subnet(pub, ip, reason or "admin", hours)
    return {"status": "banned", "ip": ip, "subnet": get_subnet(ip), "hours": hours}

@router.post("/api/admin/clear_subnet_bans")
def admin_clear_subnet_bans(coordinator: Coord, pools: Pools, subnet: str = ""):
    with pools.lock:
        if subnet:
            n = 1 if blacklisted_subnets.pop(subnet, None) else 0
            byzantine_flag_counts.pop(subnet, None)
            return {"status": "cleared_one" if n else "not_found", "subnet": subnet}
        count = len(blacklisted_subnets)
        blacklisted_subnets.clear()
        byzantine_flag_counts.clear()
    log.warning(f"🔧 Admin cleared {count} subnet ban(s) + all flag counters")
    try: coordinator.refresh_status()
    except Exception: pass
    return {"status": "cleared", "subnets_cleared": count}

@router.get("/api/admin/bans")
def admin_list_bans(coordinator: Coord):
    now = time.time()
    return {"users": [{"user_id": uid, **b} for uid, b in banned_users.items() if not b.get("until") or b["until"] > now],
        "client_keys": [{"client_key": k, "expires_in_s": int(v - now) if v else None}
                        for k, v in banned_client_keys.items() if not v or v > now],
        "subnets": [{"subnet": k, "expires_in_s": int(v - now)} for k, v in blacklisted_subnets.items() if v > now],
        "force_end_at": coordinator.round_state.get("force_end_at"), "current_round": coordinator.round_state["current_round"],
        "is_aggregating": coordinator.round_state.get("is_aggregating", False)}
