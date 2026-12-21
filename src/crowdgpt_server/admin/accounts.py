"""Admin work on accounts: stats, byzantine flags, power users and password-reset links.
Every route here needs the admin secret."""
import hashlib
import logging
import time
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse

from crowdgpt_server.admin.dependencies import Coord, PublicUrl, require_admin
from crowdgpt_server.auth.dependencies import Users, user_id_from_key
from crowdgpt_server.auth.store import UserStore, generate_token, trust_score
from crowdgpt_server.bans import byzantine_flag_counts, is_user_banned
from crowdgpt_server.password_recovery import RESET_PATH, RESET_SECONDS

log = logging.getLogger(__name__)

router = APIRouter(dependencies=[Depends(require_admin)])


@router.post("/api/admin/clear_byzantine_flags")
def admin_clear_byzantine(users: Users, coordinator: Coord, client_key: str = ""):
    if client_key:
        uid = user_id_from_key(client_key)
        if uid:
            with users.lock:
                if uid in users.db["users"]:
                    users.db["users"][uid]["stats"]["byzantine_flags"] = 0
                    users.save()
            try: coordinator.refresh_status()
            except Exception as e: log.error(f"status refresh after clear: {e}")
            return {"status": "cleared", "client": client_key}
    else:
        with users.lock:
            for u in users.db["users"].values(): u["stats"]["byzantine_flags"] = 0
            users.save()
        byzantine_flag_counts.clear()
        try: coordinator.refresh_status()
        except Exception as e: log.error(f"status refresh after clear: {e}")
        return {"status": "all_cleared"}
    raise HTTPException(404, "Not found")

@router.post("/api/admin/set_user_stats")
def admin_set_user_stats(users: Users, coordinator: Coord, user_id: str = "",
    contributions: Optional[int] = None, byzantine_flags: Optional[int] = None,
    total_tokens: Optional[int] = None, total_steps: Optional[int] = None):
    if not user_id: raise HTTPException(400, "user_id required")
    with users.lock:
        u = users.db["users"].get(user_id)
        if not u: raise HTTPException(404, "User not found")
        s = u.setdefault("stats", {})
        if contributions is not None: s["contributions"] = max(0, int(contributions))
        if byzantine_flags is not None: s["byzantine_flags"] = max(0, int(byzantine_flags))
        if total_tokens is not None: s["totalTokens"] = max(0, int(total_tokens))
        if total_steps is not None: s["totalSteps"] = max(0, int(total_steps))
        users.save()
    try: coordinator.refresh_status()
    except Exception as e: log.error(f"status refresh after set_user_stats: {e}")
    return {"user_id": user_id, "username": u["username"],
        "stats": {k: s.get(k, 0) for k in ("contributions","byzantine_flags","totalTokens","totalSteps")},
        "trustScore": trust_score(s)}

@router.api_route("/api/admin/password_reset", methods=["GET", "POST"])
def admin_password_reset(users: Users, public_url: PublicUrl, email: str = "", username: str = ""):
    """Issue a password-reset link for manual delivery, without needing SMTP. Requires the admin
    secret and a username or email. Replaces any previous reset link on the account."""
    want_user = username.strip().lower()
    want_email = email.strip().lower()
    if not want_user and not want_email:
        raise HTTPException(400, "username or email required")
    with users.lock:
        matches = [(uid, user) for uid, user in users.db["users"].items()
                   if (want_user and str(user.get("username", "")).lower() == want_user)
                   or (want_email and str(user.get("email", "")).lower() == want_email)]
        if not matches: raise HTTPException(404, "Account not found")
        if len(matches) > 1: raise HTTPException(409, "More than one account matches")
        uid, user = matches[0]
        if is_user_banned(uid): raise HTTPException(403, "Account suspended")
        token = generate_token()
        reset = {"digest": hashlib.sha256(token.encode("ascii")).hexdigest(),
                 "expires_at": time.time() + RESET_SECONDS}
        try:
            users.replace_user(uid, {**user, "password_reset": reset})
        except OSError:
            log.error("Could not save admin password reset link")
            raise HTTPException(503, "Could not save the reset link; try again") from None
    link = f"{public_url}{RESET_PATH}#token={token}"
    log.info(f"🔑 Admin issued a password reset link for {user['username']}")
    return JSONResponse({
        "status": "ok",
        "username": user["username"],
        "email": user.get("email"),
        "reset_url": link,
        "expires_in_seconds": RESET_SECONDS,
    }, headers={"Cache-Control": "no-store"})

def _find_user_uuid(users: UserStore, user_id: str = "", username: str = "") -> Optional[str]:
    if user_id and user_id in users.db["users"]: return user_id
    if username:
        for u in users.db["users"].values():
            if u.get("username_lower") == username.lower(): return u["uuid"]
    return None

@router.post("/api/admin/power_user")
def admin_power_user(users: Users, coordinator: Coord, user_id: str = "", username: str = "",
                     enabled: bool = True, note: str = ""):
    """Make an account a power user (enabled=true, default) or remove it (enabled=false).
    Identify the account by user_id (uuid) or username."""
    if not user_id and not username: raise HTTPException(400, "user_id or username required")
    with users.lock:
        uid = _find_user_uuid(users, user_id, username)
        if not uid: raise HTTPException(404, "User not found")
        u = users.db["users"][uid]
        if enabled:
            u["power"] = True; u["power_since"] = datetime.now(timezone.utc).isoformat()
            if note: u["power_note"] = note[:200]
        else:
            u.pop("power", None); u.pop("power_since", None); u.pop("power_note", None)
        users.save()
        name = u["username"]
    log.warning(f"⚡ Admin {'granted' if enabled else 'removed'} power user: {name} ({uid})")
    try: coordinator.refresh_status()       # refresh leaderboard.json so the shield shows up
    except Exception as e: log.error(f"status refresh after power_user: {e}")
    return {"status": "power_enabled" if enabled else "power_removed", "user_id": uid, "username": name}

@router.get("/api/admin/power_users")
def admin_list_power_users(users: Users, coordinator: Coord):
    power = coordinator.power_config
    with users.lock:
        out = [{"user_id": u["uuid"], "username": u["username"], "since": u.get("power_since"),
                "note": u.get("power_note", "")} for u in users.db["users"].values() if u.get("power")]
    return {"count": len(out), "soloWeight": power["SOLO_WEIGHT"], "soloEnabled": power["SOLO_ENABLED"], "joinAnyPool": power["JOIN_ANY_POOL"], "powerUsers": out}
