"""What the auth routes, and any other route, can ask FastAPI for.

The app owns its services: it puts them on ``app.state`` at startup (see server.py), and handlers
reach them with ``Depends``. A test builds its own app with its own services, or swaps one with
``app.dependency_overrides``.
"""
import re
from typing import Annotated, Optional

from fastapi import Depends, Request

from crowdgpt_server.bans import is_user_banned
from crowdgpt_server.client_ip import get_client_ip
from crowdgpt_server.auth.service import AuthLimits, ResetMail
from crowdgpt_server.auth.store import UserStore


async def get_users(request: Request) -> UserStore:
    return request.app.state.users


# ---- Multi-device client keys ----
# A single account can run training on multiple devices. Each device sends a
# stable X-Client-Device header (persisted client-side as device_id.json). The
# server keys every per-client dict on "user:<uuid>:dev:<device>" so two
# devices are treated as distinct training clients (separate pools, separate
# delta slots, separate quotas, separate hardware sigs). User-level operations
# (bans, flags, trust credit, token accounting) still key on the bare UUID.
_DEVICE_ID_RE = re.compile(r'[^A-Za-z0-9_-]')

def sanitize_device_id(raw: Optional[str]) -> Optional[str]:
    if not raw: return None
    s = _DEVICE_ID_RE.sub('', str(raw))[:32]
    return s or None

def user_id_from_key(client_key: str) -> Optional[str]:
    """Extract user UUID from 'user:<uuid>' or 'user:<uuid>:dev:<device>'.
    Returns None for 'ip:<ip>' or anything else."""
    if not client_key or not client_key.startswith("user:"):
        return None
    rest = client_key[5:]
    if ":dev:" in rest:
        return rest.split(":dev:", 1)[0] or None
    return rest or None

def get_client_key(request: Request) -> str:
    users = request.app.state.users
    auth_header = request.headers.get("authorization")
    if auth_header and auth_header.startswith("Bearer "):
        token = auth_header[7:].strip()
        # Runs on the event loop (country middleware); one dict read is atomic, and taking users.lock
        # here would stall every request behind a users.json rewrite.
        user_uuid = users.session_owner(token)
        if user_uuid:
            dev = sanitize_device_id(request.headers.get("X-Client-Device"))
            return f"user:{user_uuid}:dev:{dev}" if dev else f"user:{user_uuid}"
    # Anonymous clients stay ip-keyed — no device suffix, keeps NAT ambiguity intact
    return f"ip:{get_client_ip(request)}"


ClientKey = Annotated[str, Depends(get_client_key)]


async def get_reset_mail(request: Request) -> Optional[ResetMail]:
    """None when password recovery is not configured."""
    return request.app.state.reset_mail


async def get_auth_limits(request: Request) -> AuthLimits:
    return request.app.state.auth_limits


Users = Annotated[UserStore, Depends(get_users)]
ClientIP = Annotated[str, Depends(get_client_ip)]


def session_token(request: Request) -> str:
    auth_header = request.headers.get("authorization") or ""
    return auth_header[7:].strip() if auth_header.startswith("Bearer ") else ""


def get_current_user(request: Request, users: Users) -> Optional[dict]:
    """The signed-in account, or None (no token, unknown token, or a banned account)."""
    token = session_token(request)
    if not token: return None
    with users.lock:
        user_uuid = users.session_owner(token)
        if not user_uuid: return None
        if is_user_banned(user_uuid): return None
        return users.db["users"].get(user_uuid)


CurrentUser = Annotated[Optional[dict], Depends(get_current_user)]
