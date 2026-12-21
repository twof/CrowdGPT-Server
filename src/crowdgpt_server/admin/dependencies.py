"""The admin guard, and what admin routes ask FastAPI for.

A router declares the guard once for all its routes:

    router = APIRouter(dependencies=[Depends(require_admin)])
"""
import secrets
from dataclasses import dataclass
from typing import Annotated, Any, Callable, Dict

from fastapi import Depends, HTTPException, Request


def admin_ok(secret: str, expected: str) -> bool:
    return bool(secret) and secrets.compare_digest(str(secret).encode(), str(expected).encode())


def admin_secret(request: Request, secret: str = "") -> str:
    """Admin secret from a header, falling back to the deprecated `?secret=` parameter.

    A secret in a query string is copied into every proxy access log, the admin's
    browser history and any `Referer` a page emits, and it survives in shell
    history. The header is the supported form:

        X-Admin-Secret: <secret>
        Authorization: Bearer <secret>

    The query parameter keeps working so existing scripts and bookmarks do not
    break. A header always wins when both are present.
    """
    value = (request.headers.get("x-admin-secret") or "").strip()
    if value: return value
    auth = (request.headers.get("authorization") or "").strip()
    if auth[:7].lower() == "bearer ":
        token = auth[7:].strip()
        if token: return token
    return secret


def require_admin(request: Request, secret: str = "") -> None:
    """403 unless the request carries the admin secret (`app.state.admin_secret`). Unset refuses everyone."""
    if not admin_ok(admin_secret(request, secret), request.app.state.admin_secret):
        raise HTTPException(403, "Invalid secret")


@dataclass(frozen=True)
class Coordinator:
    """The live training state admin routes act on. It still belongs to server.py, which passes it in."""
    round_state: Dict[str, Any]
    round_lock: Any                         # guards round_state (shard_lock in server.py)
    persist_round_state: Callable[[], Any]
    purge_user_work: Callable[[str], int]   # drops a user's deltas and pool seats, returns the delta count
    persist_pool_removed: Callable[[str], Any]   # tells the orchestrator a pool is gone
    refresh_status: Callable[[], Any]       # rewrites status.json and leaderboard.json, without a push
    power_config: Dict[str, Any]            # POWER: how power users are matched and weighted


async def get_coordinator(request: Request) -> Coordinator:
    return request.app.state.coordinator


Coord = Annotated[Coordinator, Depends(get_coordinator)]


async def get_public_url(request: Request) -> str:
    """The server's public address, without a trailing slash."""
    return request.app.state.public_url


PublicUrl = Annotated[str, Depends(get_public_url)]
