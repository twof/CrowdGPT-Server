"""Who an upload belongs to: the account that started it, or the client key without an account."""
from typing import Optional

from fastapi import HTTPException, Request

from crowdgpt_server.auth.dependencies import get_client_key, get_current_user
from crowdgpt_server.auth.store import UserStore


def upload_owner(up: Optional[dict]):
    """(user_uuid, client_key) recorded for an upload row — the ownership finalizing enforces."""
    if not up: return None, None
    return up.get("user_uuid"), up.get("client_key")


def caller_owns(request: Request, users: UserStore, owner_uuid: Optional[str], owner_key: Optional[str]) -> bool:
    """Same precedence as assert_owner: user_uuid wins over client_key; no owner recorded -> open."""
    if owner_uuid is not None:
        cu = get_current_user(request, users)
        return bool(cu) and cu.get("uuid") == owner_uuid
    if owner_key:
        return get_client_key(request) == owner_key
    return True


def assert_owner(up: dict, request: Request, users: UserStore) -> None:
    if up.get("user_uuid") is not None:
        cur_user = get_current_user(request, users)
        if not cur_user or cur_user["uuid"] != up["user_uuid"]: raise HTTPException(403, "Owner mismatch")
    elif up.get("client_key") and get_client_key(request) != up["client_key"]:
        raise HTTPException(403, "Owner mismatch")
