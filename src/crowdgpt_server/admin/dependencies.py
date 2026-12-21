"""The admin guard. An admin route declares it in its decorator:

    @router.post("/api/admin/...", dependencies=[Depends(require_admin)])
"""
import secrets

from fastapi import HTTPException, Request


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
