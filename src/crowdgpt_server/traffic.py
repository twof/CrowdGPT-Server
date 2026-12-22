"""Counters kept by middleware: requests under /fl/ that were refused, and the bytes of the control routes."""
import json
import re
import threading
from typing import Any, Dict

from fastapi import Request

from crowdgpt_server.auth.dependencies import get_client_key
from crowdgpt_server.public_log import PublicLog

_PEER_KEY_IN_TEXT = re.compile(r"\b(ip|user):[^\s)]+")
_UUID_IN_TEXT = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)


def _detail(response) -> str:
    """The machine-readable reason out of an error response body, if there is one."""
    try:
        body = getattr(response, "body", b"") or b""
        if body[:1] != b"{": return ""
        detail = json.loads(body).get("detail")
        if isinstance(detail, dict):
            detail = detail.get("reason") or detail.get("detail") or detail
        return str(detail)[:90]
    except Exception:
        return ""


def _public(detail: str) -> str:
    """A refusal reason as /fl/round_status may show it. That route answers anyone, and a ban
    reason names the peer: `client banned (ip:<address>)`, `account suspended (<uuid>)`."""
    return _UUID_IN_TEXT.sub("<id>", _PEER_KEY_IN_TEXT.sub(r"\1:<hidden>", detail))


class Refusals:
    """A refused submission is the most expensive failure this system has: the peer has already
    spent its local steps and its upload, and the pool it belonged to loses a member.  Until
    now the only trace was a log.warning inside a file dominated by per-poll chatter, so a peer
    that uploaded dense deltas for twelve hours looked exactly like a peer that never tried —
    176 lost training cycles with nothing in /api/public_log or /fl/round_status to show it.
    Everything answering >= 400 under /fl/ is now counted and published, so one GET on
    /fl/round_status is enough to diagnose the fleet.
    """

    def __init__(self, publog: PublicLog):
        self.publog = publog
        self.counts: Dict[str, int] = {}    # "path|status|reason" -> how often, since the start
        self.lock = threading.Lock()

    async def middleware(self, request: Request, call_next):
        response = await call_next(request)
        path = request.url.path
        if response.status_code < 400 or not path.startswith("/fl/"):
            return response
        try:
            detail = _public(_detail(response))
            with self.lock:
                n = self._count(f"{path}|{response.status_code}|{detail}")
                if len(self.counts) > 256:
                    # `detail` can carry client-controlled text (e.g. "Unsupported delta codec: X/Y"),
                    # so the key space is not bounded by us: prune the tail rather than grow forever.
                    for k in sorted(self.counts, key=self.counts.get)[:64]:
                        self.counts.pop(k, None)
            if n == 1 or n % 25 == 0:
                self.publog.event("refused", path=path, status=response.status_code,
                                  detail=detail or "?", n=n, client=self.publog.who(get_client_key(request)),
                                  version=request.headers.get("X-Client-Version"),
                                  codec=request.headers.get("X-Client-Delta-Codec"))
        except Exception:
            pass
        return response

    def duplicate(self, reason: str, client_key: str) -> None:
        """A delta that was dropped although the client was answered 200."""
        try:
            with self.lock:
                n = self._count(f"duplicate|{reason}")
            if n == 1 or n % 25 == 0:
                self.publog.event("duplicate", reason=reason, n=n, user=self.publog.who(client_key))
        except Exception:
            pass

    def _count(self, key: str) -> int:
        self.counts[key] = n = self.counts.get(key, 0) + 1
        return n

    def top(self, limit: int = 20) -> Dict[str, int]:
        with self.lock:
            return dict(sorted(self.counts.items(), key=lambda kv: -kv[1])[:limit])


class ControlPlaneTraffic:
    def __init__(self, round_state: Dict[str, Any]):
        self.round_state = round_state
        self.counts = {"requests": 0, "bytesIn": 0, "bytesOut": 0, "round": 1}

    async def middleware(self, request: Request, call_next):
        """Count control-plane bytes; bulk object PUTs are deliberately excluded."""
        path = request.url.path
        if not path.startswith("/fl/") or path.startswith("/fl/object"): return await call_next(request)
        self._add("bytesIn", request)
        response = await call_next(request)
        self.counts["requests"] += 1
        self._add("bytesOut", response)
        self.counts["round"] = self.round_state["current_round"]
        return response

    def _add(self, name: str, message) -> None:
        try: self.counts[name] += int(message.headers.get("content-length") or 0)
        except ValueError: pass
