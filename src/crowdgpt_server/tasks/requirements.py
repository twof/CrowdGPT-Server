"""What a client must support to get a task: the delta codecs and the model version this deployment asks for."""
import json
import logging
import threading
import time
from dataclasses import dataclass
from typing import Dict, Optional

from fastapi import Request, Response

from crowdgpt_server.auth.dependencies import get_client_key

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class DeltaCodecs:
    base: str                   # "sparse" or "off"
    sparse_frac: float
    dense_policy: str           # "reject", or "deprecated": a dense delta is still accepted
    engram: str                 # "q4" or "bf16"
    engram_policy: str          # "reject", or "prefer": bf16 is still accepted


class WrongCodecPeers:
    """Peers that announced a codec in their headers and then uploaded another one.

    For the base delta, the header is a build-time capability (`CODEC_CAPABILITY`), not the codec the
    client actually used: when `crowd_sparse` is missing or too old next to client.py, `_effective_codec()`
    falls back to dense while the header keeps claiming sparse.  Such a peer passes the gate, trains
    for twenty minutes, uploads 1.26 GB and is refused — measured on the 2026-12-01/02 log as 176
    refusals across 8 peers, one of them retrying for twelve hours straight, and none of it visible
    outside a log.warning in a 117k-line file.  Remembering the peer turns that into a two-second
    refusal and, more importantly, keeps it out of a pool where it holds a seat it cannot fill
    (that is what left pools sitting at 1/2 and 1/3 until the round watchdog discarded them).
    """

    def __init__(self, ttl_s: float = 6 * 3600):
        self.ttl_s = ttl_s                  # one retry window per peer, so a fixed client recovers by itself
        self.seen: Dict[str, float] = {}    # client key -> time of the last such upload
        # The writers run on the event loop (routes) while /fl/round_status reads from the threadpool,
        # and iterating a dict another thread is resizing raises RuntimeError — which would turn the
        # endpoint every client polls into a 500.
        self.lock = threading.Lock()

    def mark(self, client_key: str) -> bool:
        """Record a peer. True if it is newly recorded."""
        now = time.time()
        with self.lock:
            if len(self.seen) > 512:      # expired entries are read-filtered, so drop them here
                for k in [k for k, t in self.seen.items() if now - t >= self.ttl_s]:
                    self.seen.pop(k, None)
            new = client_key not in self.seen
            self.seen[client_key] = now
        return new

    def age(self, client_key: str) -> Optional[float]:
        with self.lock:
            t = self.seen.get(client_key)
        return None if t is None else time.time() - t

    def recent(self) -> Dict[str, float]:
        now = time.time()
        with self.lock:
            return {k: now - t for k, t in self.seen.items() if now - t < self.ttl_s}


def _key(request: Request) -> str:
    try: return get_client_key(request)
    except Exception: return ""


def _update_required(reason: str, detail: str, requires: dict, header: str, value: str) -> Response:
    return Response(content=json.dumps({"status": "update_required", "reason": reason, "detail": detail,
                                        "requires": requires}).encode(),
                    status_code=426, media_type="application/json",
                    headers={"X-Status": "update", header: value})


class CodecGate:
    def __init__(self, codecs: DeltaCodecs):
        self.codecs = codecs
        self.dense = WrongCodecPeers()      # announced sparse, sent dense
        self.engram = WrongCodecPeers()     # announced q4, sent bf16

    def check(self, request: Request) -> Optional[Response]:
        """The 426 to answer a client that cannot ship what this deployment requires, or None if it may go on."""
        return self._check_base(request) or self._check_engram(request)

    def _check_base(self, request: Request) -> Optional[Response]:
        """Refuse a client that cannot ship the codec this deployment *requires*.

        Only active under the "reject" policy.  With "deprecated" nothing is refused
        here: a peer that falls back to dense is allowed to train, and its delta is accepted and
        marked deprecated at submit time.  Refusing at task time was the cheaper half of the
        strict mode (it spent no GPU), but it still turned an upgrade into a lockout — and a
        locked-out peer is indistinguishable from a dead one in every other number this server
        reports.
        """
        if self.codecs.base != "sparse" or self.codecs.dense_policy != "reject": return None
        requires = {"deltaCodec": "sparse", "sparseFrac": self.codecs.sparse_frac}
        client_key = _key(request)
        lied_at = self.dense.age(client_key) if client_key else None
        if lied_at is not None and lied_at < self.dense.ttl_s:
            log.info(f"🚫 refusing {client_key}: advertises sparse but uploaded a dense delta "
                     f"{int(lied_at / 60)} min ago")
            return _update_required(
                "codec_header_lies",
                "Your client sends X-Client-Delta-Codec: sparse but uploads a DENSE delta, "
                "which means crowd_sparse.py next to client.py is missing or from an older "
                "release. Reinstall both files from the same release.",
                requires, "X-Required-Codec", "sparse")
        got = str(request.headers.get("X-Client-Delta-Codec") or "").strip().lower()
        if got == "sparse": return None
        log.info(f"🚫 refusing {client_key or 'a client'} without sparse support "
                 f"(X-Client-Delta-Codec={got or 'absent'})")
        return _update_required(
            "sparse_delta_required",
            "This deployment only accepts sparse (SPK1) deltas: update client.py, "
            "which then sends X-Client-Delta-Codec: sparse.",
            requires, "X-Required-Codec", "sparse")

    def _check_engram(self, request: Request) -> Optional[Response]:
        """Refuse engram-active clients that cannot ship q4 under the 'reject' policy.

        Under the default 'prefer' policy nothing is refused here so rolling upgrades stay seamless:
        updated clients (4.24+) see targetEngramCodec='q4' and ship q4, while older clients keep
        shipping bf16 until the operator flips CROWDGPT_ENGRAM_CODEC_POLICY=reject (or bumps
        min_client_version).
        """
        if self.codecs.engram != "q4" or self.codecs.engram_policy != "reject": return None
        if str(request.headers.get("X-Client-Engram", "1")).strip() == "0": return None
        client_key = _key(request)
        lied_at = self.engram.age(client_key) if client_key else None
        if lied_at is not None and lied_at < self.engram.ttl_s:
            log.info(f"🚫 refusing {client_key}: advertises q4 engram codec but uploaded bf16 "
                     f"{int(lied_at / 60)} min ago")
            return _update_required(
                "engram_codec_header_lies",
                "Your client advertises X-Client-Engram-Codec: q4 but uploaded a bf16 "
                "engram delta. Reinstall client.py from the latest release.",
                {"engramCodec": "q4"}, "X-Required-Engram-Codec", "q4")
        got = str(request.headers.get("X-Client-Engram-Codec") or "").strip().lower()
        if got == "q4": return None
        log.info(f"🚫 refusing {client_key or 'a client'} without q4 engram support "
                 f"(X-Client-Engram-Codec={got or 'absent'})")
        return _update_required(
            "engram_q4_required",
            "This deployment requires 4-bit quantized engram deltas (q4): update client.py, "
            "which then sends X-Client-Engram-Codec: q4.",
            {"engramCodec": "q4"}, "X-Required-Engram-Codec", "q4")


def parse_model_versions(raw: Optional[str]) -> set:
    """`X-Client-Model-Versions`, with 1.6 and 1.7 written as v1.6 and v1.7."""
    parts = {part.strip().lower() for part in str(raw or "").split(",")} - {""}
    return {f"v{p}" if p in ("1.6", "1.7") else p for p in parts}


def check_model_version(request: Request, active: str) -> Optional[Response]:
    """Refuse clients that do not advertise support for the active model architecture.

    Completely dormant on v1.6 (returns None immediately). When CROWDGPT_MODEL_VERSION=v1.7
    is enabled, requires ``v1.7`` in ``X-Client-Model-Versions`` so pre-4.36 v1.6-only clients
    receive HTTP 426 and auto-update cleanly instead of crashing on a CrowdV17 checkpoint.
    """
    if active == "v1.6": return None
    raw = request.headers.get("X-Client-Model-Versions")
    if active in parse_model_versions(raw): return None
    log.info(f"🚫 refusing {_key(request) or 'a client'} without {active} model support "
             f"(X-Client-Model-Versions={raw or 'absent'})")
    return _update_required(
        "model_version_required",
        f"This deployment is training Crowd-{active}: update client.py to 4.36+, "
        f"which advertises {active} in X-Client-Model-Versions.",
        {"modelVersion": active}, "X-Required-Model-Version", active)
