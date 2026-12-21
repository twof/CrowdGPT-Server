"""Flags the account and subnet behind a delta that disagreed with the rest of its pool."""
import json
import logging
import struct
from datetime import datetime, timezone

from crowdgpt_server import bans
from crowdgpt_server.auth.dependencies import user_id_from_key
from crowdgpt_server.auth.store import UserStore
from crowdgpt_server.client_ip import get_subnet
from crowdgpt_server.public_log import PublicLog

log = logging.getLogger(__name__)


def describe_config(md: dict) -> str:
    """The configuration a peer declared when it submitted, on the flag line.

    A flag without the submitter's own numbers is unactionable. Both false-positive
    classes this project has hit looked like cheating from the reason alone: a small
    card halving its batch after an OOM (now declared via oomDownscales) and a
    pre-degraded CPU-head client embedding from a bf16 cast. Neither was visible in
    "cross-check outlier in pool X".
    """
    keys = ("paradigm", "declaredBatchSize", "actualBatchSize", "oomDownscales",
            "actualSteps", "headOnGpu", "headDtype", "streamDtype")
    parts = [f"{k}={md[k]}" for k in keys if md.get(k) is not None]
    loss = md.get("lastLoss")
    if isinstance(loss, (int, float)):
        parts.append(f"loss={float(loss):.4f}")
    tokens = md.get("tokensProcessed")
    if isinstance(tokens, (int, float)):
        parts.append(f"tokens={int(tokens)}")
    return " ".join(parts) if parts else "no declared config"


class ByzantineFlags:
    def __init__(self, users: UserStore, *, publog: PublicLog, ban_threshold: int):
        self.users = users
        self.publog = publog
        self.ban_threshold = ban_threshold      # flags in one subnet before it is banned
        # Deltas whose client declared an OOM-driven batch reduction. They are still
        # judged by the objective gate; they are only spared the byzantine flag, because a
        # smaller effective batch is a legitimate hardware response, not an attack. Before
        # this, a 16 GB volunteer that halved its batch changed its own hardware signature
        # mid-life and its deltas were flagged as cross-check outliers.
        self.oom_exempt = 0

    def flag(self, client_key: str, client_ip: str, reason: str):
        self.publog.event("flag", user=self.publog.who(client_key), reason=reason)
        log.warning(f"🚩 BYZANTINE FLAG: {client_key} ({client_ip}) — {reason}")
        with self.users.lock:
            uid = user_id_from_key(client_key)
            if uid and uid in self.users.db["users"]:
                u = self.users.db["users"][uid]
                u["stats"]["byzantine_flags"] = u["stats"].get("byzantine_flags", 0) + 1
                u["stats"]["last_flag"] = datetime.now(timezone.utc).isoformat()
                u["stats"]["last_flag_reason"] = reason
                self.users.save()
        if client_ip and client_ip != "unknown":
            subnet = get_subnet(client_ip)
            bans.byzantine_flag_counts[subnet] = bans.byzantine_flag_counts.get(subnet, 0) + 1
            if bans.byzantine_flag_counts[subnet] >= self.ban_threshold:
                bans.ban_subnet(self.publog, client_ip, f"subnet has {bans.byzantine_flag_counts[subnet]} byzantine flags")

    def flag_delta(self, path: str, reason: str):
        try:
            with open(path, 'rb') as f:
                ml = struct.unpack('<I', f.read(4))[0]
                md = json.loads(f.read(ml).decode('utf-8'))
            downscales = int(md.get("oomDownscales") or 0)
            if downscales > 0:
                self.oom_exempt += 1
                log.info(f"🩹 {md.get('nodeKey', 'unknown')}: declared {downscales} OOM "
                         f"downscale(s) — not flagging ({reason}); the delta is still judged "
                         f"by the objective gate")
                return
            self.flag(md.get("nodeKey", "unknown"), md.get("nodeIp", "unknown"),
                      f"{reason} [{describe_config(md)}]")
        except Exception as e: log.warning(f"Could not flag delta {path}: {e}")
