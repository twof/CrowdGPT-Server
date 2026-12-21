"""Banned accounts, clients and subnets.

``until`` is a Unix time, or 0/None for a permanent ban. Expired entries are dropped when checked and
by expire(), which the cleanup loop calls.
"""
import logging
import time
from typing import Dict

from crowdgpt_server.client_ip import get_subnet
from crowdgpt_server.public_log import PublicLog

log = logging.getLogger(__name__)

banned_users: Dict[str, dict] = {}        # user uuid -> {"username", "reason", "bannedAt", "until", "ips"}
banned_client_keys: Dict[str, float] = {}  # client key -> until
blacklisted_subnets: Dict[str, float] = {}  # subnet -> until
byzantine_flag_counts: Dict[str, int] = {}  # subnet -> flags so far; enough of them ban the subnet


def is_user_banned(user_uuid: str) -> bool:
    b = banned_users.get(user_uuid)
    if not b: return False
    exp = b.get("until", 0)
    if exp and time.time() > exp:
        banned_users.pop(user_uuid, None); return False
    return True


def is_client_banned(client_key: str) -> bool:
    if client_key not in banned_client_keys: return False
    exp = banned_client_keys[client_key]
    if exp and time.time() > exp:
        banned_client_keys.pop(client_key, None); return False
    return True


def is_blacklisted(ip: str) -> bool:
    subnet = get_subnet(ip)
    if subnet in blacklisted_subnets:
        if time.time() < blacklisted_subnets[subnet]: return True
        del blacklisted_subnets[subnet]
    return False


def ban_subnet(pub: PublicLog, ip: str, reason: str, hours: int = 24) -> None:
    pub.event("subnet_ban", hours=hours, reason=reason)
    subnet = get_subnet(ip)
    blacklisted_subnets[subnet] = time.time() + hours * 3600
    log.warning(f"🔨 BANNED {subnet} for {hours}h — {reason}")


def expire(now: float) -> None:
    for k in list(banned_client_keys.keys()):
        if banned_client_keys[k] and banned_client_keys[k] < now: del banned_client_keys[k]
    for k, ban in list(banned_users.items()):
        if ban.get("until") and ban["until"] < now: banned_users.pop(k, None)
    for sn in list(blacklisted_subnets.keys()):
        if now > blacklisted_subnets[sn]: del blacklisted_subnets[sn]
