"""Whether two clients are the same person: same account, or same address."""
from typing import Dict

from crowdgpt_server.auth.dependencies import user_id_from_key


def actor_ip(hardware: Dict[str, dict], client_key: str) -> str:
    """Best-effort source IP for a client key.
    Falls back to the `ip:` prefix when its hardware entry has been GC'd."""
    if client_key.startswith("ip:"):
        return client_key[3:]
    hw = hardware.get(client_key)
    return (hw.get("client_ip") if hw else "") or ""


def has_same_actor(pool: dict, client_key: str, hardware: Dict[str, dict]) -> bool:
    """True if adding client_key to this pool would let one actor
    (same user UUID, OR same source IP) occupy two or more slots.

    One actor filling a pool defeats the mandatory cross-check: they
    can submit N colluding or identical deltas and pass verification.
    Applies to both logged-in clients (same UUID across devices) and
    anonymous clients (same IP across 'identities')."""
    my_uid = user_id_from_key(client_key)
    my_ip  = actor_ip(hardware, client_key)
    for c in pool.get("clients", []):
        if c == client_key:
            continue
        if my_uid and user_id_from_key(c) == my_uid:
            return True
        if my_ip and actor_ip(hardware, c) == my_ip:
            return True
    return False
