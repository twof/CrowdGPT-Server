"""Clients waiting for a task, with the moment each one started to wait."""
import time
from typing import Any, Dict, Optional


class WaitingClients:
    """The server stamps the time itself: a client cannot claim to have been starved, so the extra seat
    cannot be requested by asking nicely."""

    def __init__(self, entries: Optional[Dict[str, dict]] = None):
        self.entries = {} if entries is None else entries    # client key -> {"since": time, "hw": hardware signature}

    def mark(self, client_key: str, hw_sig) -> None:
        self.entries.setdefault(client_key, {"since": time.time(), "hw": hw_sig})

    def clear(self, client_key: str) -> None:
        self.entries.pop(client_key, None)

    def waited_s(self, client_key: str) -> float:
        entry = self.entries.get(client_key)
        if entry is None:
            return 0.0
        return max(0.0, time.time() - float(entry.get("since", time.time())))

    def prune(self, active: Dict[str, Any]) -> None:
        """Forgets clients that stopped polling."""
        for key in list(self.entries.keys()):
            if key not in active: self.entries.pop(key, None)
