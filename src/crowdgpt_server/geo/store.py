"""The last known country of every client ever seen (user_countries.json)."""
import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Dict

from crowdgpt_server.auth.dependencies import user_id_from_key

log = logging.getLogger(__name__)


def _canonical_country_id(client_key: str) -> str:
    """Dedup per user (3 devices → 1 person). Anonymous stays per-IP."""
    uid = user_id_from_key(client_key)
    return f"user:{uid}" if uid else client_key


class CountryStore:
    """Survives restarts and powers /api/geo?mode=all_time. Hold ``lock`` to read ``entries``."""

    def __init__(self, path: Path):
        self.path = path
        self.entries: Dict[str, dict] = {}
        self.lock = threading.Lock()
        self._save_pending = False

    def load(self) -> None:
        try:
            if self.path.exists():
                with open(self.path, "r", encoding="utf-8") as f:
                    self.entries = json.load(f)
                log.info(f"🌍 Loaded {len(self.entries)} persisted country entries")
        except Exception as e:
            log.warning(f"country load failed: {e}")
            self.entries = {}

    def save(self) -> None:
        self._save_pending = False
        try:
            with self.lock:
                snapshot = dict(self.entries)
            tmp = self.path.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(snapshot, f, indent=2, sort_keys=True)
            os.replace(tmp, self.path)
        except Exception as e:
            log.warning(f"country save failed: {e}")

    def _schedule_save(self) -> None:
        """Debounce: at most one disk write per 60s, covering all changes."""
        with self.lock:
            if self._save_pending:
                return
            self._save_pending = True
        t = threading.Timer(60.0, self.save)
        t.daemon = True
        t.start()

    def record(self, client_key: str, cc: str, ip: str = "") -> None:
        now = time.time()
        cid = _canonical_country_id(client_key)
        with self.lock:
            entry = self.entries.get(cid)
            if entry:
                entry["country"]   = cc
                entry["last_seen"] = now
                if ip: entry["last_ip"] = ip
            else:
                self.entries[cid] = {
                    "country":    cc,
                    "first_seen": now,
                    "last_seen":  now,
                    "last_ip":    ip or "",
                }
        self._schedule_save()
