"""Removes what a banned user still has in the round."""
import os
from typing import Any, Dict

from crowdgpt_server.auth.dependencies import user_id_from_key
from crowdgpt_server.deltas.files import read_metadata
from crowdgpt_server.pools.state import PoolState
from crowdgpt_server.pools.store import PoolStore


class WorkPurge:
    def __init__(self, pools: PoolState, round_state: Dict[str, Any], *, store: PoolStore, lock: Any):
        self.pools = pools
        self.round_state = round_state
        self.store = store
        self.lock = lock            # guards round_state

    def purge(self, user_id: str) -> int:
        """Drop a banned user's pending deltas and pool seats. Returns how many deltas were dropped."""
        purged = 0
        with self.lock:
            kept = []
            for p in self.round_state["pending_deltas"]:
                m = read_metadata(p)
                if m and user_id_from_key(m.get("nodeKey", "")) == user_id:
                    try: os.remove(p)
                    except Exception: pass
                    purged += 1
                else: kept.append(p)
            self.round_state["pending_deltas"] = kept
        with self.pools.lock:
            for pid, pool in list(self.pools.by_id.items()):
                if pool["status"] == "forming":
                    gone = [c for c in pool["clients"] if user_id_from_key(c) == user_id]
                    for c in gone:
                        pool["clients"].remove(c)
                        if self.pools.by_client.get(c) == pid: self.pools.by_client.pop(c, None)
                    if gone and not pool["clients"]:
                        self.pools.by_id.pop(pid, None); self.store.removed(pid)
                    elif gone:
                        self.store.joined(pool, pool["clients"][0])
                for ck in list(pool["deltas"].keys()):
                    if user_id_from_key(ck) == user_id:
                        try: os.remove(pool["deltas"][ck])
                        except Exception: pass
                        del pool["deltas"][ck]
                        purged += 1
        return purged
