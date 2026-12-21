"""The pools: groups of clients training the same chunk."""
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass(frozen=True)
class PoolState:
    """One instance for the life of the server, only ever changed in place. Hold ``lock`` to use it."""
    by_id: Dict[str, dict] = field(default_factory=dict)       # pool id -> pool
    by_client: Dict[str, str] = field(default_factory=dict)    # client key -> id of the pool it is in
    ready: List[dict] = field(default_factory=list)            # finished pools waiting to be aggregated
    lock: Any = field(default_factory=threading.RLock)
