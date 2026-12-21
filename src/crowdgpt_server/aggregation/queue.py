"""Finished pools waiting for their turn to be added to the model, one batch at a time. They survive a restart."""
import logging
import os
import threading
from typing import Any, Callable, Dict, List, Optional

from crowdgpt_server.model.state import ModelState
from crowdgpt_server.pools.state import PoolState

log = logging.getLogger(__name__)


class AggregationQueue:
    def __init__(self, pools: PoolState, *, scheduling: Optional[Any], model: ModelState,
                 apply: Callable[[List[dict]], None], wait_idle: Callable[[], None], max_batch: int):
        self.pools = pools
        self.scheduling = scheduling            # the orchestrator's SchedulingService, or None
        self.model = model
        self.apply = apply                      # adds a batch of pools to the model
        self.wait_idle = wait_idle              # waits a little for running weight downloads
        self.max_batch = max_batch              # so that a burst never becomes one aggregation of many hours
        self.lock = threading.Lock()            # held while the model changes; take it before pools.lock
        self.waiting: List[dict] = []           # guarded by pools.lock
        # Delta file -> how many queued or running entries use it. The files are no longer in any pool, and
        # the cleanup would otherwise delete the older ones while they wait.
        self.in_use: Dict[str, int] = {}        # guarded by pools.lock

    def add(self, entry: dict) -> None:
        """Hold pools.lock."""
        self.protect([entry])
        self._queued(entry)
        self.waiting.append(entry)

    def drain(self) -> None:
        """Apply the queued online pools in bounded batches (<= max_batch).

        Pools that finished while the lock was busy are coalesced instead of running N serial
        single-pool aggregations back-to-back.
        """
        with self.lock:
            while True:
                with self.pools.lock:
                    if not self.waiting:
                        break
                    batch = self.waiting[:self.max_batch]
                    del self.waiting[:self.max_batch]
                self._started(batch)
                try:
                    self.wait_idle()
                    self.apply(batch)
                finally:
                    self._finished(batch)
                    with self.pools.lock:
                        self.release(batch)

    def drain_restored(self) -> None:
        try: self.drain()
        except Exception as e: log.exception(f"❌ Aggregation of restored pools failed: {e}")

    def restore(self) -> int:
        """Put the pools that were waiting for an online aggregation back in the queue.

        A batch that was running is not repeated: emergency_save() writes the resident weights without
        waiting for it, so the checkpoint may already hold part of it, and a batch that got the process
        killed would do it again on every boot.
        """
        if self.scheduling is None: return 0
        try:
            interrupted = self.scheduling.load_aggregation_queue("applying")
            ready, dropped = [], []
            for entry in self.scheduling.load_aggregation_queue("queued"):
                # A base step ahead of the model means the run was reset or an older checkpoint loaded.
                usable = ((entry.get("weight_step") or 0) <= self.model.step
                          and all(os.path.exists(path) for path, _w in entry["deltas"]))
                (ready if usable else dropped).append(entry)
            self._finished(interrupted + dropped)
            with self.pools.lock:
                self.protect(ready)
                self.waiting.extend(ready)
            if ready or interrupted or dropped:
                log.info(f"🗄️ Aggregation queue: {len(ready)} pool(s) restored, {len(interrupted)} lost in "
                         f"an interrupted batch, {len(dropped)} dropped (delta missing or other weights)")
            return len(ready)
        except Exception as e:
            log.error(f"❌ Aggregation queue restore failed: {e}")
            return 0

    def protect(self, entries) -> None:
        """Pin delta paths handed to the aggregation against orphan cleanup (hold pools.lock)."""
        for entry in (entries or ()):
            for item in entry.get("deltas", ()):
                p = str(item[0])
                self.in_use[p] = self.in_use.get(p, 0) + 1

    def release(self, entries) -> None:
        """Unpin delta paths after the aggregation completes (hold pools.lock)."""
        for entry in (entries or ()):
            for item in entry.get("deltas", ()):
                p = str(item[0])
                cnt = self.in_use.get(p, 0) - 1
                if cnt <= 0:
                    self.in_use.pop(p, None)
                else:
                    self.in_use[p] = cnt

    def _queued(self, entry: dict) -> None:
        """Record a pool waiting for its online aggregation, so a restart does not lose it."""
        if self.scheduling is None: return
        try: entry["queue_id"] = self.scheduling.enqueue_aggregation(entry)
        except Exception as e: log.warning(f"⚠️ aggregation queue persist failed: {e}")

    def _started(self, batch: List[dict]) -> None:
        if self.scheduling is None: return
        try: self.scheduling.start_aggregation([e["queue_id"] for e in batch if "queue_id" in e])
        except Exception as e: log.warning(f"⚠️ aggregation start persist failed: {e}")

    def _finished(self, batch: List[dict]) -> None:
        if self.scheduling is None: return
        try: self.scheduling.finish_aggregation([e["queue_id"] for e in batch if "queue_id" in e])
        except Exception as e: log.warning(f"⚠️ aggregation finish persist failed: {e}")
