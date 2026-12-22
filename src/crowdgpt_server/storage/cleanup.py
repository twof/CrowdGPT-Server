"""Forgets old clients, tasks and tickets, and deletes files nothing refers to any more. Runs once a minute."""
import gc
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Set

from crowdgpt_server.aggregation.queue import AggregationQueue
from crowdgpt_server.auth.service import AuthLimits
from crowdgpt_server.bans import expire as expire_bans
from crowdgpt_server.geo.dependencies import LiveClients
from crowdgpt_server.model.snapshots import WeightSnapshots
from crowdgpt_server.model.streaming import WeightStreams
from crowdgpt_server.pools.lifecycle import PoolLifecycle
from crowdgpt_server.pools.state import PoolState
from crowdgpt_server.pools.waiting import WaitingClients
from crowdgpt_server.storage.usage import DiskUsage
from crowdgpt_server.uploads.sessions import UploadSessions

log = logging.getLogger(__name__)

HOUR = 3600
TASK_MAX_AGE_S = 72 * HOUR          # tasks and tickets
CLIENT_MAX_AGE_S = 24 * HOUR        # what is remembered about a client
DISK_WARNING_EVERY_S = 600


@dataclass(kw_only=True)
class Cleanup:
    deltas: Path
    work: Path
    usage: DiskUsage
    free_disk: Callable[[], int]
    pools: PoolState
    queue: AggregationQueue
    live: LiveClients
    waiting: WaitingClients
    uploads: UploadSessions
    snapshots: WeightSnapshots
    streams: WeightStreams
    lifecycle: PoolLifecycle
    auth_limits: AuthLimits
    db: Dict[str, dict]                     # tasks, shardMeta, pendingSubmissions
    tickets: Dict[str, Any]
    tickets_by_task: Dict[str, Any]
    round_state: Dict[str, Any]
    last_seen: List[Dict[str, float]]       # client key -> time; dropped after a day
    per_round: List[Dict[tuple, int]]       # (key, round) -> count; dropped two rounds later
    config: Dict[str, Any]                  # IP_TIMEOUT_S, SHARD_TIMEOUT_S, CLEANUP_INTERVAL_S
    trim_heap: Callable[[], Any]
    _warned_at: float = field(default=0.0, init=False)

    def run_forever(self) -> None:
        while True:
            time.sleep(self.config["CLEANUP_INTERVAL_S"])
            try:
                self.tick()
            except Exception:
                # One bad pass (a file or dict entry vanishing mid-scan) must not stop
                # cleanup for the life of the process.
                log.exception("cleanup loop error; retrying next interval")

    def tick(self) -> None:
        now = time.time()
        # prune auth rate-limit buckets so memory stays bounded
        self.auth_limits.prune(now)
        self._forget_clients(now)
        expire_bans(now)
        tasks = self._forget_tasks(now)
        self.streams.forget_absent(self.live.active)
        self._forget_counts()
        shards = self._forget_shards(now)
        self._delete_deltas()
        self.uploads.expire()
        try: self._delete_orphans()
        except Exception as e: log.error(f"orphan sweep error: {e}")
        try: self.lifecycle.tick()
        except Exception as e: log.error(f"pool cleanup error: {e}")
        if tasks or shards:
            log.info(f"🧹 GC: cleaned {tasks} tasks + {shards} shards")
        gc.collect(); self.trim_heap()

    def _forget_clients(self, now: float) -> None:
        active, hardware = self.live.active, self.live.hardware
        for key in list(active.keys()):
            if now - active[key] > self.config["IP_TIMEOUT_S"]: del active[key]
        self.waiting.prune(active)
        for k in list(hardware.keys()):
            seen = hardware[k].get("last_seen", 0) if isinstance(hardware[k], dict) else 0
            if now - seen > CLIENT_MAX_AGE_S: del hardware[k]
        for times in self.last_seen:
            for k in list(times.keys()):
                if now - times[k] > CLIENT_MAX_AGE_S: times.pop(k, None)

    def _forget_tasks(self, now: float) -> int:
        now_ms = int(now * 1000)
        tasks = self.db["tasks"]
        expired = [tid for tid, meta in list(tasks.items()) if now_ms - meta.get("createdAt", now_ms) > TASK_MAX_AGE_S * 1000]
        for tid in expired:
            tasks.pop(tid, None); self.tickets_by_task.pop(tid, None)
        for k in list(self.tickets.keys()):
            created = self.tickets[k].get("createdAt", now) if isinstance(self.tickets[k], dict) else now
            if now - created > TASK_MAX_AGE_S: self.tickets.pop(k, None)
        return len(expired)

    def _forget_counts(self) -> None:
        current = self.round_state.get("current_round")
        if not isinstance(current, int): return
        for counts in self.per_round:
            for k in list(counts.keys()):
                if isinstance(k, tuple) and len(k) >= 2 and isinstance(k[1], int) and k[1] < current - 2:
                    counts.pop(k, None)

    def _forget_shards(self, now: float) -> int:
        stale = [sid for sid, meta in list(self.db["shardMeta"].items())
                 if int(now * 1000) - meta.get("createdAt", 0) > self.config["SHARD_TIMEOUT_S"] * 1000]
        for sid in stale:
            self.db["shardMeta"].pop(sid, None); self.db["pendingSubmissions"].pop(sid, None)
        return len(stale)

    def _referenced(self) -> Set[str]:
        """The delta files of live pools and of pools waiting for the aggregation. The caller holds the pool lock."""
        files = set()
        for pool in self.pools.by_id.values(): files.update(str(x) for x in pool.get("deltas", {}).values())
        for entry in self.pools.ready: files.update(str(item[0]) for item in entry.get("deltas", []))
        return files

    def _delete_deltas(self) -> None:
        # A stored delta whose pool died is never referenced again: an exception between the apply
        # and its `finally`, an admin dissolve, a crash. Those were kept for 5 h regardless, which is
        # how `pending_deltas` reached 27 GB. Anything no live pool references goes after 30 min.
        with self.pools.lock:
            live, queued = self._referenced(), set(self.queue.in_use)      # can wait longer than 5 h behind a backlog
        now = time.time()
        for f in self.deltas.glob("delta_*.bin"):
            try:
                age = now - f.stat().st_mtime
                if str(f) in queued: continue
                if age > 5 * HOUR or (age > HOUR / 2 and str(f) not in live): f.unlink()
            except FileNotFoundError:
                pass  # removed by aggregation between glob and stat

    def _delete_orphans(self) -> None:
        # Never sweep while an aggregation is in flight. The watchdog captures
        # ready_pools into a local `ready` list and immediately clears
        # ready_pools; between that moment and the aggregator's last os.remove(),
        # the only reference to those merged_*.bin files is the aggregator's
        # local list — which this sweep cannot see. Skipping one 60s tick is
        # harmless; the next sweep catches real orphans.
        if self.round_state.get("is_aggregating", False):
            return
        now = time.time()
        with self.pools.lock:
            live = self._referenced() | set(self.queue.in_use)
        n = 0
        for pat in ("merged_*.bin", "tmp_*.bin"):
            for f in self.deltas.glob(pat):
                try:
                    # 1h → 24h. A legit round can run 4h; a merged file from
                    # 2 hours ago is not orphaned, it's a pending round result.
                    if str(f) not in live and now - f.stat().st_mtime > 24 * HOUR:
                        f.unlink(); n += 1
                except Exception:
                    pass
        try:
            for f in self.work.iterdir():
                try:
                    if f.is_file() and now - f.stat().st_mtime > 3 * HOUR:
                        f.unlink(); n += 1
                except Exception:
                    pass
        except Exception:
            pass
        try:
            n += self.snapshots.sweep(now)
        except Exception:
            pass
        if n:
            log.info(f"🧹 swept {n} orphaned temp/merge file(s)")
        if self.free_disk() < 1.5 * self.usage.limits["MIN_FREE_DISK_TASK_BYTES"] and now - self._warned_at > DISK_WARNING_EVERY_S:
            self._warned_at = now
            log.warning(f"💾 LOW DISK: {self.usage.report()}")
