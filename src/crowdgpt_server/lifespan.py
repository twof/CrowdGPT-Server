"""What happens before the first request and after the last one."""
import atexit
import logging
import os
import shutil
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict

import anyio
from fastapi import FastAPI

from crowdgpt_server.aggregation.momentum import OuterMomentum
from crowdgpt_server.aggregation.queue import AggregationQueue
from crowdgpt_server.auth.store import UserStore
from crowdgpt_server.boot_log import BootLog
from crowdgpt_server.dataset.chunks import ChunkSchedule
from crowdgpt_server.evaluation.ratchet import LossRatchet
from crowdgpt_server.geo.dependencies import LiveClients
from crowdgpt_server.geo.store import CountryStore
from crowdgpt_server.model.average import WeightAverage
from crowdgpt_server.model.checkpoints import Checkpoints
from crowdgpt_server.model.snapshots import WeightSnapshots
from crowdgpt_server.model.state import ModelState
from crowdgpt_server.pools.state import PoolState
from crowdgpt_server.public_log import PublicLog
from crowdgpt_server.publishing.uploader import WeightUploader
from crowdgpt_server.rounds.store import RoundStore
from crowdgpt_server.status.files import StatusFiles

log = logging.getLogger(__name__)


@dataclass(kw_only=True, eq=False)
class ServerLifespan:
    chunks: ChunkSchedule
    users: UserStore
    checkpoints: Checkpoints
    ratchet: LossRatchet
    model: ModelState
    initialize_model: Callable[[], None]        # fills the model with its starting weights
    snapshots: WeightSnapshots
    momentum: OuterMomentum
    countries: CountryStore
    rounds: RoundStore
    live: LiveClients
    pools: PoolState
    queue: AggregationQueue
    average: WeightAverage
    uploader: WeightUploader
    status_files: StatusFiles
    publog: PublicLog
    round_config: Dict[str, Any]
    boot_log: BootLog
    deltas: Path
    upload_dir: Path
    work: Path

    @asynccontextmanager
    async def lifespan(self, app: FastAPI):
        await self.start()
        yield
        # uvicorn re-raises SIGTERM/SIGINT after a clean shutdown, which skips atexit hooks, so save here.
        # Not reached when start() failed, so state that was never loaded is never written.
        atexit.unregister(self.save)
        self.save()

    async def start(self) -> None:
        # The route handlers are plain `def` (threadpool). Bound the pool so a burst of polling clients
        # cannot exhaust pids.max; it must stay well above the number of requests that can wait on a lock.
        # Set here because the limiter only exists inside the running event loop.
        anyio.to_thread.current_default_thread_limiter().total_tokens = int(os.environ.get("CROWDGPT_REQUEST_THREADS", "24"))
        log.info(f"🔧 Request thread pool: {anyio.to_thread.current_default_thread_limiter().total_tokens}")
        self._load()
        # Registered only now: an exit before state is loaded must not overwrite real files with empty state.
        atexit.register(self.save)
        self.countries.load()
        self.chunks.reconcile(); self.chunks.ensure_permutation(); self.chunks.recover()
        restored = self._resume_round()
        requeued = self.queue.restore()
        self._clear_leftovers(restored)
        self.average.load_counters()
        self.uploader.sync(); self.status_files.write(push_hf=True)
        self.boot_log.write()
        self.publog.event("server_start", step=self.model.step, round=self.live.round_state["current_round"], users=len(self.users.db["users"]),
                          requeuedPools=requeued)
        log.info("=" * 60)
        if requeued:
            threading.Thread(target=self.queue.drain_restored, daemon=True).start()

    def _load(self) -> None:
        self.chunks.load(); self.users.load(); self.checkpoints.load_state(); self.ratchet.load()
        self.initialize_model()
        weights_ok = self.checkpoints.load_model()
        engram_ok = self.checkpoints.load_engram()
        if self.model.step > 0 and not (weights_ok and engram_ok):
            raise RuntimeError(f"Saved state is at step {self.model.step} but its checkpoint could not be loaded; "
                               "refusing to continue on random weights. Restore model_latest.bin / "
                               "engram_latest.bin or reset the run.")
        self.snapshots.release()    # lazy: built by WeightSnapshots.for_step on the first /fl/task that needs it

    def _resume_round(self) -> bool:
        """Continue the saved round, or start a new one. Returns whether it was continued."""
        round_state = self.live.round_state
        restored = self.rounds.restore()
        # The round duration is configuration, not saved state.  MAX_ROUND_HOURS has no other
        # executable consumer: the live value is round_state["round_duration_hours"], which the
        # restore above overwrites from SQLite and every round end re-persists — so a persisted
        # 4.0 would otherwise survive this edit forever.  One operator edit must win.
        round_state["round_duration_hours"] = self.round_config["MAX_ROUND_HOURS"]
        if not restored:
            with self.pools.lock:
                self.pools.by_id.clear(); self.pools.by_client.clear(); self.pools.ready.clear()
            round_state["round_start_time"] = time.time()
            # Never reuse a round number: records and receipts are keyed by round.
            round_state["current_round"] = max(self.model.step + 1, (self.rounds.last_number() or 0) + 1)
        self.rounds.save()
        return restored

    def _clear_leftovers(self, restored: bool) -> None:
        try:
            if not restored:
                # The deltas of a round that was not restored, except the queued ones.
                for f in self.deltas.glob("*.bin"):
                    if str(f) not in self.queue.in_use: f.unlink()
                log.info("🧹 Cleared old pending delta files")
            else:
                log.info("🧹 Kept pending delta files referenced by the restored round")
        except Exception: pass
        try:
            for p in self.upload_dir.iterdir():
                if p.is_dir(): shutil.rmtree(p, ignore_errors=True)
                else: p.unlink(missing_ok=True)
            log.info("🧹 Cleared old pending upload dirs")
        except Exception: pass
        try:
            for f in self.work.iterdir():
                if f.is_file(): f.unlink(missing_ok=True)
            log.info("🧹 Cleared old work_tmp files")
        except Exception: pass
        try:
            if self.snapshots.directory.exists():
                for f in self.snapshots.directory.iterdir():
                    if f.is_file(): f.unlink(missing_ok=True)
                log.info("🧹 Cleared old bf16 snapshot files")
        except Exception: pass

    def save(self) -> None:
        # Registered from start() only: an import (tests, tools) must never overwrite real state with defaults.
        log.info("🛑 Shutting down, saving final state...")
        try:
            self.momentum.flush()
            self.checkpoints.save_state(); self.checkpoints.save_model(); self.checkpoints.save_engram()
            with self.users.lock:
                self.users.save()
            self.chunks.save()
        except Exception as e: log.error(f"emergency_save: {e}")
        try: self.status_files.write(push_hf=False)
        except Exception: pass
