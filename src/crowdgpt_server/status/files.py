"""status.json and leaderboard.json in the state directory, and their copy on Hugging Face."""
import json
import logging
import shutil
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, List

from crowdgpt_server.auth.store import UserStore, trust_score
from crowdgpt_server.geo.dependencies import LiveClients
from crowdgpt_server.model.publication import PublicationState
from crowdgpt_server.model.state import ModelState
from crowdgpt_server.model.stats import RunStats
from crowdgpt_server.pools.gpu import pool_hardware_breakdown
from crowdgpt_server.pools.state import PoolState
from crowdgpt_server.public_log import PublicLog
from crowdgpt_server.publishing.downloads import WeightDownloads
from crowdgpt_server.publishing.repository import HubRepository

log = logging.getLogger(__name__)

MIN_INTERVAL_S = 2.0        # between two writes of the files
PUSH_INTERVAL_S = 300       # between two copies to Hugging Face


def short_number(n) -> str:
    if n >= 1e12: return f"{n/1e12:.1f}T"
    if n >= 1e9: return f"{n/1e9:.1f}B"
    if n >= 1e6: return f"{n/1e6:.1f}M"
    if n >= 1e3: return f"{n/1e3:.1f}K"
    return str(n)


def _write_json(path: Path, data) -> None:
    with open(path, 'w', encoding='utf-8') as f: json.dump(data, f, indent=2)


class StatusFiles:
    """Writing them serialises every account and the public log.  It used to happen on every submission
    under a global lock: with 100 peers that is 100 full rewrites, on the submit path, and every
    status/admin read waited behind it.  A submission now only calls `mark_dirty`; one thread writes at
    most once per interval, so the cost is constant in the fleet size."""

    def __init__(self, directory: Path, *, stats: RunStats, users: UserStore, live: LiveClients, pools: PoolState, round_state: dict,
                 model: ModelState, published: PublicationState, downloads: WeightDownloads, flag_counts: dict, cross_check: dict,
                 matchmaking: dict, publog: PublicLog, repo: HubRepository, api: Callable[[], Any], add_file: Callable[..., Any]):
        self.directory = directory
        self.stats = stats
        self.users = users
        self.live = live
        self.pools = pools
        self.round_state = round_state
        self.model = model
        self.published = published
        self.downloads = downloads
        self.flag_counts = flag_counts      # byzantine flags per client or subnet
        self.cross_check = cross_check
        self.matchmaking = matchmaking
        self.publog = publog
        self.repo = repo
        self.api = api                      # a huggingface_hub.HfApi with the write token
        self.add_file = add_file            # huggingface_hub.CommitOperationAdd
        self.push_lock = threading.Lock()
        self._dirty = False
        self._last_write = 0.0

    def mark_dirty(self) -> None:
        self._dirty = True

    def write_if_due(self, now: float) -> None:
        if not self._dirty or now - self._last_write < MIN_INTERVAL_S: return
        self._dirty = False
        self._last_write = now
        self.write(push_hf=False)

    def write_forever(self) -> None:
        while True:
            time.sleep(1.0)
            try: self.write_if_due(time.time())
            except Exception as e:
                log.error(f"❌ status writer: {e}")
                time.sleep(5)

    def push_forever(self) -> None:
        if not self.repo.enabled: return
        time.sleep(60)
        while True:
            try: self.write(push_hf=True)
            except Exception as e: log.error(f"❌ status push: {e}")
            time.sleep(PUSH_INTERVAL_S)

    def write(self, push_hf: bool = True) -> None:
        leaderboard = self._leaderboard()
        status = self._status(participants=len(leaderboard))
        try:
            _write_json(self.directory / "status.json", status)
            _write_json(self.directory / "leaderboard.json", leaderboard)
        except Exception as e: log.error(f"❌ Failed to save json files: {e}")
        self.publog.export_static()
        if push_hf and self.repo.enabled: self._push(status, leaderboard)

    def _leaderboard(self) -> List[dict]:
        with self.users.lock:
            entries = [{"uuid": u["uuid"], "username": u["username"],
                "contributions": u["stats"].get("contributions", 0),
                "totalTokens": u["stats"].get("totalTokens", 0),
                "totalSteps": u["stats"].get("totalSteps", 0),
                "trustScore": trust_score(u["stats"]),
                "byzantineFlags": u["stats"].get("byzantine_flags", 0),
                "power": bool(u.get("power", False))} for u in self.users.db["users"].values()]
        return sorted(entries, key=lambda x: x["totalTokens"], reverse=True)

    def _status(self, participants: int) -> dict:
        totals, cc = self.stats.totals, self.cross_check
        losses = totals["lossHistory"]
        loss_change = (round(((losses[-1] - losses[0]) / losses[0]) * 100, 1)
            if len(losses) >= 2 and losses[0] > 0 else 0.0)
        with self.pools.lock:
            pools = self.pools.by_id
            matchmaking = {"poolSize": self.matchmaking["POOL_SIZE"], "activePools": len(pools),
                "formingPools": sum(1 for p in pools.values() if p["status"] == "forming"),
                "trainingPools": sum(1 for p in pools.values() if p["status"] == "training"),
                "readyPools": len(self.pools.ready),
                "poolBreakdown": pool_hardware_breakdown(pools.values(), self.live.hardware)}
        return {"totalParticipants": participants,
            "totalContributions": self.stats.lora.get("total_submissions", 0),
            "activeGpus": self.live.active_count(), "totalTokens": totals["totalTokens"],
            "trainingLossChange": loss_change, "globalStep": self.model.step,
            "lastLoss": totals["lastLoss"],
            "updatedAt": datetime.now(timezone.utc).isoformat(),
            "currentRound": self.round_state["current_round"],
            "hfRevision": self.published.revision, "hfRevisionStep": self.published.step,
            "hfDirectDownloads": bool(self.downloads.metadata()),
            "crossCheck": {"enabled": cc["ENABLED"], "cohortSize": cc["COHORT_SIZE"],
                "maxOverflow": cc["MAX_OVERFLOW"], "threshold": cc["DISTANCE_THRESHOLD_RATIO"],
                "targetBatchSize": cc["TARGET_BATCH_SIZE"], "targetLocalSteps": cc["TARGET_LOCAL_STEPS"],
                "targetOptimizer": cc["TARGET_OPTIMIZER"], "targetLr": cc["TARGET_LR"],
                "targetWarmupSteps": cc["TARGET_WARMUP_STEPS"]},
            "matchmaking": matchmaking, "byzantineFlagCounts": dict(self.flag_counts)}

    def _push(self, status: dict, leaderboard: List[dict]) -> None:
        if not self.push_lock.acquire(blocking=False): return
        temp_dir = None
        try:
            api = self.api()
            temp_dir = Path(tempfile.mkdtemp(prefix="hf_status_", dir=str(self.directory)))
            badge = {"schemaVersion": 1, "label": "Tokens Processed", "message": short_number(status["totalTokens"]), "color": "blue"}
            operations = []
            for name, data in (("status.json", status), ("leaderboard.json", leaderboard), ("badge_tokens.json", badge)):
                _write_json(temp_dir / name, data)
                operations.append(self.add_file(path_in_repo=name, path_or_fileobj=str(temp_dir / name)))
            operations += self.publog.hf_operations(temp_dir, self.add_file)
            api.create_commit(repo_id=self.repo.repo_id, repo_type="model", operations=operations,
                commit_message=f"chore: update stats ({badge['message']} tokens)")
            log.info("✅ Uploaded status/leaderboard/badge to HF")
        except Exception as e: log.error(f"❌ HF status upload failed: {e}")
        finally:
            if temp_dir is not None and temp_dir.exists(): shutil.rmtree(temp_dir, ignore_errors=True)
            self.push_lock.release()
