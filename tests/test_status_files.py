"""status.json and leaderboard.json: what is in them, when they are written, and the copy on Hugging Face."""
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from crowdgpt_server.model.publication import PublicationState
from crowdgpt_server.model.state import ModelState
from crowdgpt_server.model.stats import RunStats
from crowdgpt_server.pools.state import PoolState
from crowdgpt_server.status.files import StatusFiles, short_number


class Rig:
    def __init__(self, tmp):
        self.tmp, self.commits, self.exports, self.fails = tmp, [], 0, False
        users = {n: {"uuid": n, "username": n, "stats": {"totalTokens": t, "contributions": 1}} for n, t in (("ann", 5), ("bob", 9))}
        self.stats, self.pools, self.repo = RunStats(), PoolState(), SimpleNamespace(repo_id="org/model", enabled=True)
        self.stats.totals.update(totalTokens=1500, lossHistory=[4.0, 3.0], lastLoss=3.0)
        cross_check = {k: 1 for k in ("ENABLED", "COHORT_SIZE", "MAX_OVERFLOW", "DISTANCE_THRESHOLD_RATIO", "TARGET_BATCH_SIZE",
                                      "TARGET_LOCAL_STEPS", "TARGET_OPTIMIZER", "TARGET_LR", "TARGET_WARMUP_STEPS")}
        self.files = StatusFiles(
            tmp, stats=self.stats, users=SimpleNamespace(db={"users": users}, lock=threading.Lock()), live=SimpleNamespace(active_count=lambda: 4, hardware={}),
            pools=self.pools, round_state={"current_round": 3}, model=ModelState(step=7), published=PublicationState(revision="rev", step=6),
            downloads=SimpleNamespace(metadata=lambda: None), flag_counts={"x": 2}, cross_check=cross_check, matchmaking={"POOL_SIZE": 2},
            publog=self, repo=self.repo, api=lambda: self, add_file=lambda **kw: SimpleNamespace(**kw))

    def export_static(self): self.exports += 1
    def hf_operations(self, folder, add_file): return [add_file(path_in_repo="public_log.json", path_or_fileobj=None)]

    def create_commit(self, *, repo_id, repo_type, operations, commit_message):
        if self.fails: raise RuntimeError("hub down")
        self.commits.append((commit_message, {o.path_in_repo: json.loads(Path(o.path_or_fileobj).read_text()) for o in operations if o.path_or_fileobj}))

    def read(self, name): return json.loads((self.tmp / name).read_text())


@pytest.fixture
def rig(tmp_path): return Rig(tmp_path)


def test_what_is_written(rig):
    rig.pools.by_id.update(a={"status": "forming", "clients": []}, b={"status": "training", "clients": []})
    rig.pools.ready.append({})
    rig.files.write(push_hf=False)
    status = rig.read("status.json")
    assert (status["totalParticipants"], status["activeGpus"], status["totalTokens"], status["trainingLossChange"]) == (2, 4, 1500, -25.0)
    assert (status["globalStep"], status["currentRound"], status["hfRevision"], status["hfDirectDownloads"]) == (7, 3, "rev", False)
    pools = status["matchmaking"]
    assert (pools["activePools"], pools["formingPools"], pools["trainingPools"], pools["readyPools"]) == (2, 1, 1, 1)
    assert status["byzantineFlagCounts"] == {"x": 2}
    assert [u["username"] for u in rig.read("leaderboard.json")] == ["bob", "ann"]
    assert rig.exports == 1 and rig.commits == []


def test_the_copy_on_hugging_face(rig):
    rig.files.write()
    message, files = rig.commits[0]
    assert message == "chore: update stats (1.5K tokens)"
    assert files["status.json"] == rig.read("status.json") and files["leaderboard.json"] == rig.read("leaderboard.json")
    assert files["badge_tokens.json"]["message"] == "1.5K"
    rig.fails = True
    rig.files.write()                       # not an error, and the next one can go
    assert not rig.files.push_lock.locked() and not list(rig.tmp.glob("hf_status_*"))
    rig.fails = rig.repo.enabled = False
    rig.files.write()
    with rig.files.push_lock:               # one push at a time; the others are skipped
        rig.repo.enabled = True; rig.files.write()
    assert len(rig.commits) == 1


@pytest.mark.parametrize("n, text", [(5, "5"), (1500, "1.5K"), (2e6, "2.0M"), (3e9, "3.0B"), (4e12, "4.0T")])
def test_short_numbers(n, text): assert short_number(n) == text


def test_many_changes_make_one_write(rig):
    files = rig.files
    files.write_if_due(100.0)
    assert rig.exports == 0                 # nothing changed
    files.mark_dirty(); files.mark_dirty()
    files.write_if_due(100.0)
    assert rig.exports == 1
    files.mark_dirty(); files.write_if_due(101.0)
    assert rig.exports == 1                 # at most one every 2 seconds
    files.write_if_due(102.5); files.write_if_due(110.0)
    assert rig.exports == 2 and rig.commits == []
