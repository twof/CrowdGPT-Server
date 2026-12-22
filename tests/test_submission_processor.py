"""What happens to a submitted delta between the upload and its pool."""
import gzip
import json
import struct
import threading
import time
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from fastapi import HTTPException

from crowdgpt_server import bans
from crowdgpt_server.auth.store import DAILY_KEEP_DAYS, UserStore
from crowdgpt_server.deltas.files import read_metadata
from crowdgpt_server.model.state import ModelState
from crowdgpt_server.model.stats import RunStats
from crowdgpt_server.pools.state import PoolState
from crowdgpt_server.tasks.requirements import CodecGate, DeltaCodecs
from crowdgpt_server.uploads.delta import DeltaReader
from crowdgpt_server.uploads.ledger import SubmissionLedger
from crowdgpt_server.uploads.processing import SubmissionProcessor

SIZE, IP = 8, "203.0.113.7"
HEADER = {"taskId": "t", "loss": 3.5, "localSteps": 100, "tokensProcessed": 1000, "deltaSchema": "embproj1"}


@pytest.fixture
def proc(tmp_path, monkeypatch):
    monkeypatch.setattr(bans, "blacklisted_subnets", {})
    for d in ("deltas", "work"): (tmp_path / d).mkdir()
    limits = {"MAX_SUBMISSIONS_PER_CLIENT_ROUND": 0, "MAX_SUBMISSIONS_PER_SUBNET_ROUND": 0, "MIN_TRAIN_TIME_S": 0, "MIN_SUBMIT_INTERVAL_S": 0,
              "MAX_LOCAL_STEPS": 5000, "MAX_TOKENS_PER_STEP": 1000, "MAX_TOKENS_PER_SEC": 1000, "REQUIRE_TASK_TICKET": False,
              "MAX_CONCURRENT_UPLOADS": 1, "UPLOAD_SLOT_WAIT_S": 1, "ENGRAM_ROW_NORM_MAX": 10.0}
    publog, model, pools = mock.Mock(), ModelState(step=9), PoolState()
    round_state = {"current_round": 3, "is_aggregating": False, "participating_clients": {}}
    tasks = {"t": {"poolId": "p", "shardId": "s", "round": 3, "targetLocalSteps": 100, "targetBatchSize": 2, "targetSeed": 1, "targetOptimizer": "any"}}
    pools.by_id["p"] = {"pool_id": "p", "clients": ["a", "b"], "status": "training", "deltas": {}, "chunk_idx": 0}
    pools.by_client["a"] = "p"
    tickets = mock.Mock(**{"rejection.return_value": None, "receipt_rejection.return_value": None, "issued_at.return_value": None})
    gate = CodecGate(DeltaCodecs(base="off", sparse_frac=0.25, dense_policy="deprecated", engram="q4", engram_policy="prefer"))
    return SubmissionProcessor(
        ledger=SubmissionLedger(None, model=model, round_state=round_state, pools=pools, tasks=tasks, tickets=tickets, refusals=mock.Mock(), limits=limits),
        reader=DeltaReader(gate, model_size=SIZE, engram_dim=2, engram_buckets=4, limits=limits, publog=publog, work=tmp_path / "work", mem_guard=lambda *a: True),
        tickets=tickets, tasks=tasks, pools=pools, round_state=round_state, model=model, hardware={}, cross_checks=mock.Mock(paradigms={}, solo_modules={}),
        lifecycle=mock.Mock(**{"maybe_complete.return_value": False}), completion=mock.Mock(), users=UserStore(tmp_path / "users.json"), stats=RunStats(),
        stats_lock=threading.Lock(), checkpoints=mock.Mock(), status_files=mock.Mock(), publog=publog, deltas=tmp_path / "deltas", work=tmp_path / "work",
        limits=limits, norms={"DELTA_NORM_BASE": 500.0, "DELTA_NORM_ABSOLUTE_MAX": 5000.0}, full_rank=16, cross_check={"ENABLED": True},
        round_config={"MAX_ROUND_HOURS": 1}, max_header_bytes=1000, max_unpacked_bytes=2000, projected_since="2020-01-01T00:00:00Z",
        plausible_loss=lambda x: 0 <= x <= 100)


def request(token=None): return SimpleNamespace(headers={"authorization": f"Bearer {token}"} if token else {})


def payload(proc, values=(0.5,) * SIZE, *, declared=None, pack=gzip.compress, **header):
    head = json.dumps({**HEADER, **header}).encode()
    path = proc.work / "payload.bin"
    path.write_bytes(pack(struct.pack("<I", declared or len(head)) + head + torch.tensor(values).to(torch.bfloat16).view(torch.uint16).numpy().tobytes()))
    return str(path)


def send(proc, key="a", init=None, token=None, **kw):
    path = payload(proc, **kw)
    try: return proc.submit(path, IP, key, request(token), init)
    finally:
        assert [p.name for p in proc.work.iterdir()] == ["payload.bin"]             # no temporary files left
        assert len(list(proc.deltas.iterdir())) == len(proc.pools.by_id.get("p", {"deltas": ()})["deltas"])


def refused(proc, **kw):
    with pytest.raises(HTTPException) as e: send(proc, **kw)
    return e.value


@pytest.mark.parametrize("pack", [gzip.compress, bytes])
def test_a_delta_lands_in_its_pool(proc, pack):
    answer = send(proc, pack=pack, optimizerSteps=900, accum=4)
    path = proc.pools.by_id["p"]["deltas"]["a"]
    assert answer == {"status": "success", "globalStep": 9, "normalized": False, "round": 3, "loss": 3.5, "savedPath": path}
    meta = read_metadata(path)
    assert (meta["nodeKey"], meta["nodeIp"], meta["taskId"], meta["shardId"]) == ("a", IP, "t", "s")
    assert (meta["localSteps"], meta["optimizerSteps"], meta["accum"], meta["rank"]) == (100, 100, 4, 16)
    assert proc.round_state["participating_clients"]["a"]["submitted"] and "a" not in proc.pools.by_client
    assert proc.stats.totals["totalTokens"] == 1000 and proc.stats.totals["lossHistory"] == [3.5]
    assert proc.stats.lora["total_submissions"] == 1 and proc.stats.lora["rank_distribution"] == {"16": 1}
    proc.checkpoints.save_state.assert_called_once_with(); proc.status_files.mark_dirty.assert_called_once_with()
    proc.completion.spawn.assert_not_called()


def test_the_last_delta_completes_the_pool(proc):
    proc.lifecycle.maybe_complete.return_value = True
    send(proc)
    proc.completion.spawn.assert_called_once_with(proc.pools.by_id["p"])


def test_the_account_is_credited(proc):
    proc.users.db["users"]["u"] = {"uuid": "u", "username": "bob", "stats": {}}
    proc.users.add_session("token", "u")
    send(proc, token="token")
    stats = proc.users.db["users"]["u"]["stats"]
    assert (stats["totalTokens"], stats["totalSteps"]) == (1000, 100)
    assert list(stats["daily"].values()) == [{"tokens": 1000, "steps": 100, "submissions": 1}]
    stats["daily"].update({f"2000-01-{d:02d}": {} for d in range(1, 32)} | {f"2000-02-{d:02d}": {} for d in range(1, 10)})
    proc.users.credit("u", 1, 1); proc.users.credit("nobody", 1, 1)
    assert len(stats["daily"]) == DAILY_KEEP_DAYS and "2000-01-01" not in stats["daily"] and stats["totalTokens"] == 1001


@pytest.mark.parametrize("reason, change", [
    ("stale_round", lambda p: p.tasks["t"].update(round=2)),
    ("round_ended_during_upload", lambda p: p.round_state.update(is_aggregating=True)),
    ("pool_gone", lambda p: p.pools.by_id["p"].update(status="forming")),
    ("not_pool_member", lambda p: p.pools.by_id["p"].update(clients=["b"])),
    ("client_round_limit", lambda p: (p.limits.update(MAX_SUBMISSIONS_PER_CLIENT_ROUND=1), p.ledger.count("a", IP, "t"))),
])
def test_a_delta_that_no_longer_counts_is_dropped(proc, reason, change):
    change(proc)
    answer = send(proc)
    assert answer["duplicate"] and answer["reason"] == reason and proc.stats.totals["totalTokens"] == 0


def test_a_second_delta_is_dropped(proc):
    send(proc)
    assert send(proc)["reason"] == "already_submitted" and proc.stats.lora["total_submissions"] == 1


def test_a_retry_after_a_lost_answer_is_replayed(proc):
    proc.tickets.rejection.return_value = "ticket_consumed"
    assert refused(proc).detail == {"reason": "ticket_consumed"}
    proc.tickets.rejection.return_value = None; send(proc)
    for reason in ("ticket_consumed", "ticket_expired", "base_weights_changed"):
        proc.tickets.rejection.return_value = reason
        assert send(proc)["reason"] == "already_submitted" and send(proc, init={"taskId": "t"})["reason"] == "already_submitted"
        assert refused(proc, declared=1001).status_code == 403        # the task is not looked up in a header that is too large
    proc.tickets.rejection.return_value = "ticket_mismatch"
    assert refused(proc).status_code == 403


def test_a_bad_receipt_is_refused(proc):
    proc.tickets.receipt_rejection.return_value = "receipt_missing"
    assert (refused(proc).status_code, refused(proc).detail) == (403, {"reason": "receipt_missing"})


@pytest.mark.parametrize("sent, status, detail", [
    (dict(declared=1001), 400, "Header too large"),
    (dict(declared=999), 400, "Incomplete JSON"),
    (dict(values=(0.5,) * 2000), 413, "Decompressed payload too large"),
    (dict(values=(0.5,) * 2000, pack=bytes), 413, "Payload too large"),
    (dict(init={"weightFormat": "fp16"}, weightFormat="bf16"), 400, "Init mismatch: weightFormat"),
    (dict(init={"engramCodec": "q4"}), 400, "Init mismatch: engramCodec"),
    (dict(taskId="x"), 404, "Task expired"),
    (dict(loss=1e6), 400, {"reason": "implausible_loss"}),
])
def test_what_is_refused(proc, sent, status, detail):
    error = refused(proc, **sent)
    assert (error.status_code, error.detail) == (status, detail)


def test_the_embedding_projection_is_required_once_its_date_has_passed(proc):
    error = refused(proc, deltaSchema="plain")
    assert error.status_code == 426 and error.detail["reason"] == "projection_required"
    for date in ("2999-01-01T00:00:00Z", "not a date"):
        proc.projected_since = date
        assert not proc.projection_required()
    assert send(proc, deltaSchema="plain")["savedPath"]


def test_the_norm_limit_grows_with_the_steps_and_shrinks_with_the_rank(proc):
    assert (proc.max_norm(100), proc.max_norm(400), proc.max_norm(100, 4), proc.max_norm(100, 64)) == (500.0, 1000.0, 250.0, 500.0)
    assert send(proc, values=(300.0,) * SIZE)["normalized"]
    assert read_metadata(proc.pools.by_id["p"]["deltas"]["a"])["delta_norm"] == 500.0


def test_a_huge_delta_bans_the_subnet(proc):
    assert "Delta too large" in refused(proc, values=(3000.0,) * SIZE).detail and bans.blacklisted_subnets


def test_more_steps_than_assigned_are_not_credited(proc):
    send(proc, localSteps=4000)
    assert proc.stats.totals["totalSteps"] == 100


def test_tokens_are_bounded_by_steps_and_time(proc):
    tokens = lambda claimed, steps=10: proc.bounded_tokens({"tokensProcessed": claimed}, "a", steps)
    assert (tokens(5), tokens(1e9), tokens(-5), tokens("x")) == (5, 10_000, 0, 0)
    proc.tickets.issued_at.return_value = time.time() - 5
    assert 5_000 <= tokens(1e9) < 6_000
    proc.tickets.issued_at.return_value = None; proc.limits["REQUIRE_TASK_TICKET"] = True
    assert refused(proc).status_code == 403


def test_training_too_fast_is_refused_unless_the_run_matches_its_ticket(proc):
    proc.limits["MIN_TRAIN_TIME_S"] = 60; proc.tickets.issued_at.return_value = time.time() - 20
    error = refused(proc)
    assert error.status_code == 429 and error.headers["X-Status"] == "wait" and 39 <= int(error.headers["Retry-After"]) <= 41
    assert send(proc, crossCheckUsed=True, actualSeed=1, actualSteps=100, actualBatchSize=2)["savedPath"]


def test_submitting_again_too_soon_is_refused(proc):
    proc.limits["MIN_SUBMIT_INTERVAL_S"] = 60; proc.ledger.last_submit["a"] = time.time() - 20
    assert "Minimum submit interval" in refused(proc).detail


def test_the_training_rule_is_kept_for_the_cross_check(proc):
    send(proc, paradigm="forward", dilocoInner="x", soloModule="wte", soloSplit=2)
    assert proc.cross_checks.paradigms["a"] == {"submissionId": "a", "paradigm": "forward", "dilocoInner": 0}
    assert proc.cross_checks.solo_modules["a"] == {"submissionId": "a", "soloModule": "wte", "soloModules": None, "soloSplit": 2}


def test_a_busy_server_says_so(proc):
    assert proc.slots.acquire(blocking=False) and not proc.slots.acquire(blocking=False)
    error = refused(proc)
    assert error.status_code == 503 and error.headers == {"Retry-After": "120"}
    proc.slots.release()
    assert send(proc)["savedPath"]
    assert proc.slots.acquire(blocking=False)               # given back
