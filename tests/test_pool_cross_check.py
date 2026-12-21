"""Running the cross-check on a finished pool: what is kept, credited, flagged and deleted."""
import json
import os
import struct
import threading
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from crowdgpt_server import bans
from crowdgpt_server.crosschecks.flags import ByzantineFlags
from crowdgpt_server.crosschecks.pools import PoolCrossCheck
from crowdgpt_server.crosschecks.verdicts import PoolVerdicts

SIZE = 4


@pytest.fixture
def users():
    return SimpleNamespace(db={"users": {u: {"stats": {}} for u in "abc"}}, lock=threading.Lock(), save=mock.Mock())


@pytest.fixture
def pool(tmp_path):
    def make(*names, **extra):
        deltas = {}
        for name in names:
            values = torch.full((SIZE,), float("nan") if name == "nan" else 1.0)
            head = json.dumps({"nodeKey": f"user:{name}", "nodeIp": "8.8.1.8"}).encode()
            path = tmp_path / name
            path.write_bytes(struct.pack("<I", len(head)) + head + values.to(torch.bfloat16).view(torch.int16).numpy().tobytes())
            deltas[f"user:{name}"] = str(path)
        return {"pool_id": "p1", "clients": list(deltas), "deltas": deltas, **extra}
    return make


def checker(users, verdict=None, room=True):
    gate = mock.Mock(last={})
    gate.check.side_effect = lambda paths, size: verdict(paths)
    return PoolCrossCheck(gate, flags=mock.Mock(), users=users, model_size=SIZE, mem_guard=lambda gb, what: room)


def left(pool):
    return [k[5:] for k, p in pool["deltas"].items() if os.path.exists(p)]


def test_survivors_are_kept_and_their_accounts_credited(users, pool):
    p = pool("a", "b", "c")
    c = checker(users, lambda paths: (paths[:2], [0.5, 0.5], paths[2:], []))
    a, b, outlier = p["deltas"].values()
    assert c.run(p) == [(a, 0.5), (b, 0.5)]
    assert left(p) == ["a", "b"]
    assert [users.db["users"][u]["stats"].get("contributions", 0) for u in "abc"] == [1, 1, 0]
    c.flags.flag_delta.assert_called_once_with(outlier, "cross-check outlier in pool p1")


def test_one_survivor_is_not_enough(users, pool):
    p = pool("a", "b")
    c = checker(users, lambda paths: (paths[:1], [1.0], [], paths[1:]))
    assert c.run(p) is None
    assert left(p) == []
    c.flags.flag_delta.assert_not_called()
    assert users.db["users"]["a"]["stats"] == {}


def test_a_single_delta_is_dropped_without_a_check(users, pool):
    p = pool("a")
    c = checker(users)
    assert c.run(p) is None
    assert left(p) == []
    c.gate.check.assert_not_called()


def test_a_pool_that_does_not_fit_in_memory_is_dropped(users, pool):
    p = pool("a", "b")
    c = checker(users, room=False)
    assert c.run(p) is None
    assert left(p) == []
    c.gate.check.assert_not_called()


def test_a_power_solo_delta_only_has_to_be_finite(users, pool):
    good, bad = pool("a", power=True), pool("nan", power=True)
    c = checker(users)
    assert c.run(good) == [(good["deltas"]["user:a"], 1.0)]
    assert users.db["users"]["a"]["stats"] == {"contributions": 1}
    assert c.run(bad) is None
    assert left(bad) == []
    c.gate.check.assert_not_called()


def test_declared_modules_and_paradigms_reach_the_gate_summary(users, pool):
    p = pool("a", "b")
    c = checker(users, lambda paths: (paths, [0.5, 0.5], [], []))
    for k in p["clients"]:
        c.paradigms[k] = {"submissionId": k, "paradigm": "backprop", "dilocoInner": 0}
    c.run(p)
    assert list(c.gate.last) == ["paradigms"]


@pytest.fixture
def flags(users, monkeypatch):
    monkeypatch.setattr(bans, "byzantine_flag_counts", {})
    monkeypatch.setattr(bans, "blacklisted_subnets", {})
    return ByzantineFlags(users, publog=mock.Mock(), ban_threshold=2)


def test_enough_flags_ban_the_subnet(users, flags):
    flags.flag("user:a", "8.8.1.8", "outlier")
    assert not bans.is_blacklisted("8.8.1.8")
    flags.flag("user:b", "8.8.1.9", "outlier")
    assert bans.is_blacklisted("8.8.1.8")
    assert users.db["users"]["a"]["stats"]["byzantine_flags"] == 1
    assert users.db["users"]["a"]["stats"]["last_flag_reason"] == "outlier"


def test_verdicts_are_recorded_for_each_submission(pool):
    p = pool("a", "b")
    a, b = p["deltas"].values()
    subs = [SimpleNamespace(submission_id=i, delta_path=path) for i, path in (("s1", a), ("s2", b))]
    orch = SimpleNamespace(submission=mock.Mock(load_submissions=lambda pool_id: subs), verification=mock.Mock())
    publog = mock.Mock()
    v = PoolVerdicts(orch, publog=publog, round_state={"current_round": 3}, model=SimpleNamespace(step=7))
    v.publish(p, [(a, 1.0)])
    assert [(c.args, c.kwargs["reason"]) for c in orch.verification.record.call_args_list] == [
        (("s1", "accepted"), "cross_check_passed"), (("s2", "rejected"), "cross_check_outlier")]
    publog.note_pool_losses.assert_called_once_with(3, "p1", [(None, 1)], 7)
    assert publog.event.call_args.args == ("pool_passed",)


def test_a_discarded_pool_is_published_without_an_orchestrator(pool):
    publog = mock.Mock()
    PoolVerdicts(None, publog=publog, round_state={}, model=None).publish(pool("a", "b"), None)
    publog.event.assert_called_once_with("pool_discarded", pool="p1", clients=2, submitted=2, power_solo=False, rescued=False)
