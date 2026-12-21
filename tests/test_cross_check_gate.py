"""Which check a pool's deltas go through, and what the replay check decides."""
import json
import struct

import pytest
import torch

from crowdgpt_server.crosschecks.gate import CrossCheckGate

SIZE = 4


class Geometric:
    def __init__(self):
        self.seen = []

    def check(self, paths, model_size):
        self.seen.append((paths, model_size))
        return paths, [1.0] * len(paths), [], []


class Log:
    def __init__(self):
        self.events = []

    def event(self, name, **fields):
        self.events.append((name, fields))


@pytest.fixture(autouse=True)
def no_mode(monkeypatch):
    monkeypatch.delenv("CROWDGPT_CROSS_CHECK", raising=False)


@pytest.fixture
def deltas(tmp_path):
    def write(name, tokens):
        head = json.dumps({"tokensProcessed": tokens}).encode()
        (tmp_path / name).write_bytes(struct.pack("<I", len(head)) + head + torch.ones(SIZE, dtype=torch.bfloat16).view(torch.int16).numpy().tobytes())
        return str(tmp_path / name)
    return [write("good", 300), write("bad", 100)]


def gate(fallback):
    return CrossCheckGate(Geometric(), publog=Log(), fallback=fallback)


def test_without_an_evaluator_the_fallback_decides_the_check(deltas):
    g = gate("legacy")
    assert g.check(deltas, SIZE)[0] == deltas
    assert g.geometric.seen == [(deltas, SIZE)]
    assert g.state()["crossCheck"] == "legacy"

    g = gate("accept")
    kept, weights, rejected, unreadable = g.check(deltas, SIZE)
    assert (kept, weights, rejected, unreadable) == (deltas, [0.75, 0.25], [], [])
    assert g.geometric.seen == []
    assert g.summary()["unmeasured"] == 2


def test_an_evaluator_replaces_the_fallback_and_rejects_a_measured_regression(deltas):
    g = gate("legacy")
    g.set_replay_evaluator(lambda path: 9.0 if path.endswith("bad") else 7.9, base_loss=8.0, margin=0.01)
    kept, weights, rejected, unreadable = g.check(deltas, SIZE)
    assert (kept, weights, rejected, unreadable) == (deltas[:1], [1.0], deltas[1:], [])
    assert g.geometric.seen == []
    assert g.summary()["rejected"] == 1


def test_the_environment_can_force_the_geometric_check(deltas, monkeypatch):
    g = gate("accept")
    g.set_replay_evaluator(lambda path: 1.0, base_loss=8.0)
    monkeypatch.setenv("CROWDGPT_CROSS_CHECK", "legacy")
    g.check(deltas, SIZE)
    assert g.geometric.seen == [(deltas, SIZE)]
    assert g.state()["crossCheck"] == "legacy"


def test_a_delta_that_cannot_be_read_is_reported_apart(deltas, tmp_path):
    g = gate("accept")
    kept, _, rejected, unreadable = g.check([*deltas, str(tmp_path / "missing")], SIZE)
    assert (kept, rejected, unreadable) == (deltas, [], [str(tmp_path / "missing")])


def test_each_replay_round_publishes_what_the_gate_could_prove(deltas):
    g = gate("accept")
    g.check(deltas, SIZE)
    assert [(n, f["level"]) for n, f in g.publog.events] == [("objective_gate", "unmeasured")]


def test_the_summary_is_a_copy():
    g = gate("accept")
    g.summary()["x"] = 1
    assert g.summary() == {}
