"""What a client must support to get a task: the delta codecs and the model version this deployment asks for."""
import json
from types import SimpleNamespace

import pytest

from crowdgpt_server.tasks import requirements
from crowdgpt_server.tasks.requirements import CodecGate, DeltaCodecs, WrongCodecPeers, check_model_version, parse_model_versions

HOUR = 3600


@pytest.fixture
def clock(monkeypatch):
    clock = SimpleNamespace(now=1_000_000.0)
    monkeypatch.setattr(requirements, "time", SimpleNamespace(time=lambda: clock.now))
    monkeypatch.setattr(requirements, "get_client_key", lambda request: request.key)
    return clock


def ask(key="peer", **headers):
    return SimpleNamespace(key=key, headers={f"X-Client-{k.replace('_', '-')}": v for k, v in headers.items()})


def gate(base="sparse", dense_policy="reject", engram="q4", engram_policy="reject"):
    return CodecGate(DeltaCodecs(base=base, sparse_frac=0.0625, dense_policy=dense_policy, engram=engram, engram_policy=engram_policy))


SPARSE, BOTH = {"Delta_Codec": "sparse"}, {"Delta_Codec": " Sparse", "Engram_Codec": "Q4 "}


def answer(response): return response.status_code, json.loads(response.body)["reason"], response.headers["X-Status"]


def test_a_client_without_the_required_codec_is_told_to_update(clock):
    assert gate().check(ask(**BOTH)) is None
    dense = gate().check(ask())
    assert answer(dense) == (426, "sparse_delta_required", "update") and dense.headers["X-Required-Codec"] == "sparse"
    assert json.loads(dense.body)["requires"] == {"deltaCodec": "sparse", "sparseFrac": 0.0625}
    for headers in (SPARSE, {**SPARSE, "Engram_Codec": "bf16"}):
        old = gate().check(ask(**headers))
        assert answer(old) == (426, "engram_q4_required", "update") and old.headers["X-Required-Engram-Codec"] == "q4"


def test_a_client_that_does_not_train_the_engram_needs_no_engram_codec(clock):
    assert gate().check(ask(**SPARSE, Engram="0")) is None


@pytest.mark.parametrize("lenient", [dict(dense_policy="deprecated", engram_policy="prefer"), dict(base="off", engram="bf16")])
def test_nothing_is_refused_unless_the_deployment_requires_it(clock, lenient):
    g = gate(**lenient)
    g.dense.mark("peer"); g.engram.mark("peer")
    assert g.check(ask()) is None


def test_a_client_that_sent_another_codec_than_it_announced_is_refused_for_six_hours(clock):
    g = gate()
    g.dense.mark("dense"); g.engram.mark("bf16")
    assert answer(g.check(ask("dense", **BOTH)))[1] == "codec_header_lies"
    assert answer(g.check(ask("bf16", **BOTH)))[1] == "engram_codec_header_lies"
    assert g.check(ask("other", **BOTH)) is None
    clock.now += 6 * HOUR
    assert g.check(ask("dense", **BOTH)) is None and g.check(ask("bf16", **BOTH)) is None


def test_the_list_of_such_clients_reports_only_the_recent_ones(clock):
    peers = WrongCodecPeers()
    assert peers.mark("a") is True and peers.mark("a") is False
    clock.now += 5 * HOUR; peers.mark("b")
    assert peers.recent() == {"a": 5 * HOUR, "b": 0.0}
    clock.now += HOUR
    assert peers.recent() == {"b": HOUR} and peers.age("a") == 6 * HOUR and peers.age("c") is None


def test_the_list_drops_old_entries_once_it_is_long(clock):
    peers = WrongCodecPeers()
    for i in range(513): peers.mark(f"old{i}")
    clock.now += 6 * HOUR
    peers.mark("new")
    assert list(peers.seen) == ["new"]


def test_model_versions_are_read_with_or_without_the_v():
    assert parse_model_versions("1.6, V1.7,,v2") == {"v1.6", "v1.7", "v2"}
    assert parse_model_versions(None) == parse_model_versions("") == set()


def test_only_v17_asks_for_a_model_version(clock):
    assert check_model_version(ask(), "v1.6") is None
    assert check_model_version(ask(Model_Versions="v1.6,1.7"), "v1.7") is None
    for headers in ({}, {"Model_Versions": "v1.6"}):
        refused = check_model_version(ask(**headers), "v1.7")
        assert answer(refused) == (426, "model_version_required", "update") and refused.headers["X-Required-Model-Version"] == "v1.7"
