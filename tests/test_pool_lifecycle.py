"""How forming pools end or start, and which tasks still count. Rescue cases are in test_pool_rescue.py."""
from unittest import mock

import pytest

from crowdgpt_server.pools import lifecycle as lifecycle_module
from pool_services import lifecycle

NOW = 100_000.0


@pytest.fixture
def ns(monkeypatch):
    monkeypatch.setattr(lifecycle_module.time, "time", lambda: NOW)
    return {"pools": {}, "client_pool_map": {}, "client_hardware": {}, "active_clients": {},
            "round_state": {"current_round": 7}, "db": {"tasks": {}}, "POOL_STORE": mock.Mock(), "POOL_TIMES": mock.Mock(),
            "MATCHMAKING": {"POOL_SIZE": 2, "FORMING_TIMEOUT_S": 60, "BF16_SOLO_DISSOLVE_S": 300,
                            "FP32_SOLO_DISSOLVE_S": 600, "POOL_COMPLETE_S": 4500}}


def add(ns, *clients, age=0, autocast="bf16", **over):
    pool = {"pool_id": "p1", "status": "forming", "round": 7, "clients": list(clients), "deltas": {},
            "hardware_sig": ("CUDA", 2, autocast), "created_at": NOW - age, **over}
    ns["pools"]["p1"] = pool
    for c in clients: ns["client_pool_map"][c] = "p1"; ns["active_clients"][c] = NOW
    return pool


@pytest.mark.parametrize("autocast, age, kept", [("bf16", 299, True), ("bf16", 301, False), ("fp32", 301, True), ("fp32", 601, False)])
def test_a_client_alone_too_long_has_its_pool_dissolved(ns, autocast, age, kept):
    add(ns, "ip:1.1.1.1", age=age, autocast=autocast)
    lifecycle(ns).tick()
    assert ("p1" in ns["pools"]) is kept
    assert ("ip:1.1.1.1" in ns["client_pool_map"]) is kept
    assert ns["POOL_STORE"].removed.called is not kept


def test_a_pair_starts_after_the_forming_timeout(ns):
    pool = add(ns, "ip:1.1.1.1", "ip:2.2.2.2", age=61)
    activate = mock.Mock()
    lifecycle(ns, activate).tick()
    activate.assert_called_once_with(pool)


def test_two_seats_for_one_person_never_start(ns):
    add(ns, "user:u1:dev:a", "user:u1:dev:b", age=61)
    activate = mock.Mock()
    lifecycle(ns, activate).tick()
    activate.assert_not_called()
    assert ns["pools"] == ns["client_pool_map"] == {}


def test_a_pool_whose_clients_all_went_quiet_is_dropped(ns):
    add(ns, "ip:1.1.1.1", "ip:2.2.2.2")
    ns["active_clients"].clear()
    lifecycle(ns).tick()
    assert ns["pools"] == ns["client_pool_map"] == {}


def test_a_task_lives_while_its_member_trains_in_this_round(ns):
    pool = add(ns, "ip:1.1.1.1", status="training")
    ns["db"]["tasks"]["t1"] = {"round": 7, "poolId": "p1"}
    alive = lifecycle(ns).task_alive_for
    assert alive("t1", "ip:1.1.1.1") is True
    assert alive("t1", "ip:2.2.2.2") is False
    assert alive("unknown", "ip:1.1.1.1") is False
    pool["status"] = "completing"
    assert alive("t1", "ip:1.1.1.1") is False
    pool["status"] = "training"; ns["round_state"]["current_round"] = 8
    assert alive("t1", "ip:1.1.1.1") is False
