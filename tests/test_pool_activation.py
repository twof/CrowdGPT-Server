"""What a pool gets when it starts training: a chunk, a task and a saved record."""
import threading
from types import SimpleNamespace
from unittest import mock

import pytest

from crowdgpt_server.dataset.state import DatasetState
from crowdgpt_server.model.state import ModelState
from pool_services import activator, matchmaker


@pytest.fixture
def ns():
    return {
        "client_hardware": {"a": {"vram_gb": 8.0}, "b": {"vram_gb": 24.0}},
        "round_state": {"current_round": 7}, "db": {"tasks": {}}, "DATASET": DatasetState(), "MODEL": ModelState(step=100),
        "CHUNKS": mock.Mock(take=mock.Mock(return_value=11), lock=threading.Lock()), "POOL_STORE": mock.Mock(),
        "CROSS_CHECK": {"TARGET_LOCAL_STEPS": 500, "TARGET_BATCH_SIZE": 2, "TARGET_ACCUM_STEPS": 8},
        "COMPAT": SimpleNamespace(target_autocast=lambda pool: "bf16", target_optimizer=lambda pool: "adamw8bit",
                                  target_deltanet_kernel=lambda pool, autocast: None),
        "SIZER": SimpleNamespace(throughput_step_cap=lambda pid, clients, steps, precision: (steps, None, False, ""),
                                 round_step_cap=lambda pid, clients, steps, precision: (steps, ""),
                                 round_time_left_s=lambda: 600.0,
                                 target_warmup_steps=lambda pool: 0, target_lr=lambda pool: 1e-4),
        "MATCHMAKING": {}, "POWER": {"SOLO_ENABLED": True}, "keep_snapshot": mock.Mock(),
    }


def forming(*clients):
    return {"pool_id": "p1", "clients": list(clients), "status": "forming", "deltas": {}}


def test_activation_opens_a_task_and_saves_the_pool(ns):
    pool = forming("a", "b")
    assert activator(ns).activate(pool) is True
    task = ns["db"]["tasks"]["round_7_p1"]
    assert (pool["status"], pool["task_id"], pool["chunk_idx"], pool["base_step"]) == ("training", "round_7_p1", 11, 100)
    assert (task["chunkIdx"], task["round"], task["baseStep"], task["poolClients"]) == (11, 7, 100, ["a", "b"])
    assert task["targetLocalSteps"] == pool["target_steps"] == 500     # sized for the 8 GB card
    assert ns["DATASET"].current_shard["assignedClients"] == ["a", "b"]
    ns["POOL_STORE"].activated.assert_called_once_with(pool)
    ns["keep_snapshot"].assert_called_once_with(100)


def test_a_pool_that_cannot_finish_in_the_round_uses_no_chunk(ns):
    ns["SIZER"].round_step_cap = lambda pid, clients, steps, precision: (8, "")
    pool = forming("a", "b")
    assert activator(ns).activate(pool) is False
    assert pool == forming("a", "b")
    ns["CHUNKS"].take.assert_not_called()


def test_a_failed_snapshot_does_not_stop_the_pool(ns):
    ns["keep_snapshot"].side_effect = RuntimeError("no memory")
    assert activator(ns).activate(forming("a")) is True


@pytest.mark.parametrize("enabled, clients, status", [
    (True, ["a"], "training"), (True, ["a", "b"], "forming"), (False, ["a"], "forming")])
def test_a_power_user_starts_alone_only_when_nobody_joined(ns, enabled, clients, status):
    ns["POWER"]["SOLO_ENABLED"] = enabled
    pool = forming(*clients)
    ns["pools"] = {"p1": pool}
    assert matchmaker(ns, activator(ns).activate).start_solo("a", pool) is pool
    assert pool["status"] == status
    assert pool.get("power", False) is (status == "training")
