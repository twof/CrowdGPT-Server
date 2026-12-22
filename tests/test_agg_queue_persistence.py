"""Pools that passed the cross-check and wait for an online aggregation survive a restart."""
from __future__ import annotations

import ast
import asyncio
import builtins
import logging
import os
import sys
import threading
import time
from pathlib import Path
from unittest import mock

import pytest


from crowdgpt_server.orchestrator import Orchestrator  # noqa: E402

from crowdgpt_server.model.state import ModelState
from crowdgpt_server.pools.state import PoolState
from pool_services import aggregation_queue, completion
from server_source import SERVER_PY
TREE = ast.parse(SERVER_PY.read_text(encoding="utf-8"))


class Server:
    """The aggregation queue on a real SQLite store, with the aggregation itself faked.

    Opening a second Server on the same directory is a restart: everything in memory is new.
    """

    def __init__(self, base: Path, *, step: int = 100, max_batch: int = 8, apply=None):
        self.deltas = base / "pending_deltas"
        self.deltas.mkdir(exist_ok=True)
        self.orch = Orchestrator.open(base / "state.sqlite3", identity_path=base / "node.pem")
        self.applied: list = []
        self.pools = PoolState()
        self.agg = aggregation_queue(self.pools, apply or self._apply, scheduling=self.orch.scheduling, model=ModelState(step=step),
                                     max_batch=max_batch)
        self.completion = completion(self.pools, self.agg, lambda p: [(d, 1.0 / len(p["deltas"])) for d in p["deltas"].values()])

    def _apply(self, batch):
        self.applied.append([e["pool_id"] for e in batch])
        for entry in batch:
            for path, _weight in entry["deltas"]:
                os.remove(path)

    @property
    def queue(self):
        return self.agg.waiting

    def pool(self, pid: str, *, weight_step: int = 95, power: bool = False) -> dict:
        paths = {}
        for client in (("a",) if power else ("a", "b")):
            path = self.deltas / f"delta_{pid}_{client}.bin"
            path.write_bytes(b"delta")
            paths[client] = str(path)
        return {"pool_id": pid, "chunk_idx": 7, "clients": list(paths), "deltas": paths,
                "target_steps": 500, "weight_step": weight_step, "hardware_sig": ("CUDA", 4),
                "power": power}

    def finish_behind_a_running_batch(self, *pools) -> list:
        """Complete pools while another aggregation holds the lock, so they only get queued."""
        self.agg.lock.acquire()
        threads = []
        for pool in pools:
            expected = len(self.queue) + 1
            t = threading.Thread(target=self.completion.complete, args=(pool,), daemon=True)
            t.start(); threads.append(t)
            deadline = time.time() + 5
            while len(self.queue) < expected and time.time() < deadline:
                time.sleep(0.005)
            assert len(self.queue) == expected
        return threads

    def stored(self, state: str) -> list:
        return [e["pool_id"] for e in self.orch.scheduling.load_aggregation_queue(state)]


@pytest.fixture
def boot(tmp_path):
    servers = []

    def _boot(**kw):
        servers.append(Server(tmp_path, **kw))
        return servers[-1]

    yield _boot
    for s in servers:
        s.orch.close()


def test_waiting_pools_are_applied_after_a_restart(boot):
    before = boot()
    before.finish_behind_a_running_batch(before.pool("p1"), before.pool("p2"), before.pool("p3"))

    after = boot()
    assert after.agg.restore() == 3
    after.agg.drain()

    assert after.applied == [["p1", "p2", "p3"]]
    assert after.queue == [] and after.agg.in_use == {}


def test_restored_entry_is_the_entry_that_was_queued(boot):
    before = boot()
    before.finish_behind_a_running_batch(before.pool("p1", weight_step=88))
    queued = before.queue[0]

    after = boot()
    after.agg.restore()

    restored = after.queue[0]
    assert restored["weight_step"] == 88 and restored["target_bs"] == 4
    assert [tuple(d) for d in restored.pop("deltas")] == [tuple(d) for d in queued["deltas"]]
    assert restored == {k: v for k, v in queued.items() if k != "deltas"}


def test_applied_pools_are_not_applied_again(boot):
    before = boot()
    before.completion.complete(before.pool("p1"))
    assert before.applied == [["p1"]]

    after = boot()
    assert after.agg.restore() == 0
    assert after.queue == []


def test_batch_cut_short_by_the_restart_is_not_applied_twice(boot, tmp_path):
    # The weights saved on shutdown may already hold part of the running batch.
    running, release = threading.Event(), threading.Event()

    def apply(batch):
        running.set()
        release.wait(5)

    before = boot(max_batch=2, apply=apply)
    threads = before.finish_behind_a_running_batch(
        before.pool("p1"), before.pool("p2"), before.pool("p3"))
    before.agg.lock.release()
    assert running.wait(5)
    try:
        after = boot()
        assert after.agg.restore() == 1
        assert [e["pool_id"] for e in after.queue] == ["p3"]
        assert after.stored("applying") == [], "the interrupted batch must not be kept for the next boot"
    finally:
        release.set()
        for t in threads:
            t.join(5)


def test_failed_batch_is_not_kept(boot):
    def apply(batch):
        raise RuntimeError("simulated aggregation failure")

    before = boot(apply=apply)
    before.completion.complete(before.pool("p1"))
    assert before.stored("queued") == [] and before.stored("applying") == []


def test_power_pools_share_an_id_and_are_both_kept(boot):
    before = boot()
    before.finish_behind_a_running_batch(before.pool("u1", power=True), before.pool("u2", power=True))

    after = boot()
    assert after.agg.restore() == 2
    assert [e["pool_id"] for e in after.queue] == ["power_solo", "power_solo"]
    assert after.queue[0]["deltas"] != after.queue[1]["deltas"]


def test_pool_whose_delta_is_gone_is_dropped(boot):
    before = boot()
    lost = before.pool("lost")
    before.finish_behind_a_running_batch(lost, before.pool("p2"))
    os.remove(lost["deltas"]["b"])

    after = boot()
    assert after.agg.restore() == 1
    assert [e["pool_id"] for e in after.queue] == ["p2"]
    assert after.stored("queued") == ["p2"]


def test_pool_trained_on_weights_newer_than_the_model_is_dropped(boot):
    # After an admin reset or a reload of an older checkpoint the queued deltas belong to another model.
    before = boot(step=100)
    before.finish_behind_a_running_batch(before.pool("old_run", weight_step=95))

    after = boot(step=0)
    assert after.agg.restore() == 0
    assert after.stored("queued") == []


def test_clearing_pending_deltas_at_boot_keeps_the_restored_ones(boot):
    before = boot()
    waiting = before.pool("p1")
    before.finish_behind_a_running_batch(waiting)
    orphan = before.deltas / "delta_orphan.bin"
    orphan.write_bytes(b"x")

    after = boot()
    after.agg.restore()
    ns = {"DELTA_TEMP_DIR": after.deltas, "AGG_QUEUE": after.agg}
    clear = next(n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == "_clear_pending_deltas")
    exec(compile(ast.Module([clear], []), "server.py", "exec"), ns)
    ns["_clear_pending_deltas"]()

    assert not orphan.exists()
    assert all(os.path.exists(p) for p in waiting["deltas"].values())


def test_without_the_orchestrator_the_queue_still_works(boot):
    server = boot()
    server.agg.scheduling = None
    server.completion.complete(server.pool("p1"))
    assert server.applied == [["p1"]]
    assert server.agg.restore() == 0


def test_boot_that_cannot_restore_the_round_still_applies_the_waiting_pools(boot):
    # Such a boot starts a new round and deletes every pending delta it does not know about.
    before = boot()
    before.finish_behind_a_running_batch(before.pool("p1"), before.pool("p2"))

    after = boot()
    startup = next(n for n in TREE.body if isinstance(n, ast.AsyncFunctionDef) and n.name == "startup")
    startup.decorator_list = []
    clear = next(n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == "_clear_pending_deltas")
    ns = {"os": os, "time": time, "threading": threading, "log": logging.getLogger("test_agg_queue"), "ORCH": after.orch,
          "DELTA_TEMP_DIR": after.deltas, "AGG_QUEUE": after.agg, "MODEL": after.agg.model,
          "CROWDGPT_AGG_MODE": "online",
          "ROUNDS": mock.Mock(restore=lambda: False, last_number=lambda: 7)}
    for name in {n.id for n in ast.walk(startup) if isinstance(n, ast.Name)}:
        if name not in ns and name != clear.name and not hasattr(builtins, name):
            ns[name] = mock.MagicMock(name=name)
    exec(compile(ast.Module([clear, startup], []), "server.py", "exec"), ns)
    asyncio.run(ns["startup"]())

    deadline = time.time() + 5
    while not after.applied and time.time() < deadline:
        time.sleep(0.01)
    assert after.applied == [["p1", "p2"]]
