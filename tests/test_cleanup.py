"""The cleanup pass: which files and entries are old enough to go, and that nothing in use does. And the admin's disk report."""
import os
import time
from unittest import mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from crowdgpt_server import bans
from crowdgpt_server.admin import disk as disk_route
from crowdgpt_server.geo.dependencies import LiveClients
from crowdgpt_server.pools.state import PoolState
from crowdgpt_server.storage.cleanup import Cleanup
from crowdgpt_server.storage.usage import DiskUsage, dir_size
from pool_services import aggregation_queue, completion

HOUR = 3600


class Rig:
    def __init__(self, tmp):
        self.now, self.free = time.time(), 1 << 40
        self.deltas, self.work = tmp / "deltas", tmp / "work"
        self.deltas.mkdir(); self.work.mkdir()
        self.pools = PoolState()
        self.queue = aggregation_queue(self.pools, None)
        self.round_state = {"is_aggregating": False, "current_round": 9}
        self.live = LiveClients(active={}, hardware={}, round_state=self.round_state, config={"IP_TIMEOUT_S": 900})
        self.db = {"tasks": {}, "shardMeta": {}, "pendingSubmissions": {}}
        self.tickets, self.task_tickets, self.stamps, self.counts = {}, {}, {}, {}
        self.uploads = mock.Mock(by_id={}, lock=self.pools.lock)
        self.lifecycle, self.snapshots = mock.Mock(), mock.Mock(sweep=mock.Mock(return_value=0))
        self.usage = DiskUsage(tmp, checkpoints=tmp, deltas=self.deltas, uploads=self.uploads, upload_dir=tmp / "uploads", work=self.work, pools=self.pools,
                               limits={"MAX_OPEN_UPLOADS": 3, "MIN_FREE_DISK_UPLOAD_BYTES": 1 << 30, "MIN_FREE_DISK_TASK_BYTES": 2 << 30}, max_checkpoints=1)
        self.cleanup = Cleanup(
            deltas=self.deltas, work=self.work, usage=self.usage, free_disk=lambda: self.free, pools=self.pools, queue=self.queue, live=self.live,
            waiting=mock.Mock(), uploads=self.uploads, snapshots=self.snapshots, streams=mock.Mock(), lifecycle=self.lifecycle, auth_limits=mock.Mock(),
            db=self.db, tickets=self.tickets, tickets_by_task=self.task_tickets, round_state=self.round_state, last_seen=[self.stamps], per_round=[self.counts],
            config={"IP_TIMEOUT_S": 900, "SHARD_TIMEOUT_S": 1800, "CLEANUP_INTERVAL_S": 0}, trim_heap=lambda: 0.0)

    def file(self, name, hours, where=None):
        path = (where or self.deltas) / name
        path.write_bytes(b"x"); os.utime(path, (self.now - hours * HOUR,) * 2)
        return path


@pytest.fixture
def rig(tmp_path): return Rig(tmp_path)


def test_a_delta_nothing_refers_to_goes_after_half_an_hour(rig):
    fresh, orphan, in_pool, ready = (rig.file(f"delta_{n}.bin", h) for n, h in (("fresh", .4), ("orphan", .75), ("pool", .75), ("ready", .75)))
    rig.pools.by_id["p"] = {"deltas": {"a": str(in_pool)}}; rig.pools.ready.append({"deltas": [(str(ready), 1.0)]})
    rig.cleanup.tick()
    assert [f.exists() for f in (fresh, orphan, in_pool, ready)] == [True, False, True, True]


def test_after_five_hours_only_a_queued_delta_stays(rig):
    queued, in_pool = rig.file("delta_queued.bin", 6), rig.file("delta_pool.bin", 6)
    rig.pools.by_id["p"] = {"deltas": {"a": str(in_pool)}}
    entry = {"deltas": [(str(queued), 1.0)]}
    rig.queue.protect([entry]); rig.cleanup.tick()
    assert queued.exists() and not in_pool.exists()
    rig.queue.release([entry]); rig.cleanup.tick()
    assert not queued.exists()


def test_a_merged_file_goes_after_a_day_unless_queued(rig):
    old, queued, young, work, new_work = (rig.file("merged_old.bin", 30), rig.file("merged_queued.bin", 30), rig.file("tmp_young.bin", 20),
                                          rig.file("w", 4, rig.work), rig.file("w2", 2, rig.work))
    rig.queue.protect([{"deltas": [(str(queued), 1.0)]}])
    rig.round_state["is_aggregating"] = True
    rig.cleanup.tick()
    assert old.exists() and work.exists()       # the aggregation's own list of files is not visible here
    rig.round_state["is_aggregating"] = False
    rig.cleanup.tick()
    assert [f.exists() for f in (old, queued, young, work, new_work)] == [False, True, True, False, True]


def test_a_file_that_vanishes_during_the_scan_is_skipped(rig, monkeypatch):
    gone = mock.Mock(stat=mock.Mock(side_effect=FileNotFoundError))
    rig.cleanup.deltas = mock.Mock(glob=lambda pattern: [gone])
    rig.cleanup.tick()
    gone.unlink.assert_not_called()


def test_old_entries_are_forgotten(rig):
    now, ms = rig.now, rig.now * 1000
    rig.live.active.update(new=now, old=now - 901)
    rig.live.hardware.update(new={"last_seen": now}, old={"last_seen": now - 25 * HOUR})
    rig.stamps.update(new=now, old=now - 25 * HOUR)
    rig.db["tasks"].update(new={"createdAt": ms}, old={"createdAt": ms - 73 * HOUR * 1000})
    rig.tickets.update(new={"createdAt": now}, old={"createdAt": now - 73 * HOUR})
    rig.counts.update({("a", 7): 1, ("a", 6): 1})
    rig.db["shardMeta"].update(new={"createdAt": ms}, old={"createdAt": 0}); rig.db["pendingSubmissions"].update(new=1, old=1)
    rig.cleanup.tick()
    for entries in (rig.live.active, rig.live.hardware, rig.stamps, rig.db["tasks"], rig.tickets, rig.db["shardMeta"], rig.db["pendingSubmissions"]):
        assert list(entries) == ["new"]
    assert list(rig.counts) == [("a", 7)]


def test_bans_expire_and_one_failure_does_not_stop_the_rest(rig, monkeypatch):
    monkeypatch.setitem(bans.banned_client_keys, "ip:over", rig.now - 1); monkeypatch.setitem(bans.banned_client_keys, "ip:still", rig.now + HOUR)
    rig.snapshots.sweep.side_effect = OSError
    rig.cleanup.usage = mock.Mock(report=mock.Mock(side_effect=OSError)); rig.free = 0
    rig.cleanup.tick()
    assert "ip:over" not in bans.banned_client_keys and "ip:still" in bans.banned_client_keys
    rig.uploads.expire.assert_called_once(); rig.lifecycle.tick.assert_called_once()


def test_a_full_disk_is_reported_every_ten_minutes(rig, caplog):
    rig.free = 1 << 30
    rig.cleanup.tick(); rig.cleanup.tick()
    assert caplog.text.count("LOW DISK") == 1


def test_the_loop_keeps_running_after_a_failed_pass(rig, caplog):
    rig.cleanup.tick = mock.Mock(side_effect=[KeyError("raced"), SystemExit])
    with pytest.raises(SystemExit): rig.cleanup.run_forever()
    assert "cleanup loop error" in caplog.text


def test_the_disk_report(rig, tmp_path):
    big = rig.deltas / "big"; big.write_bytes(b"x" * (30 << 20)); os.link(big, rig.deltas / "same")
    assert dir_size(rig.deltas) == 30 << 20 and dir_size(tmp_path / "missing") == 0      # a hard link takes no space
    rig.pools.by_id["p"] = {"deltas": {"a": "1", "b": "2"}}
    app = FastAPI(); app.state.admin_secret, app.state.disk_usage = "s", rig.usage
    app.include_router(disk_route.router); client = TestClient(app)
    assert client.get("/api/admin/disk").status_code == 403
    out = client.get("/api/admin/disk", headers={"X-Admin-Secret": "s"}).json()
    assert (out["pending_deltasGB"], out["checkpointsGB"], out["deltasInPools"], out["openUploads"], out["limits"]["minFreeTaskGB"]) == (0.03, 0.0, 2, 0, 2.0)


def test_a_cleanup_while_a_finished_pool_waits_keeps_its_deltas(rig):
    first, second = rig.file("delta_first.bin", 1), rig.file("delta_second.bin", 0)
    pool = {"pool_id": "p", "clients": ["a", "b"], "chunk_idx": 1, "target_steps": 500, "hardware_sig": ("CUDA", 2),
            "deltas": {"a": str(first), "b": str(second)}}
    rig.pools.by_id["p"] = pool
    seen = []

    def apply(_entries):
        seen.append(("p" in rig.pools.by_id, first.exists()))
        raise RuntimeError("aggregation failed")

    rig.cleanup.queue = aggregation_queue(rig.pools, apply, wait_idle=rig.cleanup.tick)
    completion(rig.pools, rig.cleanup.queue, lambda _pool: [(str(first), .5), (str(second), .5)]).complete(pool)
    assert seen == [(False, True)]          # out of the live pools, its delta still there
    assert rig.cleanup.queue.in_use == {}   # released although the aggregation failed


def test_a_delta_queued_twice_is_in_use_until_both_are_released(rig):
    entry = {"deltas": [("delta_a.bin", 1.0)]}
    rig.queue.protect([entry]); rig.queue.protect([entry]); rig.queue.release([entry])
    assert rig.queue.in_use == {"delta_a.bin": 1}
    rig.queue.release([entry])
    assert rig.queue.in_use == {}
