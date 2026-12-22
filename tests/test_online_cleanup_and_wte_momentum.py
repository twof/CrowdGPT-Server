"""Regression tests for:
1. Online/round aggregation in-flight delta protection against `_cleanup_tick` / `_sweep_orphans`
   (prevents 60s cleanup from unlinking >30-min-old Peer-1 deltas while queued for the aggregation).
2. The `CROWDGPT_SPARSE_FRAC` default (`0.0625`); outer momentum is in test_outer_momentum.py.
"""

import ast
import logging
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Optional

from crowdgpt_server.pools.waiting import WaitingClients
from crowdgpt_server.pools.state import PoolState
from pool_services import aggregation_queue, completion
from server_source import SERVER_PY
SOURCE = SERVER_PY.read_text(encoding="utf-8")
TREE = ast.parse(SOURCE, filename=str(SERVER_PY))


try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def _load_server_funcs(names, ns):
    body = []
    for node in TREE.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names:
            node.decorator_list = []
            body.append(node)
    found = {n.name for n in body}
    missing = set(names) - found
    if missing:
        raise AssertionError(f"Missing functions in server.py: {sorted(missing)}")
    exec(compile(ast.Module(body=body, type_ignores=[]), str(SERVER_PY), "exec"), ns)
    return ns


class InflightDeltaCleanupProtectionTests(unittest.TestCase):
    def _make_cleanup_ns(self, tmpdir: Path):
        log = logging.getLogger("test_inflight_cleanup")
        log.addHandler(logging.NullHandler())
        delta_dir = tmpdir / "pending_deltas"
        delta_dir.mkdir(exist_ok=True)
        work_tmp = tmpdir / "work_tmp"
        work_tmp.mkdir(exist_ok=True)
        ns = {
            "os": os, "gc": SimpleNamespace(collect=lambda: 0), "time": time,
            "threading": threading, "Path": Path, "Dict": Dict, "Optional": Optional,
            "log": log,
            "DELTA_TEMP_DIR": delta_dir,
            "WORK_TMP": work_tmp,
            "pool_lock": threading.Lock(),
            "shard_lock": threading.RLock(),
            "pools": {},
            "ready_pools": [],
            "AGG_QUEUE": aggregation_queue(PoolState(), None),
            "round_state": {"is_aggregating": False},
            "AUTH_LIMITS": SimpleNamespace(prune=lambda now: None),
            "active_clients": {}, "WAITING": WaitingClients(),
            "client_hardware": {}, "client_last_submit": {},
            "expire_bans": lambda now: None,
            "db": {"tasks": {}, "shardMeta": {}, "pendingSubmissions": {}},
            "FL_CONFIG": {"IP_TIMEOUT_S": 900, "SHARD_TIMEOUT_S": 1800},
            "HARDEN": {"MIN_FREE_DISK_TASK_BYTES": 1},
            "_last_disk_warn": {"t": 0.0},
            "UPLOADS": SimpleNamespace(expire=lambda: None),
            "LIFECYCLE": SimpleNamespace(tick=lambda: None),
            "_free_disk_bytes": lambda: 10**12,
            "_disk_report": lambda: "ok",
            "SNAPSHOTS": SimpleNamespace(sweep=lambda now: 0), "STREAMS": SimpleNamespace(forget_absent=lambda active: None),
            "_trim_heap": lambda: 0.0,
        }
        return _load_server_funcs(
            ("_sweep_orphans", "_cleanup_tick"),
            ns,
        )

    def test_cleanup_tick_preserves_old_inflight_delta_and_deletes_orphan(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns = self._make_cleanup_ns(Path(tmp))
            ddir = ns["DELTA_TEMP_DIR"]
            pinned = ddir / "delta_peer1_old.bin"
            orphan = ddir / "delta_orphan_old.bin"
            pinned.write_bytes(b"pinned")
            orphan.write_bytes(b"orphan")
            old_ts = time.time() - 2700  # 45 minutes old (> 1800s cutoff)
            os.utime(pinned, (old_ts, old_ts))
            os.utime(orphan, (old_ts, old_ts))

            entry = {"pool_id": "p1", "deltas": [(str(pinned), 0.5)]}
            with ns["pool_lock"]:
                ns["AGG_QUEUE"].protect([entry])

            ns["_cleanup_tick"]()
            self.assertTrue(pinned.exists(), "in-flight delta must survive _cleanup_tick")
            self.assertFalse(orphan.exists(), "unreferenced >30m orphan must be cleaned up")

            with ns["pool_lock"]:
                ns["AGG_QUEUE"].release([entry])
            self.assertEqual(ns["AGG_QUEUE"].in_use, {})

            ns["_cleanup_tick"]()
            self.assertFalse(pinned.exists(), "released >30m delta should be cleaned up")

    def test_cleanup_tick_keeps_a_queued_delta_past_the_five_hour_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns = self._make_cleanup_ns(Path(tmp))
            queued = ns["DELTA_TEMP_DIR"] / "delta_queued.bin"
            orphan = ns["DELTA_TEMP_DIR"] / "delta_orphan.bin"
            six_hours_ago = time.time() - 6 * 3600
            for f in (queued, orphan):
                f.write_bytes(b"x")
                os.utime(f, (six_hours_ago, six_hours_ago))
            ns["AGG_QUEUE"].protect([{"deltas": [(str(queued), 1.0)]}])
            ns["_cleanup_tick"]()
            self.assertTrue(queued.exists())
            self.assertFalse(orphan.exists())

    def test_protect_release_refcounts_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns = self._make_cleanup_ns(Path(tmp))
            e = {"deltas": [("/tmp/delta_a.bin", 1.0)]}
            ns["AGG_QUEUE"].protect([e])
            ns["AGG_QUEUE"].protect([e])
            self.assertEqual(ns["AGG_QUEUE"].in_use["/tmp/delta_a.bin"], 2)
            ns["AGG_QUEUE"].release([e])
            self.assertEqual(ns["AGG_QUEUE"].in_use["/tmp/delta_a.bin"], 1)
            ns["AGG_QUEUE"].release([e])
            self.assertNotIn("/tmp/delta_a.bin", ns["AGG_QUEUE"].in_use)

    def test_sweep_orphans_preserves_inflight_merged_delta(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns = self._make_cleanup_ns(Path(tmp))
            m = ns["DELTA_TEMP_DIR"] / "merged_pool1_123.bin"
            m.write_bytes(b"merged")
            old_ts = time.time() - 30 * 3600  # 30 hours old (> 24h cutoff)
            os.utime(m, (old_ts, old_ts))
            ns["AGG_QUEUE"].protect([{"deltas": [(str(m), 1.0)]}])
            ns["_sweep_orphans"]()
            self.assertTrue(m.exists())
            ns["AGG_QUEUE"].release([{"deltas": [(str(m), 1.0)]}])
            ns["_sweep_orphans"]()
            self.assertFalse(m.exists())

    def test_completing_a_pool_pins_before_pop_and_releases_on_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns = self._make_cleanup_ns(Path(tmp))
            ddir = ns["DELTA_TEMP_DIR"]
            p1 = ddir / "delta_peer1_old.bin"
            p2 = ddir / "delta_peer2_new.bin"
            p1.write_bytes(b"p1")
            p2.write_bytes(b"p2")
            old_ts = time.time() - 3600  # 60 minutes old
            os.utime(p1, (old_ts, old_ts))

            pool = {
                "pool_id": "pool_race",
                "clients": ["c1", "c2"],
                "chunk_idx": 1,
                "target_steps": 500,
                "hardware_sig": ("CUDA", 2),
                "deltas": {"c1": str(p1), "c2": str(p2)},
            }
            pools = PoolState(by_id=ns["pools"], ready=ns["ready_pools"], lock=ns["pool_lock"])
            pools.by_id["pool_race"] = pool

            seen_p1_alive = []
            def _fake_apply(entries):
                # Pool has already been popped from `pools`, AND `_cleanup_tick` just ran!
                self.assertNotIn("pool_race", pools.by_id)
                seen_p1_alive.append(p1.exists())
                raise RuntimeError("simulated agg failure")

            # simulate 60s sweep mid-wait!
            queue = ns["AGG_QUEUE"] = aggregation_queue(pools, _fake_apply, wait_idle=lambda: ns["_cleanup_tick"]())
            completion(pools, queue, lambda _p: [(str(p1), 0.5), (str(p2), 0.5)]).complete(pool)

            self.assertEqual(seen_p1_alive, [True], "Peer 1 >30m delta must not be deleted while queued")
            self.assertEqual(queue.in_use, {}, "in-flight pin must release even on exception")


class HfDefaultsTests(unittest.TestCase):
    def test_server_defaults_prevent_outbound_bleed(self):
        self.assertIn('_env_int("CROWDGPT_HF_STALE_STEPS", 128)', SOURCE)
        self.assertIn('_env_float("CROWDGPT_HF_FP32_UPLOAD_HOURS", 24.0)', SOURCE)
        self.assertIn('_env_float("CROWDGPT_WEIGHT_EMA_UPLOAD_HOURS", 6.0)', SOURCE)
        self.assertIn('CROWDGPT_BLOCK_COORDINATOR_WEIGHT_STREAMS', SOURCE)


@unittest.skipUnless(HAS_TORCH, "needs torch")
class OnlineThroughputAndStalenessTests(unittest.TestCase):
    def test_online_queue_coalesces_concurrent_pools_into_bounded_batches(self):
        applied_batches = []
        pools = PoolState()

        def _fake_apply(batch):
            applied_batches.append([e["pool_id"] for e in batch])

        queue = aggregation_queue(pools, _fake_apply, max_batch=2)
        done = completion(pools, queue, lambda p: [(list(p["deltas"].values())[0], 1.0)])
        # Hold the lock so 3 pools finish concurrently and queue up before draining
        queue.lock.acquire()
        threads = []
        for idx in range(3):
            pid = f"p_{idx}"
            pool = {
                "pool_id": pid, "chunk_idx": idx, "clients": ["a", "b"],
                "deltas": {"a": f"/tmp/d_{idx}.bin"}, "target_steps": 100,
                "weight_step": 3050, "base_step": 3060,
            }
            pools.by_id[pid] = pool
            t = threading.Thread(target=done.complete, args=(pool,))
            t.start()
            threads.append(t)
        deadline = time.time() + 5.0
        while len(queue.waiting) < 3 and time.time() < deadline:
            time.sleep(0.01)
        self.assertEqual(len(queue.waiting), 3)
        self.assertEqual(len(queue.in_use), 3)
        queue.lock.release()
        for t in threads:
            t.join(timeout=5.0)
        # max_batch=2 -> drained as [2 pools] + [1 pool] instead of 3 serial calls!
        self.assertEqual(sorted(len(b) for b in applied_batches), [1, 2])
        self.assertEqual(sorted(pid for b in applied_batches for pid in b), ["p_0", "p_1", "p_2"])
        self.assertEqual(queue.waiting, [])
        self.assertEqual(queue.in_use, {})

    def test_promote_ema_endpoint_wired(self):
        self.assertIn('@app.post("/api/admin/promote_ema", dependencies=[Depends(require_admin)])', SOURCE)
        self.assertIn("elif UPLOADER.due(time.time()):", SOURCE)


class DefaultsTest(unittest.TestCase):
    def test_defaults(self):
        self.assertIn('1536 * 1024 * 1024', SOURCE)
        self.assertIn("CROWDGPT_OUTER_MOMENTUM = 0.5", SOURCE)
        self.assertIn("CROWDGPT_WTE_OUTER_MOMENTUM = 0.0", SOURCE)
        self.assertIn('os.getenv("CROWDGPT_SPARSE_FRAC", "0.0625")', SOURCE)


if __name__ == "__main__":
    unittest.main()
