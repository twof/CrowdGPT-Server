"""The online queue merges pools that finish together, and some server defaults."""

import threading
import time
import unittest

from crowdgpt_server.pools.state import PoolState
from pool_services import aggregation_queue, completion
from server_source import SERVER_PY
SOURCE = SERVER_PY.read_text(encoding="utf-8")


try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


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

class DefaultsTest(unittest.TestCase):
    def test_defaults(self):
        self.assertIn('1536 * 1024 * 1024', SOURCE)
        self.assertIn("CROWDGPT_OUTER_MOMENTUM = 0.5", SOURCE)
        self.assertIn("CROWDGPT_WTE_OUTER_MOMENTUM = 0.0", SOURCE)
        self.assertIn('os.getenv("CROWDGPT_SPARSE_FRAC", "0.0625")', SOURCE)


if __name__ == "__main__":
    unittest.main()
