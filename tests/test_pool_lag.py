"""Pool lag: how stale a pool's delta is when the aggregation applies it."""

import unittest
from unittest import mock

from crowdgpt_server.pools.lag import WINDOW, PoolLag
from crowdgpt_server.pools.state import PoolState
from pool_services import aggregation_queue, completion


def _apply(lag, step, dt, pools=()):
    """What apply_round_aggregation does for one successful update starting at `step`."""
    applied = {p["pool_id"] for p in pools}
    return lag.note(list(pools), applied, step, dt, now=1000.0)


class PoolLagHelpers(unittest.TestCase):
    def setUp(self):
        self.lag = PoolLag(max_stale_steps=64)

    def test_fresh_pool_has_no_lag(self):
        self.assertEqual(_apply(self.lag, 10, 0.3, [{"pool_id": "a", "base_step": 10}]), [(0, 0.0)])

    def test_lag_in_updates_and_outer_steps(self):
        for s in range(10, 15):
            _apply(self.lag, s, 0.3)
        (lag, outer), = _apply(self.lag, 15, 0.3, [{"pool_id": "a", "base_step": 10}])
        self.assertEqual(lag, 5)
        self.assertAlmostEqual(outer, 1.5)

    def test_outer_unknown_without_history(self):
        # After a restart the dt of the updates before it is gone; the update count is not.
        _apply(self.lag, 14, 0.3)
        self.assertEqual(_apply(self.lag, 15, 0.3, [{"pool_id": "a", "base_step": 10}]), [(5, None)])

    def test_reverted_steps_are_forgotten(self):
        for s in range(18, 21):
            _apply(self.lag, s, 0.5)
        # The update at 20 was reverted to the disk checkpoint at 18; 18 is applied again.
        _apply(self.lag, 18, 0.2)
        (lag, outer), = _apply(self.lag, 19, 0.3, [{"pool_id": "a", "base_step": 18}])
        self.assertEqual(lag, 1)
        self.assertAlmostEqual(outer, 0.2)

    def test_only_applied_pools_with_a_base_step_count(self):
        pools = [{"pool_id": "a", "base_step": 3}, {"pool_id": "b", "base_step": 3},
                 {"pool_id": "c"}, {"pool_id": "d", "base_step": 9}]
        out = self.lag.note(pools, {"a", "c", "d"}, 5, 1.0, now=0.0)
        # b was rejected, c has no base step (restored after a restart), d's base is newer.
        self.assertEqual(out, [(2, None)])
        self.assertEqual(len(self.lag.recent), 1)

    def test_window_is_bounded(self):
        window = WINDOW
        for s in range(window + 50):
            _apply(self.lag, s, 0.1, [{"pool_id": "a", "base_step": s}])
        self.assertEqual(len(self.lag.recent), window)

    def test_dt_history_is_bounded(self):
        for s in range(2000):
            _apply(self.lag, s, 0.1)
        self.assertLessEqual(len(self.lag.dt), 4 * 64 + 1)

    def test_summary(self):
        self.assertEqual(self.lag.summary(),
                         {"pools": 0, "maxAllowed": 64, "updates": None,
                          "outerSteps": None, "ageMinutes": None})
        recent = self.lag.recent
        for i in range(10):
            recent.append({"updates": i, "outer": i * 0.25, "ageS": 60.0 * (10 + i)})
        recent.append({"updates": 40, "outer": None, "ageS": None})
        s = self.lag.summary()
        self.assertEqual(s["pools"], 11)
        self.assertEqual(s["updates"], {"p50": 5, "p90": 9, "max": 40})
        self.assertEqual(s["outerSteps"], {"p50": 1.25, "p90": 2.25, "max": 2.25})
        self.assertEqual(s["ageMinutes"], {"p50": 15.0, "p90": 19.0, "max": 19.0})


class _Log:
    def __getattr__(self, name):
        return lambda *a, **k: None


class CompletePoolPassesBaseStep(unittest.TestCase):
    """PoolCompletion hands base_step and activated_at to the aggregation."""

    def _run(self, online, queue=None, **pool_extra):
        applied = []
        pools = PoolState()
        agg = aggregation_queue(pools, applied.extend)
        if queue is not None: agg.waiting = queue
        done = completion(pools, agg, lambda pool: [("/tmp/a.delta", 0.5), ("/tmp/b.delta", 0.5)], online=online,
                          merger=mock.Mock(merge=lambda pid, survivors: "/tmp/merged.delta"))
        pool = {"pool_id": "p1", "chunk_idx": 7, "clients": ["x", "y"], "hardware_sig": ("sig", 2),
                "target_steps": 500, "base_step": 1234, "activated_at": 99.5, **pool_extra}
        pools.by_id["p1"] = pool
        with mock.patch("crowdgpt_server.pools.completion.any_sparse", return_value=False):
            done.complete(pool)
        return applied if online else pools.ready

    def test_online(self):
        entry, = self._run(online=True)
        self.assertEqual((entry["base_step"], entry["activated_at"]), (1234, 99.5))

    def test_online_queue_gets_a_complete_entry(self):
        # Another pool's thread can take the entry as soon as it is queued.
        class Queue(list):
            seen = []
            def append(self, entry):
                self.seen.append(dict(entry)); super().append(entry)
        entry, = self._run(online=True, queue=Queue())
        queued, = Queue.seen
        self.assertEqual((queued["base_step"], queued["activated_at"]), (1234, 99.5))
        self.assertEqual(entry["base_step"], 1234)

    def test_uses_the_step_the_weights_came_from(self):
        for online in (True, False):
            entry, = self._run(online=online, weight_step=1230)
            self.assertEqual(entry["base_step"], 1230)

    def test_round_mode(self):
        entry, = self._run(online=False)
        self.assertEqual((entry["base_step"], entry["activated_at"]), (1234, 99.5))


if __name__ == "__main__":
    unittest.main()
