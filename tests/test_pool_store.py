"""Pool changes written to the orchestrator's database, read back as a restart would."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from crowdgpt_server.orchestrator.scheduling import SchedulingService
from crowdgpt_server.orchestrator.state import StateStore
from crowdgpt_server.pools.store import PoolStore

POOL = {"pool_id": "p1", "clients": ["a", "b"], "hardware_sig": ("CUDA", 2), "status": "forming", "created_at": 5.0}


class PoolStoreTest(unittest.TestCase):
    def setUp(self):
        db = StateStore(Path(self.enterContext(tempfile.TemporaryDirectory())) / "state.sqlite3")
        self.addCleanup(db.close)
        self.scheduling = SchedulingService(db)
        self.scheduling.save_round(7)
        self.store = PoolStore(self.scheduling, {"current_round": 7})

    def saved(self):
        return self.scheduling.get_pool("p1")

    def test_a_new_pool_is_saved_in_the_current_round(self):
        self.store.created(POOL)
        self.assertEqual((self.saved().round, self.saved().status, list(self.saved().clients)), (7, "forming", ["a", "b"]))

    def test_joining_and_leaving(self):
        self.store.created({**POOL, "clients": ["a"]})
        self.store.joined(POOL, "b")
        self.assertEqual(list(self.saved().clients), ["a", "b"])
        self.store.left("p1", "a")
        self.assertEqual(list(self.saved().clients), ["b"])

    def test_activation_and_status(self):
        self.store.created(POOL)
        self.store.activated({**POOL, "status": "training", "chunk_idx": 4, "task_id": "t1", "target_steps": 500, "base_step": 9})
        self.assertEqual((self.saved().status, self.saved().chunk_idx, self.saved().target_steps), ("training", 4, 500))
        self.store.weight_step({**POOL, "weight_step": 8})
        self.assertEqual(self.saved().weight_step, 8)
        self.store.status(POOL, "completing")
        self.assertEqual(self.saved().status, "completing")

    def test_removal(self):
        self.store.created(POOL)
        self.store.removed("p1")
        self.assertIsNone(self.saved())

    def test_nothing_happens_without_an_orchestrator(self):
        store = PoolStore(None, {"current_round": 7})
        store.created(POOL); store.joined(POOL, "b"); store.left("p1", "b"); store.activated(POOL)
        store.weight_step({**POOL, "weight_step": 1}); store.status(POOL); store.removed("p1")

    def test_a_failing_database_is_logged_not_raised(self):
        broken = mock.Mock()
        broken.remove_pool.side_effect = OSError("disk full")
        with self.assertLogs("crowdgpt_server.pools.store", level="WARNING") as logs:
            PoolStore(broken, {}).removed("p1")
        self.assertIn("disk full", logs.output[0])


if __name__ == "__main__":
    unittest.main()
