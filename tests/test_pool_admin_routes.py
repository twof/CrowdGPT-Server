"""The admin pool routes (clients, chunk state, dissolve a pool) on a bare app."""
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from crowdgpt_server.admin import pools as pool_admin
from crowdgpt_server.admin.dependencies import Coordinator
from crowdgpt_server.auth.store import UserStore
from crowdgpt_server.dataset.state import DatasetState
from crowdgpt_server.dependencies import Settings
from crowdgpt_server.geo.dependencies import LiveClients
from crowdgpt_server.model.state import ModelState
from crowdgpt_server.pools.state import PoolState

SECRET = "unit-test-admin-secret"


class PoolAdminTest(unittest.TestCase):
    def setUp(self):
        self.dir, now = Path(self.enterContext(tempfile.TemporaryDirectory())), time.time()
        self.delta = self.dir / "delta.bin"
        self.delta.write_bytes(b"x")
        self.pools = PoolState(
            by_id={"p1": {"pool_id": "p1", "status": "training", "clients": ["user:u1", "ip:b"], "chunk_idx": 4,
                          "created_at": now, "deltas": {"ip:b": str(self.delta)}},
                   "p2": {"pool_id": "p2", "status": "forming", "clients": ["ip:c"], "chunk_idx": 5,
                          "created_at": now, "deltas": {}}},
            by_client={"user:u1": "p1", "ip:b": "p2", "ip:c": "p2"}, ready=[{}])
        users = UserStore(self.dir / "users.json")
        users.db["users"]["u1"] = {"power": True}
        self.persist_removed = mock.Mock()
        app = FastAPI()
        app.state.admin_secret, app.state.users, app.state.pools = SECRET, users, self.pools
        app.state.model = ModelState(step=9)
        app.state.dataset = DatasetState(info={"totalChunks": 8, "validChunkIndices": [2, 7]})
        app.state.dataset.current_shard["assignedClients"] = ["user:u1"]
        app.state.live_clients = LiveClients(
            active={"user:u1": now, "ip:b": now - 5, "ip:old": now - 9999},
            hardware={"user:u1": {"gpu": "NVIDIA GeForce RTX 4090", "backend": "CUDA"}},
            round_state={"current_round": 7}, config={"IP_TIMEOUT_S": 900})
        app.state.settings = Settings(
            cross_check={k: k for k in ("ENABLED", "COHORT_SIZE", "MAX_OVERFLOW", "DISTANCE_THRESHOLD_RATIO",
                                        "TARGET_OPTIMIZER", "TARGET_LR", "TARGET_WARMUP_STEPS")},
            matchmaking={k: k for k in ("POOL_SIZE", "POOL_TIMEOUT_S", "BF16_SOLO_DISSOLVE_S", "FP32_SOLO_DISSOLVE_S")})
        app.state.coordinator = Coordinator(
            round_state={}, round_lock=threading.RLock(), persist_round_state=mock.Mock(), purge_user_work=mock.Mock(),
            persist_pool_removed=self.persist_removed, refresh_status=mock.Mock(), power_config={})
        app.include_router(pool_admin.router)
        self.app = app
        self.client = TestClient(app, headers={"X-Admin-Secret": SECRET})

    def test_the_router_guards_every_route(self):
        anonymous = TestClient(self.app)
        self.assertEqual(anonymous.get("/api/admin/clients").status_code, 403)
        self.assertEqual(anonymous.get("/api/chunk_state").status_code, 403)
        self.assertEqual(anonymous.post("/api/admin/dissolve_pool", params={"pool_id": "p1"}).status_code, 403)
        self.assertIn("p1", self.pools.by_id)

    def test_clients(self):
        out = self.client.get("/api/admin/clients").json()
        self.assertEqual((out["activeClients"], out["formingPools"], out["trainingPools"]), (2, 1, 1))
        first, second = out["clients"]   # most recent first, timed-out ones left out
        self.assertEqual((first["clientKey"], first["power"], first["pool"]["poolId"]), ("user:u1", True, "p1"))
        self.assertEqual((first["hardware"]["arch"], first["hardware"]["card"], first["hardware"]["force_fp32"]),
                         ("ada", "4090", False))
        self.assertEqual((second["clientKey"], second["power"], second["hardware"]["arch"]), ("ip:b", False, "unknown"))

    def test_chunk_state(self):
        out = self.client.get("/api/chunk_state").json()
        self.assertEqual((out["currentRound"], out["globalStep"], out["totalChunks"]), (7, 9, 8))
        self.assertEqual(out["validChunkRange"], [2, 7])
        self.assertEqual([p["poolId"] for p in out["matchmaking"]["activePools"]], ["p1", "p2"])
        self.assertEqual(out["matchmaking"]["readyPoolCount"], 1)
        self.assertEqual(list(out["clientHardware"]), ["user:u1"])

    def test_dissolve_pool(self):
        out = self.client.post("/api/admin/dissolve_pool", params={"pool_id": "p1"}).json()
        self.assertEqual(out, {"status": "dissolved", "pool_id": "p1", "clients_freed": ["user:u1"]})
        self.assertEqual(self.pools.by_client, {"ip:b": "p2", "ip:c": "p2"})   # ip:b had already moved to p2
        self.assertFalse(self.delta.exists())
        self.persist_removed.assert_called_once_with("p1")
        self.assertEqual(self.client.post("/api/admin/dissolve_pool", params={"pool_id": "p1"}).status_code, 404)
        self.assertEqual(self.client.post("/api/admin/dissolve_pool").status_code, 400)


if __name__ == "__main__":
    unittest.main()
