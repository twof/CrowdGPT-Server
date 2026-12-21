"""The public status routes (/health, /api/stats, /api/model_info) on a bare app."""
import inspect
import tempfile
import time
import unittest
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from crowdgpt_server.auth.store import UserStore
from crowdgpt_server.dataset.state import DatasetState
from crowdgpt_server.dependencies import Settings
from crowdgpt_server.geo.dependencies import LiveClients
from crowdgpt_server.model.dependencies import Hub, ModelSpec
from crowdgpt_server.model.norm import WeightNorm
from crowdgpt_server.model.publication import PublicationState
from crowdgpt_server.model.state import ModelState
from crowdgpt_server.model.stats import RunStats
from crowdgpt_server.pools.lag import PoolLag
from crowdgpt_server.pools.state import PoolState
from crowdgpt_server.pools.times import PoolTimes
from crowdgpt_server.status import router as status
from crowdgpt_server.status.dependencies import ServerInfo


class AnyKey(dict):
    """Settings whose every value is its own name."""
    def __missing__(self, key):
        return key


class StatusRoutesTest(unittest.TestCase):
    def setUp(self):
        tmp, now = Path(self.enterContext(tempfile.TemporaryDirectory())), time.time()
        users = UserStore(tmp / "users.json")
        users.db["users"]["u1"] = {"uuid": "u1", "username": "alice", "stats": {"totalTokens": 25}}
        users.add_session("token", "u1")
        self.round_state = {"current_round": 7, "is_aggregating": True}
        self.app = FastAPI()
        state = self.app.state
        state.users, state.settings = users, Settings(cross_check=AnyKey(), matchmaking=AnyKey())
        state.server_info = ServerInfo(version="9.9", started_at=now - 60)
        state.model, state.weight_norm = ModelState(step=9), WeightNorm()
        state.model_spec = ModelSpec(version="v1.6", config={"architecture": "SotaGPT"}, size=16,
                                     engram_size=4, engram_dim=2)
        state.published = PublicationState(revision="abc", step=8)
        state.hub = Hub(repo_id="org/model", enabled=True, upload_interval_hours=2, direct_downloads=lambda: True)
        state.dataset = DatasetState(info={"totalChunks": 8, "validChunkIndices": []})
        state.run_stats = RunStats(totals={"totalTokens": 100, "totalSteps": 3, "lastLoss": 2.0,
                                           "lossHistory": [4.0, 3.0, 2.0]})
        state.live_clients = LiveClients(
            active={"user:u1": now, "ip:old": now - 9999}, hardware={"user:u1": {"gpu": "AMD Radeon RX 7900 XTX"}},
            round_state=self.round_state, config={"IP_TIMEOUT_S": 900})
        state.pools = PoolState(by_id={"p": {"pool_id": "p", "status": "training", "clients": ["user:u1"],
                                             "hardware_sig": ("DIRECTML", 2, "fp32", "adamw", "rocm")}}, ready=[{}])
        state.pool_lag, state.pool_times = PoolLag(64), PoolTimes(900)
        self.app.include_router(status.router)
        self.client = TestClient(self.app)

    def test_health(self):
        body = self.client.get("/health").json()
        self.assertGreaterEqual(body.pop("uptimeSeconds"), 60)
        self.assertEqual(body, {"status": "ok", "version": "9.9", "round": 7, "aggregating": True, "modelSize": 16})

    def test_health_never_waits_for_a_worker_thread(self):
        # FastAPI runs plain `def` handlers and providers on the thread pool, which a round can fill.
        route = next(r for r in status.router.routes if r.path == "/health")
        calls = [route.endpoint] + [d.call for d in route.dependant.dependencies]
        self.assertEqual([c.__name__ for c in calls if not inspect.iscoroutinefunction(c)], [])

    def test_stats(self):
        out = self.client.get("/api/stats").json()
        self.assertEqual((out["serverVersion"], out["modelVersion"], out["globalStep"]), ("9.9", "v1.6", 9))
        self.assertEqual((out["totalUsers"], out["activeNow"], out["totalContributions"]), (1, 1, 0))
        self.assertEqual((out["trainingLossChange"], out["avgLoss"]), (-50.0, 3.0))
        self.assertEqual(out["matchmaking"]["trainingPools"], 1)
        self.assertEqual(out["matchmaking"]["readyPools"], 1)
        self.assertEqual(out["matchmaking"]["poolBreakdown"]["DIRECTML-fp32-rdna3"]["training"], 1)
        self.assertEqual((out["poolLag"]["pools"], out["matchmaking"]["poolTimes"]["pools"]), (0, 0))
        self.assertEqual(out["huggingface"], {"repoId": "org/model", "enabled": True, "uploadIntervalHours": 2,
                                              "revision": "abc", "revisionStep": 8, "directDownloads": True})

    def test_your_contribution_needs_a_session(self):
        self.assertEqual(self.client.get("/api/stats").json()["yourContribution"], 0.0)
        signed_in = self.client.get("/api/stats", headers={"Authorization": "Bearer token"}).json()
        self.assertEqual(signed_in["yourContribution"], 25.0)

    def test_model_info(self):
        out = self.client.get("/api/model_info").json()
        self.assertEqual((out["architecture"], out["parameters"], out["engramParams"], out["engramDim"]),
                         ("SotaGPT", 16, 4, 2))
        self.assertEqual((out["globalStep"], out["currentRound"]), (9, 7))
        self.assertTrue(out["huggingface"]["directDownloads"])


if __name__ == "__main__":
    unittest.main()
