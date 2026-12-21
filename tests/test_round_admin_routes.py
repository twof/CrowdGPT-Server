"""The admin round routes (end the round, force a client update) on a bare app."""
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from crowdgpt_server.admin import rounds
from crowdgpt_server.admin.dependencies import Coordinator
from crowdgpt_server.client_version import ClientVersionGate
from crowdgpt_server.public_log import PublicLog

SECRET = "unit-test-admin-secret"


class RoundAdminTest(unittest.TestCase):
    def setUp(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.round_state, self.persist = {"current_round": 7}, mock.Mock()
        self.versions = ClientVersionGate(tmp / "min.json", "")
        app = FastAPI()
        app.state.admin_secret, app.state.client_versions, app.state.public_log = SECRET, self.versions, PublicLog(tmp)
        app.state.coordinator = Coordinator(
            round_state=self.round_state, round_lock=threading.RLock(), persist_pool_removed=mock.Mock(),
            persist_round_state=self.persist, purge_user_work=mock.Mock(), refresh_status=mock.Mock(), power_config={})
        app.include_router(rounds.router)
        self.app = app
        self.client = TestClient(app, headers={"X-Admin-Secret": SECRET})

    def test_the_router_guards_every_route(self):
        anonymous = TestClient(self.app)
        for method, name in (("POST", "force_round_end"), ("DELETE", "force_round_end"),
                             ("POST", "force_update"), ("GET", "force_update")):
            self.assertEqual(anonymous.request(method, f"/api/admin/{name}").status_code, 403, (method, name))
        self.assertEqual(self.round_state, {"current_round": 7})

    def test_schedule_and_cancel_the_end_of_the_round(self):
        out = self.client.post("/api/admin/force_round_end", params={"minutes": 5}).json()
        self.assertEqual((out["status"], out["round"]), ("scheduled", 7))
        self.assertAlmostEqual(self.round_state["force_end_at"], time.time() + 300, delta=5)
        self.assertEqual(self.client.delete("/api/admin/force_round_end").json()["status"], "cancelled")
        self.assertNotIn("force_end_at", self.round_state)
        self.assertEqual(self.client.delete("/api/admin/force_round_end").json()["status"], "no_pending_force_end")
        self.assertEqual(self.persist.call_count, 3)

    def test_schedule_errors(self):
        for minutes in (-1, 1441):
            self.assertEqual(self.client.post("/api/admin/force_round_end", params={"minutes": minutes}).status_code, 400)
        self.round_state["is_aggregating"] = True
        self.assertEqual(self.client.post("/api/admin/force_round_end").status_code, 409)
        self.assertNotIn("force_end_at", self.round_state)

    def test_force_update(self):
        out = self.client.post("/api/admin/force_update", params={"min_version": "4.30"}).json()
        self.assertEqual((out["minClientVersion"], out["roundEnd"]), ("4.30", "scheduled_now"))
        self.assertIn("force_end_at", self.round_state)
        self.assertEqual(self.client.get("/api/admin/force_update").json(),
                         {"minClientVersion": "4.30", "blockUnversioned": True})
        self.assertEqual(self.versions.minimum, "4.30")

    def test_force_update_options(self):
        self.assertEqual(self.client.post("/api/admin/force_update", params={"min_version": "x"}).status_code, 400)
        out = self.client.post("/api/admin/force_update", params={"end_round": False}).json()
        self.assertEqual((out["minClientVersion"], out["roundEnd"]), (None, "skipped"))
        self.assertNotIn("force_end_at", self.round_state)
        self.round_state["is_aggregating"] = True
        self.assertEqual(self.client.post("/api/admin/force_update").json()["roundEnd"], "already_ending")


if __name__ == "__main__":
    unittest.main()
