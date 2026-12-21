"""The admin account routes (stats, flags, power users, reset links) on a bare app."""
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from crowdgpt_server import bans
from crowdgpt_server.admin import accounts
from crowdgpt_server.admin.dependencies import Coordinator
from crowdgpt_server.auth import service
from crowdgpt_server.auth.store import UserStore
from crowdgpt_server.password_recovery import RESET_PATH

SECRET = "unit-test-admin-secret"


class AccountAdminTest(unittest.TestCase):
    def setUp(self):
        for d in (bans.banned_users, bans.byzantine_flag_counts):
            self.enterContext(mock.patch.dict(d, clear=True))
        self.users = UserStore(Path(self.enterContext(tempfile.TemporaryDirectory())) / "users.json")
        self.users.db["users"] = {
            uid: {"uuid": uid, "username": name, "username_lower": name.lower(), "email": f"{name.lower()}@example.com",
                  "stats": {"byzantine_flags": 2, "totalTokens": 5}}
            for uid, name in (("u1", "Alice"), ("u2", "Bob"))}
        self.refresh = mock.Mock()
        app = FastAPI()
        app.state.admin_secret, app.state.users, app.state.public_url = SECRET, self.users, "https://node.example.test"
        app.state.coordinator = Coordinator(
            round_state={}, round_lock=threading.RLock(), persist_pool_removed=mock.Mock(),
            persist_round_state=mock.Mock(), purge_user_work=mock.Mock(), refresh_status=self.refresh,
            power_config={"SOLO_WEIGHT": 0.5, "SOLO_ENABLED": True, "JOIN_ANY_POOL": False})
        app.include_router(accounts.router)
        self.app = app
        self.client = TestClient(app, headers={"X-Admin-Secret": SECRET})

    def post(self, name, **params):
        return self.client.post(f"/api/admin/{name}", params=params)

    def flags(self):
        return [u["stats"]["byzantine_flags"] for u in self.users.db["users"].values()]

    def test_the_router_guards_every_route(self):
        anonymous = TestClient(self.app)
        for name in ("clear_byzantine_flags", "set_user_stats", "password_reset", "power_user"):
            self.assertEqual(anonymous.post(f"/api/admin/{name}").status_code, 403, name)
        self.assertEqual(anonymous.get("/api/admin/power_users").status_code, 403)
        self.assertEqual(self.flags(), [2, 2])

    def test_clear_flags(self):
        bans.byzantine_flag_counts["x"] = 3
        self.assertEqual(self.post("clear_byzantine_flags", client_key="user:u1:dev:d").json()["status"], "cleared")
        self.assertEqual((self.flags(), bans.byzantine_flag_counts), ([0, 2], {"x": 3}))
        self.assertEqual(self.post("clear_byzantine_flags", client_key="ip:1.2.3.4").status_code, 404)
        self.assertEqual(self.post("clear_byzantine_flags").json(), {"status": "all_cleared"})
        self.assertEqual((self.flags(), bans.byzantine_flag_counts), ([0, 0], {}))
        self.assertEqual(self.refresh.call_count, 2)

    def test_set_user_stats(self):
        out = self.post("set_user_stats", user_id="u1", contributions=4, byzantine_flags=-3).json()
        self.assertEqual(out["stats"], {"contributions": 4, "byzantine_flags": 0, "totalTokens": 5, "totalSteps": 0})
        self.assertEqual(self.post("set_user_stats").status_code, 400)
        self.assertEqual(self.post("set_user_stats", user_id="nobody").status_code, 404)

    def test_a_failed_status_refresh_does_not_fail_the_change(self):
        self.refresh.side_effect = OSError("disk full")
        with self.assertLogs("crowdgpt_server.admin.accounts", level="ERROR"):
            self.assertEqual(self.post("set_user_stats", user_id="u1", contributions=4).status_code, 200)

    def test_power_users(self):
        self.assertEqual(self.post("power_user", username="aLiCe", note="n").json(),
                         {"status": "power_enabled", "user_id": "u1", "username": "Alice"})
        listed = self.client.get("/api/admin/power_users").json()
        self.assertEqual((listed["count"], listed["soloWeight"], listed["powerUsers"][0]["note"]), (1, 0.5, "n"))
        self.assertEqual(self.post("power_user", user_id="u1", enabled=False).json()["status"], "power_removed")
        self.assertEqual(self.client.get("/api/admin/power_users").json()["count"], 0)
        self.assertEqual(self.post("power_user").status_code, 400)
        self.assertEqual(self.post("power_user", username="nobody").status_code, 404)

    def test_password_reset_link(self):
        response = self.post("password_reset", username="alice")
        url, token = response.json()["reset_url"].split("#token=")
        self.assertEqual(url, "https://node.example.test" + RESET_PATH)
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertNotIn(token, str(self.users.db))   # only its hash is stored
        service.confirm_password_reset(self.users, token, "a new password")
        service.login_user(self.users, {"username": "Alice", "password": "a new password"})

    def test_password_reset_errors(self):
        self.assertEqual(self.post("password_reset").status_code, 400)
        self.assertEqual(self.post("password_reset", username="nobody").status_code, 404)
        self.assertEqual(self.post("password_reset", username="alice", email="bob@example.com").status_code, 409)
        bans.banned_users["u1"] = {"until": 0}
        self.assertEqual(self.post("password_reset", username="alice").status_code, 403)
        with mock.patch.object(self.users, "replace_user", side_effect=OSError):
            self.assertEqual(self.post("password_reset", username="bob").status_code, 503)


if __name__ == "__main__":
    unittest.main()
