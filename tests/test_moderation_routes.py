"""The admin moderation routes (bans) on a bare app, with the training coordinator faked."""
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from crowdgpt_server import bans
from crowdgpt_server.admin import moderation
from crowdgpt_server.admin.dependencies import Coordinator
from crowdgpt_server.auth.store import UserStore
from crowdgpt_server.geo.store import CountryStore
from crowdgpt_server.pools.state import PoolState
from crowdgpt_server.public_log import PublicLog

SECRET = "unit-test-admin-secret"


class ModerationTest(unittest.TestCase):
    def setUp(self):
        for d in (bans.banned_users, bans.banned_client_keys, bans.blacklisted_subnets, bans.byzantine_flag_counts):
            self.enterContext(mock.patch.dict(d, clear=True))
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.users = UserStore(tmp / "users.json")
        self.users.db = {"users": {"u1": {"username": "mallory"}, "u2": {"username": "alice"}}, "tokens": {}}
        for token, uid in (("t1", "u1"), ("t2", "u1"), ("t3", "u2")):
            self.users.add_session(token, uid)
        countries = CountryStore(tmp / "user_countries.json")
        countries.entries = {"user:u1": {"last_ip": "198.51.100.9"}}
        self.purge, self.refresh = mock.Mock(return_value=3), mock.Mock()
        self.pub = PublicLog(tmp)
        app = FastAPI()
        app.state.admin_secret, app.state.pools = SECRET, PoolState()
        app.state.users, app.state.countries, app.state.public_log = self.users, countries, self.pub
        app.state.coordinator = Coordinator(
            round_state={"current_round": 7, "is_aggregating": True}, round_lock=threading.RLock(), persist_pool_removed=mock.Mock(),
            persist_round_state=mock.Mock(),
            purge_user_work=self.purge, refresh_status=self.refresh, power_config={})
        app.include_router(moderation.router)
        self.app = app
        self.client = TestClient(app, headers={"X-Admin-Secret": SECRET})

    def post(self, name, **params):
        return self.client.post(f"/api/admin/{name}", params=params)

    def test_the_router_guards_every_route(self):
        anonymous = TestClient(self.app)
        for name in ("ban_user", "unban_user", "ban_ip", "clear_subnet_bans"):
            self.assertEqual(anonymous.post(f"/api/admin/{name}").status_code, 403, name)
        self.assertEqual(anonymous.get("/api/admin/bans").status_code, 403)

    def test_ban_ends_sessions_bans_the_last_ip_and_purges_work(self):
        out = self.post("ban_user", user_id="u1", reason="spam", ban_ip=True).json()
        self.assertEqual((out["status"], out["until"]), ("banned", "permanent"))
        self.assertEqual((out["ips_banned"], out["pending_deltas_purged"]), (["198.51.100.9"], 3))
        self.assertEqual([self.users.session_owner(t) for t in ("t1", "t2", "t3")], [None, None, "u2"])
        self.assertTrue(bans.is_user_banned("u1") and bans.is_client_banned("user:u1"))
        self.assertTrue(bans.is_blacklisted("198.51.100.77"))
        self.purge.assert_called_once_with("u1")
        again = UserStore(self.users.path); again.load()
        self.assertEqual(set(again.db["tokens"].values()), {"u2"})   # saved

    def test_ban_options(self):
        out = self.post("ban_user", user_id="u1", hours=2, purge_pending=False).json()
        self.assertNotEqual(out["until"], "permanent")
        self.assertEqual((out["ips_banned"], out["pending_deltas_purged"]), ([], 0))
        self.purge.assert_not_called()
        self.assertEqual(bans.blacklisted_subnets, {})

    def test_ban_errors(self):
        self.assertEqual(self.post("ban_user").status_code, 400)
        self.assertEqual(self.post("ban_user", user_id="nobody").status_code, 404)
        self.purge.assert_not_called()

    def test_unban(self):
        self.post("ban_user", user_id="u1")
        self.assertEqual(self.post("unban_user", user_id="u1").json()["status"], "unbanned")
        self.assertFalse(bans.is_user_banned("u1") or bans.is_client_banned("user:u1"))
        self.assertEqual(self.post("unban_user", user_id="u1").json()["status"], "not_banned")
        self.assertEqual(self.post("unban_user").status_code, 400)

    def test_ban_ip_covers_the_subnet_and_is_listed(self):
        self.assertEqual(self.post("ban_ip", ip="203.0.113.5", hours=1).json()["subnet"], "203.0.113.0/24")
        self.assertEqual(self.post("ban_ip").status_code, 400)
        listed = self.client.get("/api/admin/bans").json()
        self.assertEqual([s["subnet"] for s in listed["subnets"]], ["203.0.113.0/24"])
        self.assertEqual((listed["current_round"], listed["is_aggregating"], listed["force_end_at"]), (7, True, None))

    def test_clear_subnet_bans(self):
        self.post("ban_ip", ip="203.0.113.5"); self.post("ban_ip", ip="198.51.100.1")
        bans.byzantine_flag_counts.update({"203.0.113.0/24": 2, "x": 1})
        self.assertEqual(self.post("clear_subnet_bans", subnet="203.0.113.0/24").json()["status"], "cleared_one")
        self.assertEqual(self.post("clear_subnet_bans", subnet="203.0.113.0/24").json()["status"], "not_found")
        self.assertEqual(bans.byzantine_flag_counts, {"x": 1})
        self.refresh.assert_not_called()
        self.assertEqual(self.post("clear_subnet_bans").json(), {"status": "cleared", "subnets_cleared": 1})
        self.assertEqual((bans.blacklisted_subnets, bans.byzantine_flag_counts), ({}, {}))
        self.refresh.assert_called_once_with()

    def test_bans_reach_the_public_log(self):
        self.post("ban_user", user_id="u1", ban_ip=True); self.post("unban_user", user_id="u1")
        self.assertEqual(sorted(e["type"] for e in self.pub.tail(10)), ["admin_ban", "admin_unban", "subnet_ban"])


if __name__ == "__main__":
    unittest.main()
