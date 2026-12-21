"""The leaderboard routes on a bare app."""
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from crowdgpt_server.auth.store import UserStore
from crowdgpt_server.leaderboards import router as leaderboards_router


def make_app(users, orch, leaderboard_file):
    app = FastAPI()
    app.state.users = users
    app.state.orch = orch
    app.state.leaderboard_file = leaderboard_file
    app.include_router(leaderboards_router.router)
    return app


def _user(uid, name, tokens, daily=None):
    return {"uuid": uid, "username": name, "power": False,
            "stats": {"contributions": 1, "totalTokens": tokens, "totalSteps": 2, "daily": daily or {}}}


class _Leaderboard:
    def verified(self, limit): return {"source": "verified", "limit": limit}
    def legacy(self, entries): return {"source": "legacy", "entries": entries}


class LeaderboardsTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.users = UserStore(self.dir / "users.json")
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        self.users.db = {"users": {
            "a": _user("a", "alice", 10, {today: {"tokens": 5, "steps": 1, "submissions": 1}}),
            "b": _user("b", "bob", 30),
        }, "tokens": {}}
        self.lb_file = self.dir / "leaderboard.json"
        orch = SimpleNamespace(leaderboard=_Leaderboard())
        self.client = TestClient(make_app(self.users, orch, self.lb_file))
        self.off = TestClient(make_app(self.users, None, self.lb_file))

    def test_verified(self):
        self.assertEqual(self.client.get("/api/leaderboard/verified", params={"limit": 5}).json(),
                         {"source": "verified", "limit": 5})
        self.assertEqual(self.off.get("/api/leaderboard/verified").json()["entries"], [])

    def test_reported_sorts_by_tokens(self):
        self.assertEqual([e["username"] for e in self.off.get("/api/leaderboard/reported").json()["entries"]],
                         ["bob", "alice"])
        self.assertEqual(self.client.get("/api/leaderboard/reported").json()["source"], "legacy")

    def test_all_time_reads_the_status_file_first(self):
        self.assertEqual([e["username"] for e in self.off.get("/api/leaderboard").json()], ["bob", "alice"])
        self.lb_file.write_text(json.dumps([{"username": "cached"}]))
        self.assertEqual(self.off.get("/api/leaderboard").json(), [{"username": "cached"}])

    def test_daily(self):
        body = self.off.get("/api/leaderboard/daily").json()
        self.assertEqual([r["username"] for r in body["leaderboard"]], ["alice"])
        self.assertEqual(body["totalTokens"], 5)
        self.assertEqual(self.off.get("/api/leaderboard/daily", params={"date": "nope"}).status_code, 400)


if __name__ == "__main__":
    unittest.main()
