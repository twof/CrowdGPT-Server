"""The proposal routes on a bare app, over a real ProposalService."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from crowdgpt_server.auth.store import UserStore
from crowdgpt_server.orchestrator.proposals import ProposalService
from crowdgpt_server.orchestrator.state import StateStore
from crowdgpt_server.proposals import router as proposals_router

TOKEN = {"Authorization": "Bearer tok"}


def make_app(users, orch):
    app = FastAPI()
    app.state.users = users
    app.state.orch = orch
    app.include_router(proposals_router.router)
    return app


class ProposalsTest(unittest.TestCase):
    def setUp(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        users = UserStore(tmp / "users.json")
        users.db["users"]["u1"] = {"uuid": "u1", "username": "alice"}
        users.add_session("tok", "u1")
        self.proposals = ProposalService(StateStore(tmp / "state.sqlite3"))
        self.client = TestClient(make_app(users, SimpleNamespace(proposals=self.proposals)))
        self.off = TestClient(make_app(users, None))

    def create(self, **headers):
        return self.client.post("/api/proposals", json={"title": "More data", "body": "b"}, headers=headers)

    def test_create_and_list(self):
        pid = self.create(**TOKEN).json()["proposalId"]
        listed = self.client.get("/api/proposals").json()["proposals"]
        self.assertEqual([p["proposalId"] for p in listed], [pid])

    def test_author_is_the_account_or_else_the_client_key(self):
        self.assertEqual(self.create(**TOKEN, **{"X-Client-Device": "d1"}).json()["author"], "u1")
        self.assertEqual(self.create().json()["author"], "ip:testclient")

    def test_invalid_title(self):
        self.assertEqual(self.client.post("/api/proposals", json={"title": ""}).status_code, 400)

    def test_vote(self):
        url = f"/api/proposals/{self.create().json()['proposalId']}/vote"
        self.assertEqual(self.client.post(url, headers=TOKEN).status_code, 403)   # nothing verified yet
        with mock.patch.object(self.proposals.leaderboard, "weight_for", return_value=7):
            self.assertEqual(self.client.post(url, headers=TOKEN).json(), {"count": 1, "weight": 7, "voters": ["u1"]})
            self.assertEqual(self.client.post("/api/proposals/nope/vote", headers=TOKEN).status_code, 404)

    def test_without_orchestrator(self):
        self.assertEqual(self.off.get("/api/proposals").json(), {"proposals": []})
        self.assertEqual(self.off.post("/api/proposals", json={"title": "x"}).status_code, 404)
        self.assertEqual(self.off.post("/api/proposals/p/vote").status_code, 404)


if __name__ == "__main__":
    unittest.main()
