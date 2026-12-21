"""The public records routes (audit trail, nodes, public log, loss history) on a bare app."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from crowdgpt_server.public_log import PublicLog
from crowdgpt_server.public_records import router as records_router


class _Audit:
    def rounds(self): return [{"record": {"round": 1}}]
    def checkpoint(self, upto): return {"upto": upto}
    def inclusion(self, rnd):
        if rnd != 1: raise KeyError(rnd)
        return {"round": 1, "proof": []}
    def verify_chain(self): return {"rounds": 1, "broken": [], "ok": True}


def make_app(orch, nodes, public_log):
    app = FastAPI()
    app.state.orch = orch
    app.state.nodes = nodes
    app.state.public_log = public_log
    app.include_router(records_router.router)
    return app


class RecordsTest(unittest.TestCase):
    def setUp(self):
        self.pub = PublicLog(Path(self.enterContext(tempfile.TemporaryDirectory())))
        nodes = SimpleNamespace(active=lambda: [SimpleNamespace(record={"node_id": "n1"})])
        self.client = TestClient(make_app(SimpleNamespace(audit=_Audit()), nodes, self.pub))
        self.off = TestClient(make_app(None, None, self.pub))

    def test_audit_routes(self):
        self.assertEqual(self.client.get("/api/audit/rounds").json(), {"rounds": [{"record": {"round": 1}}]})
        self.assertEqual(self.client.get("/api/audit/checkpoint", params={"upto": 3}).json(), {"upto": 3})
        self.assertEqual(self.client.get("/api/audit/proof", params={"round": 1}).status_code, 200)
        self.assertEqual(self.client.get("/api/audit/proof", params={"round": 2}).status_code, 404)
        self.assertTrue(self.client.get("/api/audit/chain").json()["ok"])
        self.assertIn("CrowdGPT audit", self.client.get("/audit").text)

    def test_audit_without_orchestrator(self):
        self.assertEqual(self.off.get("/api/audit/rounds").json(), {"rounds": []})
        self.assertEqual(self.off.get("/api/audit/chain").json(), {"rounds": 0, "broken": [], "ok": True})
        self.assertEqual(self.off.get("/api/audit/checkpoint").status_code, 404)
        self.assertEqual(self.off.get("/api/audit/proof", params={"round": 1}).status_code, 404)

    def test_nodes(self):
        self.assertEqual(self.client.get("/api/node").json(), {"nodes": [{"node_id": "n1"}]})
        self.assertEqual(self.client.get("/api/nodes").json(), {"nodes": [{"node_id": "n1"}]})
        self.assertEqual(self.off.get("/api/node").status_code, 404)

    def test_public_log_and_loss_history(self):
        self.pub.event("round_end", round=1)
        self.assertEqual([e["type"] for e in self.client.get("/api/public_log").json()["events"]], ["round_end"])
        hist = self.client.get("/api/loss_history").json()
        self.assertEqual((hist["rounds"], hist["pools"]), ([], []))
        self.assertIn("note", hist)


if __name__ == "__main__":
    unittest.main()
