"""The loss ratchet: a round whose held-out loss got worse is logged, or undone."""
import json
import threading
from types import SimpleNamespace

import pytest
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient

from crowdgpt_server.evaluation import ratchet as ratchet_module
from crowdgpt_server.evaluation import router
from crowdgpt_server.evaluation.ratchet import LossRatchet
from crowdgpt_server.model.checkpoints import ModelFiles
from crowdgpt_server.model.state import ModelState

ADMIN = {"X-Admin-Secret": "s"}


class Rig:
    def __init__(self, tmp):
        self.tmp, self.answer, self.asked, self.events, self.saved, self.loads = tmp, 3.0, [], [], 0, True
        self.config = {"LOSS_CHECK_MODE": "enforce", "LOSS_CHECK_URL": "http://eval", "LOSS_CHECK_TOKEN": "tok", "LOSS_TOLERANCE": 0.0,
                       "LOSS_FAIL_OPEN": True, "LOSS_TIMEOUT_S": 5, "PUBLIC_URL": "http://me"}
        self.model = ModelState(weights=torch.ones(6), engram_weights=torch.ones(4), step=8)
        self.ratchet = LossRatchet(
            ModelFiles(tmp, tmp / "m", tmp / "e", size=6, engram_size=4), model=self.model, checkpoints=self, config=self.config,
            round_state={"current_round": 2}, publog=SimpleNamespace(event=lambda name, **kw: self.events.append(name)),
            shard_lock=threading.RLock(), stats_lock=threading.Lock())
        app = FastAPI()
        app.state.admin_secret, app.state.loss_ratchet, app.state.model = "s", self.ratchet, self.model
        app.include_router(router.router)
        self.client = TestClient(app)

    def load_model(self): return self.loads
    load_engram = load_model
    def save_step(self): self.saved += 1

    def post(self, url, json, headers, timeout):
        """The evaluator: downloads the candidate, then answers."""
        self.asked.append((json, headers))
        self.files = [self.client.get(json["candidate"][k].removeprefix("http://me")) for k in ("modelUrl", "engramUrl")]
        if isinstance(self.answer, Exception): raise self.answer
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"loss": self.answer})

    def finish(self, answer, step=9):
        self.answer, self.model.step = answer, step
        return self.ratchet.finish(step - 1)


@pytest.fixture
def rig(tmp_path, monkeypatch):
    rig = Rig(tmp_path)
    monkeypatch.setattr(ratchet_module.requests, "post", rig.post)
    return rig


def test_a_worse_loss_is_rolled_back(rig):
    assert rig.finish(3.0, 9) and rig.finish(2.5, 10)
    assert not rig.finish(2.6, 11)
    assert (rig.model.step, rig.ratchet.state["lastAcceptedLoss"], rig.ratchet.state["lastAcceptedStep"]) == (10, 2.5, 10)
    assert rig.events == ["loss_ratchet_reject"] and rig.saved == 2
    assert [h["verdict"] for h in rig.ratchet.state["history"]] == ["accept", "accept", "reject"]


def test_log_mode_only_logs(rig):
    rig.config["LOSS_CHECK_MODE"] = "log"
    assert rig.finish(2.5, 9) and rig.finish(9.0, 10)
    assert rig.model.step == 10 and rig.ratchet.state["lastAcceptedLoss"] == 2.5 and rig.saved == 2


def test_the_tolerance(rig):
    rig.config["LOSS_TOLERANCE"] = 0.2
    assert rig.finish(2.5) and rig.finish(2.6) and not rig.finish(3.0)


@pytest.mark.parametrize("answer, fail_open, ok", [(OSError("down"), True, True), (OSError("down"), False, False), (float("inf"), True, False)])
def test_without_a_usable_answer(rig, answer, fail_open, ok):
    rig.config["LOSS_FAIL_OPEN"] = fail_open
    assert rig.finish(answer) is ok
    assert rig.ratchet.state["lastAcceptedLoss"] is None


def test_the_evaluator_can_fetch_the_candidate_only_while_asked(rig):
    rig.finish(3.0)
    request, headers = rig.asked[0]
    assert headers["Authorization"] == "Bearer tok" and request["round"] == 2 and request["step"] == 9
    assert [(r.status_code, len(r.content), r.headers["x-global-step"]) for r in rig.files] == [(200, 12, "9"), (200, 8, "9")]
    url = request["candidate"]["modelUrl"].removeprefix("http://me")
    assert rig.client.get(url).status_code == 403 and rig.client.get("/api/admin/candidate/model").status_code == 403
    assert not list(rig.tmp.glob("candidate_*"))


def test_the_state_survives_a_restart(rig):
    rig.finish(3.0)
    again = Rig(rig.tmp).ratchet; again.load()
    assert again.state == rig.ratchet.state
    (rig.tmp / "loss_ratchet.json").write_text("{"); again.load()       # unreadable: keep what we have
    assert again.state["lastAcceptedLoss"] == 3.0


def test_forgetting(rig):
    rig.finish(3.0)
    rig.ratchet.forget()
    assert rig.ratchet.state["lastAcceptedLoss"] is None and len(rig.ratchet.state["history"]) == 1
    rig.ratchet.forget(history=True)
    assert json.loads((rig.tmp / "loss_ratchet.json").read_text()) == {"lastAcceptedLoss": None, "lastAcceptedStep": None, "history": []}


def test_the_admin_route(rig):
    rig.finish(3.0)
    assert rig.client.get("/api/admin/loss_ratchet").status_code == 403
    out = rig.client.get("/api/admin/loss_ratchet", headers=ADMIN).json()
    assert (out["mode"], out["evaluatorConfigured"], out["lastAcceptedLoss"], len(out["recent"])) == ("enforce", True, 3.0, 1)
    assert rig.client.post("/api/admin/loss_ratchet", params={"mode": "loud"}, headers=ADMIN).status_code == 400
    assert rig.client.post("/api/admin/loss_ratchet", params={"mode": "off"}, headers=ADMIN).json()["mode"] == "off"
    assert rig.config["LOSS_CHECK_MODE"] == "off"
