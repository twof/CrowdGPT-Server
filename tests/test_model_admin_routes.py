"""The admin routes that replace the weights: promote the average, restore from Hugging Face, reset. (Reload: test_reload_checkpoint.py.)"""
import json
import threading
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient
from safetensors.torch import save_file

from crowdgpt_server.admin import model as model_admin
from crowdgpt_server.admin.weights import WeightAdmin
from crowdgpt_server.dataset.state import DatasetState
from crowdgpt_server.model.checkpoints import Checkpoints, ModelFiles
from crowdgpt_server.model.publication import PublicationState
from crowdgpt_server.model.state import ModelState
from crowdgpt_server.model.stats import RunStats
from crowdgpt_server.pools.state import PoolState

ROUTES = ("reload", "push_hf", "promote_ema", "restore_from_hf", "reset", "reset_run")


class Rig:
    def __init__(self, tmp):
        self.tmp, self.persisted, self.hub = tmp, [], {}
        self.model = ModelState(weights=torch.ones(6), engram_weights=torch.ones(4), step=9)
        self.stats = RunStats(); self.stats.totals["totalTokens"] = 5
        self.momentum, self.budget, self.ratchet, self.norm, self.snapshots = (mock.Mock() for _ in range(5))
        self.average = mock.Mock(updates=3, step=8, pending=0.4, available=lambda: True, copy_to_model=self._average, copy_engram_to_model=lambda: False)
        self.round_state = {"current_round": 4, "participating_clients": {"a": {}}}
        self.dataset, self.pools, self.tickets = DatasetState(), PoolState(by_id={"p": {}}, by_client={"a": "p"}, ready=[{}]), {"a": {}}
        self.dataset.position.update(epoch=2, permutation=[1]); self.chunks = mock.Mock()
        self.checkpoints = Checkpoints(ModelFiles(tmp, tmp / "model_latest.bin", tmp / "engram_latest.bin", size=6, engram_size=4), model=self.model,
                                       stats=self.stats, config={}, keep=1, drop_cache=lambda p: None, trim_heap=lambda: 0.0)
        self.locks = {n: threading.RLock() for n in ("shard_lock", "weights_lock", "stats_lock", "queue_lock")}
        self.admin = WeightAdmin(
            model=self.model, checkpoints=self.checkpoints, momentum=self.momentum, average=self.average, snapshots=self.snapshots, ratchet=self.ratchet,
            budget=self.budget, weight_norm=self.norm, stats=self.stats, round_state=self.round_state, dataset=self.dataset, chunks=self.chunks,
            pools=self.pools, tickets=self.tickets, init_weights=lambda: torch.full((6,), 7.0), fetch=self._fetch, persist_round=self.persisted.append,
            drop_cache=lambda p: None, trim_heap=lambda: 0.0, **self.locks)
        app = FastAPI()
        app.state.admin_secret, app.state.weight_admin, app.state.published = "s", self.admin, PublicationState(last_upload=5.0)
        app.state.uploader = self.uploader = mock.Mock(repo=SimpleNamespace(enabled=True), upload=mock.Mock(return_value=True))
        app.state.status_files = self.status = mock.Mock()
        app.state.model_spec = SimpleNamespace(config={"vocabSize": 2, "dim": 2}, size=6)
        app.state.users = SimpleNamespace(db={"users": {"u": {}}})
        app.include_router(model_admin.router)
        self.app, self.client = app, TestClient(app, headers={"X-Admin-Secret": "s"})

    def _average(self): self.model.weights.fill_(2.0); return True

    def _fetch(self, filename, revision):
        if filename not in self.hub: raise OSError("404")
        return str(self.hub[filename])

    def publish(self, *, step=3, size=6):
        for name, data in (("model_bf16", torch.full((size,), 3.0)), ("engram_bf16", torch.full((4,), 4.0))):
            path = self.tmp / f"{name}.safetensors"; save_file({"weights": data.to(torch.bfloat16)}, path); self.hub[path.name] = path
        path = self.tmp / "training_state.json"; path.write_text(json.dumps({"globalStep": step})); self.hub[path.name] = path

    def post(self, name, **params): return self.client.post(f"/api/admin/{name}", params=params)


@pytest.fixture
def rig(tmp_path): return Rig(tmp_path)


def test_every_route_needs_the_secret(rig):
    anonymous = TestClient(rig.app)
    assert [anonymous.post(f"/api/admin/{r}").status_code for r in ROUTES] == [403] * len(ROUTES)


def test_nothing_is_replaced_during_an_aggregation(rig):
    rig.round_state["is_aggregating"] = True
    assert [rig.post(r).status_code for r in ("reload", "promote_ema", "reset", "reset_run")] == [409] * 4
    assert rig.model.step == 9 and rig.model.weights.tolist() == [1.0] * 6 and rig.checkpoints.saved_step is None


def test_promoting_the_average(rig):
    out = rig.post("promote_ema").json()
    assert out == {"status": "promoted_ema", "step": 9, "emaUpdates": 3, "emaStep": 8, "engramPromoted": False,
                   "normBefore": round(6 ** .5, 3), "normAfter": round(24 ** .5, 3), "pushedToHuggingFace": True}
    rig.momentum.reset.assert_called_once_with("on promote_ema"); rig.ratchet.forget.assert_called_once_with(); rig.snapshots.release.assert_called_once_with()
    assert rig.average.pending == 0.0 and rig.checkpoints.saved_step == 9
    assert rig.app.state.published.last_upload == 0
    assert not rig.post("promote_ema", push=0).json()["pushedToHuggingFace"]
    rig.status.write.assert_called_with(push_hf=False)


def test_promotion_needs_an_average_and_a_model(rig):
    rig.average.copy_to_model = lambda: False
    assert rig.post("promote_ema").status_code == 500
    rig.model.weights = None
    assert rig.post("promote_ema").status_code == 400
    rig.average.available = lambda: False
    assert rig.post("promote_ema").status_code == 404


def test_restoring_a_published_commit(rig):
    rig.publish(step=3)
    out = rig.post("restore_from_hf", revision="abc").json()
    assert (out["status"], out["step"], out["hf_step"], out["wte_norm"], out["pushed_to_hf"]) == ("restored", 3, 3, 6.0, True)
    assert rig.model.weights.tolist() == [3.0] * 6 and rig.model.engram_weights.tolist() == [4.0] * 4 and rig.model.step == 3
    assert {"model_step_3.bin", "engram_step_3.bin", "model_latest.bin"} <= {p.name for p in rig.tmp.glob("*.bin")}
    assert rig.post("restore_from_hf", revision="abc", step=40).json()["step"] == 40
    del rig.hub["engram_bf16.safetensors"]
    assert rig.post("restore_from_hf", revision="abc").status_code == 200       # the engram is optional


def test_a_bad_commit_changes_nothing(rig):
    assert rig.post("restore_from_hf").status_code == 400
    assert rig.post("restore_from_hf", revision="abc").status_code == 500
    rig.publish(size=5)
    assert rig.post("restore_from_hf", revision="abc").status_code == 500
    rig.uploader.repo.enabled = False
    assert rig.post("restore_from_hf", revision="abc").status_code == 503
    assert rig.model.step == 9 and rig.model.weights.tolist() == [1.0] * 6


def test_a_reset_starts_the_model_over(rig):
    assert rig.post("reset", push=0).json() == {"status": "reset", "pushedToHuggingFace": False, "globalStep": 0}
    assert rig.model.weights.tolist() == [7.0] * 6 and rig.model.step == 0 and rig.stats.totals["totalTokens"] == 0
    for service in (rig.momentum, rig.average, rig.budget, rig.norm): service.reset.assert_called_once_with()
    rig.ratchet.forget.assert_called_once_with(history=True)
    assert rig.pools.by_id and rig.dataset.position["epoch"] == 2 and rig.persisted == []
    assert torch.equal(rig.model.engram_weights, (torch.manual_seed(43), torch.randn(4) * 0.02)[1])


def test_a_new_run_clears_what_is_asked(rig):
    base = ["weights", "step", "tokens", "contributions", "loss_state"]
    assert rig.post("reset_run", dataset=0, pools_and_round=0).json()["cleared"] == base
    assert rig.pools.by_id and rig.dataset.position["epoch"] == 2
    out = rig.post("reset_run").json()
    assert out == {"ok": True, "cleared": base + ["dataset_position", "pools_and_round"], "globalStep": 0, "pushedToHuggingFace": False, "usersPreserved": 1}
    assert not (rig.pools.by_id or rig.pools.by_client or rig.pools.ready or rig.tickets)
    assert rig.dataset.position["epoch"] == 0 and rig.round_state["current_round"] == 1 and rig.persisted == ["open", "open"]
    rig.uploader.sync.assert_not_called()


def test_pushing_now(rig):
    assert rig.post("push_hf").json() == {"status": "uploaded"}
    rig.uploader.upload.return_value = False
    assert rig.post("push_hf").json() == {"status": "failed"}
    rig.status.write.assert_called_with(push_hf=True)
