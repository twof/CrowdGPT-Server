"""Regression tests for POST /api/admin/reload (admin/model.py).

They run the route with the real Checkpoints on a temporary directory.

Run:  python3 -m unittest discover -s tests -v
"""
import ast
import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient

from crowdgpt_server.admin.model import router
from crowdgpt_server.admin.weights import WeightAdmin
from crowdgpt_server.model.checkpoints import Checkpoints, ModelFiles
from crowdgpt_server.model.state import ModelState
from crowdgpt_server.model.stats import RunStats
from server_source import SERVER_PY

MODEL_SIZE = 12
ENG_PARAMS = 8


class _HTTPException(Exception):
    def __init__(self, status_code, detail=None):
        super().__init__(status_code, detail)
        self.status_code = status_code
        self.detail = detail


def _write_f32(path, values):
    np.asarray(values, dtype=np.float32).tofile(path)


def _read_f32(path):
    return np.fromfile(path, dtype=np.float32)


class ReloadCheckpointTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.calls = []
        self.old_model = np.full(MODEL_SIZE, 9.0, dtype=np.float32)
        self.old_engram = np.full(ENG_PARAMS, -9.0, dtype=np.float32)
        self.model = ModelState(weights=torch.from_numpy(self.old_model.copy()), engram_weights=torch.from_numpy(self.old_engram.copy()), step=500)
        self.round_state = {"is_aggregating": False}
        checkpoints = Checkpoints(
            ModelFiles(self.dir, self.dir / "model_latest.bin", self.dir / "engram_latest.bin", size=MODEL_SIZE, engram_size=ENG_PARAMS),
            model=self.model, stats=RunStats(), config={}, keep=1, drop_cache=lambda _x: None, trim_heap=lambda: 0.0)
        checkpoints.load_state = lambda: self.calls.append("load_state")
        checkpoints.save_state = lambda: self.calls.append("save_state")
        called = lambda name: lambda *a, **k: self.calls.append(name)
        unused = mock.Mock()
        weights = WeightAdmin(
            model=self.model, checkpoints=checkpoints, round_state=self.round_state,
            momentum=SimpleNamespace(reset=called("momentum")), average=SimpleNamespace(reset=called("average")), ratchet=SimpleNamespace(forget=called("ratchet")),
            snapshots=unused, budget=unused, weight_norm=unused, stats=unused, dataset=unused, chunks=unused, pools=unused, tickets={},
            init_weights=unused, fetch=unused, persist_round=unused, queue_lock=threading.Lock(), shard_lock=threading.RLock(),
            weights_lock=threading.RLock(), stats_lock=threading.Lock(), drop_cache=lambda _x: None, trim_heap=lambda: 0.0)
        app = FastAPI()
        app.state.admin_secret, app.state.weight_admin = "s", weights
        app.state.uploader = SimpleNamespace(sync=called("hub sync"))
        app.state.status_files = SimpleNamespace(write=lambda push_hf=True: self.calls.append(("status files", push_hf)))
        app.include_router(router)
        self.client = TestClient(app, headers={"X-Admin-Secret": "s"})

    def tearDown(self):
        self._tmp.cleanup()

    def _reload(self, step):
        answer = self.client.post("/api/admin/reload", params={"step": step})
        if answer.status_code != 200: raise _HTTPException(answer.status_code)
        return answer.json()

    def _step_files(self, step, model, engram=None):
        _write_f32(self.dir / f"model_step_{step}.bin", model)
        if engram is not None:
            _write_f32(self.dir / f"engram_step_{step}.bin", engram)

    # --- the bug ------------------------------------------------------------

    def test_reload_with_engram_updates_module_engram(self):
        model = np.arange(MODEL_SIZE, dtype=np.float32)
        engram = np.arange(ENG_PARAMS, dtype=np.float32) + 100
        self._step_files(100, model, engram)

        res = self._reload(100)

        self.assertEqual(res, {"status": "reloaded", "step": 100})
        self.assertEqual(self.model.step, 100)
        np.testing.assert_array_equal(self.model.weights, model)
        np.testing.assert_array_equal(self.model.engram_weights, engram)

    def test_reload_with_engram_saves_reloaded_engram_to_latest(self):
        model = np.arange(MODEL_SIZE, dtype=np.float32)
        engram = np.arange(ENG_PARAMS, dtype=np.float32) + 100
        self._step_files(100, model, engram)

        self._reload(100)

        np.testing.assert_array_equal(_read_f32(self.dir / "model_latest.bin"), model)
        np.testing.assert_array_equal(_read_f32(self.dir / "engram_latest.bin"), engram)
        # the source checkpoint must be left untouched
        np.testing.assert_array_equal(_read_f32(self.dir / "engram_step_100.bin"), engram)
        np.testing.assert_array_equal(_read_f32(self.dir / "model_step_100.bin"), model)

    def test_save_after_reload_does_not_write_through_hardlinked_latest(self):
        # CHECKPOINTS.save_step() makes *_latest.bin hard links to the newest step files.
        newest_model = np.full(MODEL_SIZE, 7.0, dtype=np.float32)
        newest_engram = np.full(ENG_PARAMS, 7.0, dtype=np.float32)
        self._step_files(500, newest_model, newest_engram)
        os.link(self.dir / "model_step_500.bin", self.dir / "model_latest.bin")
        os.link(self.dir / "engram_step_500.bin", self.dir / "engram_latest.bin")
        model = np.arange(MODEL_SIZE, dtype=np.float32)
        engram = np.arange(ENG_PARAMS, dtype=np.float32) + 100
        self._step_files(100, model, engram)

        self._reload(100)

        np.testing.assert_array_equal(_read_f32(self.dir / "engram_latest.bin"), engram)
        np.testing.assert_array_equal(_read_f32(self.dir / "engram_step_500.bin"), newest_engram)
        np.testing.assert_array_equal(_read_f32(self.dir / "model_step_500.bin"), newest_model)

    def test_second_reload_after_save_round_trips(self):
        model = np.arange(MODEL_SIZE, dtype=np.float32)
        engram = np.arange(ENG_PARAMS, dtype=np.float32) + 100
        self._step_files(100, model, engram)
        self._reload(100)
        # simulate a restart-style reload of the latest files written above
        self.model.weights = torch.from_numpy(self.old_model.copy())
        self.model.engram_weights = torch.from_numpy(self.old_engram.copy())

        self._reload(-1)

        np.testing.assert_array_equal(self.model.weights, model)
        np.testing.assert_array_equal(self.model.engram_weights, engram)

    # --- unchanged behaviour on the other paths --------------------------------

    def test_reload_without_engram_keeps_current_engram(self):
        model = np.arange(MODEL_SIZE, dtype=np.float32)
        self._step_files(100, model)

        self._reload(100)

        self.assertEqual(self.model.step, 100)
        np.testing.assert_array_equal(self.model.weights, model)
        np.testing.assert_array_equal(self.model.engram_weights, self.old_engram)
        np.testing.assert_array_equal(_read_f32(self.dir / "engram_latest.bin"), self.old_engram)

    def test_reload_with_wrong_size_engram_keeps_current_engram(self):
        model = np.arange(MODEL_SIZE, dtype=np.float32)
        bad_engram = np.arange(ENG_PARAMS + 3, dtype=np.float32)
        self._step_files(100, model, bad_engram)

        res = self._reload(100)

        self.assertEqual(res["step"], 100)
        np.testing.assert_array_equal(self.model.weights, model)
        np.testing.assert_array_equal(self.model.engram_weights, self.old_engram)
        np.testing.assert_array_equal(_read_f32(self.dir / "engram_latest.bin"), self.old_engram)
        np.testing.assert_array_equal(_read_f32(self.dir / "engram_step_100.bin"), bad_engram)

    def test_reload_with_wrong_size_model_is_rejected_without_side_effects(self):
        self._step_files(100, np.zeros(MODEL_SIZE + 1), np.zeros(ENG_PARAMS))

        with self.assertRaises(_HTTPException) as cm:
            self._reload(100)

        self.assertEqual(cm.exception.status_code, 400)
        self.assertEqual(self.model.step, 500)
        np.testing.assert_array_equal(self.model.weights, self.old_model)
        np.testing.assert_array_equal(self.model.engram_weights, self.old_engram)
        self.assertFalse((self.dir / "engram_latest.bin").exists())
        self.assertEqual(self.calls, [])

    def test_reload_missing_step_returns_404(self):
        with self.assertRaises(_HTTPException) as cm:
            self._reload(123)
        self.assertEqual(cm.exception.status_code, 404)
        self.assertEqual(self.calls, [])

    def test_reload_during_aggregation_returns_409_without_side_effects(self):
        self._step_files(100, np.arange(MODEL_SIZE, dtype=np.float32))
        self.round_state["is_aggregating"] = True
        with self.assertRaises(_HTTPException) as cm:
            self._reload(100)
        self.assertEqual(cm.exception.status_code, 409)
        self.assertEqual(self.model.step, 500)
        np.testing.assert_array_equal(self.model.weights, self.old_model)
        self.assertEqual(self.calls, [])

    def test_reload_latest_loads_engram_from_latest_file(self):
        model = np.arange(MODEL_SIZE, dtype=np.float32)
        engram = np.arange(ENG_PARAMS, dtype=np.float32) + 100
        _write_f32(self.dir / "model_latest.bin", model)
        _write_f32(self.dir / "engram_latest.bin", engram)

        self._reload(-1)

        np.testing.assert_array_equal(self.model.weights, model)
        np.testing.assert_array_equal(self.model.engram_weights, engram)

    def test_reload_resets_ratchet_and_runs_post_reload_hooks(self):
        self._step_files(100, np.zeros(MODEL_SIZE), np.zeros(ENG_PARAMS))

        self._reload(100)

        self.assertEqual(self.calls, ["momentum", "average", "ratchet", "save_state",
                                      "hub sync", ("status files", True)])


class ModelStateBindingTest(unittest.TestCase):
    def test_server_never_rebinds_the_model_state(self):
        # A second ModelState would leave app.state.model, and every reader of it, on the old one.
        tree = ast.parse(SERVER_PY.read_text(encoding="utf-8"))
        binds = [n.lineno for n in ast.walk(tree)
                 if isinstance(n, ast.Name) and n.id == "MODEL" and not isinstance(n.ctx, ast.Load)]
        self.assertEqual(len(binds), 1)


if __name__ == "__main__":
    unittest.main()
