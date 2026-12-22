"""Regression tests for POST /api/admin/reload (reload_checkpoint in server.py).

The tests do not import server.py (that would start background state).  Instead they
extract the route from server.py with ``ast`` and run it in a namespace that plays the
role of the module globals, with the real Checkpoints on a temporary directory.

Run:  python3 -m unittest discover -s tests -v
"""
import ast
import logging
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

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


def _extract_source(names):
    tree = ast.parse(SERVER_PY.read_text(encoding="utf-8"), filename=str(SERVER_PY))
    found = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names:
            node.decorator_list = []  # drop @app.post(...)
            found[node.name] = node
    missing = set(names) - set(found)
    if missing:
        raise AssertionError(f"functions not found in server.py: {sorted(missing)}")
    module = ast.Module(body=[found[n] for n in names], type_ignores=[])
    return compile(module, str(SERVER_PY), "exec")


_CODE = _extract_source(("reload_checkpoint",))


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
        ns = {
            "__name__": "server_extract",
            "np": np, "os": os, "gc": __import__("gc"),
            "torch": torch, "HTTPException": _HTTPException,
            "log": logging.getLogger("test_reload_checkpoint"),
            "CHECKPOINT_DIR": self.dir,
            "MODEL_SIZE": MODEL_SIZE, "ENG_PARAMS": ENG_PARAMS,
            # in-memory module state that is "already loaded" before the reload
            "MODEL": ModelState(weights=torch.from_numpy(self.old_model.copy()), engram_weights=torch.from_numpy(self.old_engram.copy()), step=500),
            "loss_ratchet_state": {"lastAcceptedLoss": 1.0, "lastAcceptedStep": 500},
            "_trim_heap": lambda: 0.0,
            "round_state": {"is_aggregating": False},
            "shard_lock": __import__("threading").RLock(),
            "MOMENTUM": SimpleNamespace(reset=lambda why: self.calls.append("momentum")),
            "AVERAGE": SimpleNamespace(reset=lambda: self.calls.append("average")),
            # endpoint signature annotations are evaluated at def time (server.py has
            # no `from __future__ import annotations`), so the names must exist
            "Request": object, "Optional": __import__("typing").Optional,
            # side effects not under test: recorded, never touch network/disk
            "_save_loss_state": lambda: self.calls.append("_save_loss_state"),
            "sync_huggingface_state": lambda: self.calls.append("sync_huggingface_state"),
            "update_and_save_status": lambda push_hf=True: self.calls.append(("update_and_save_status", push_hf)),
        }
        checkpoints = ns["CHECKPOINTS"] = Checkpoints(
            ModelFiles(self.dir, self.dir / "model_latest.bin", self.dir / "engram_latest.bin", size=MODEL_SIZE, engram_size=ENG_PARAMS),
            model=ns["MODEL"], stats=RunStats(), config={}, keep=1, drop_cache=lambda _x: None, trim_heap=lambda: 0.0)
        checkpoints.load_state = lambda: self.calls.append("load_state")
        checkpoints.save_state = lambda: self.calls.append("save_state")
        exec(_CODE, ns)
        self.ns = ns

    def tearDown(self):
        self._tmp.cleanup()

    def _reload(self, step):
        return self.ns["reload_checkpoint"](step=step)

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
        self.assertEqual(self.ns["MODEL"].step, 100)
        np.testing.assert_array_equal(self.ns["MODEL"].weights, model)
        np.testing.assert_array_equal(self.ns["MODEL"].engram_weights, engram)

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
        self.ns["MODEL"].weights = torch.from_numpy(self.old_model.copy())
        self.ns["MODEL"].engram_weights = torch.from_numpy(self.old_engram.copy())

        self._reload(-1)

        np.testing.assert_array_equal(self.ns["MODEL"].weights, model)
        np.testing.assert_array_equal(self.ns["MODEL"].engram_weights, engram)

    # --- unchanged behaviour on the other paths --------------------------------

    def test_reload_without_engram_keeps_current_engram(self):
        model = np.arange(MODEL_SIZE, dtype=np.float32)
        self._step_files(100, model)

        self._reload(100)

        self.assertEqual(self.ns["MODEL"].step, 100)
        np.testing.assert_array_equal(self.ns["MODEL"].weights, model)
        np.testing.assert_array_equal(self.ns["MODEL"].engram_weights, self.old_engram)
        np.testing.assert_array_equal(_read_f32(self.dir / "engram_latest.bin"), self.old_engram)

    def test_reload_with_wrong_size_engram_keeps_current_engram(self):
        model = np.arange(MODEL_SIZE, dtype=np.float32)
        bad_engram = np.arange(ENG_PARAMS + 3, dtype=np.float32)
        self._step_files(100, model, bad_engram)

        res = self._reload(100)

        self.assertEqual(res["step"], 100)
        np.testing.assert_array_equal(self.ns["MODEL"].weights, model)
        np.testing.assert_array_equal(self.ns["MODEL"].engram_weights, self.old_engram)
        np.testing.assert_array_equal(_read_f32(self.dir / "engram_latest.bin"), self.old_engram)
        np.testing.assert_array_equal(_read_f32(self.dir / "engram_step_100.bin"), bad_engram)

    def test_reload_with_wrong_size_model_is_rejected_without_side_effects(self):
        self._step_files(100, np.zeros(MODEL_SIZE + 1), np.zeros(ENG_PARAMS))

        with self.assertRaises(_HTTPException) as cm:
            self._reload(100)

        self.assertEqual(cm.exception.status_code, 400)
        self.assertEqual(self.ns["MODEL"].step, 500)
        np.testing.assert_array_equal(self.ns["MODEL"].weights, self.old_model)
        np.testing.assert_array_equal(self.ns["MODEL"].engram_weights, self.old_engram)
        self.assertFalse((self.dir / "engram_latest.bin").exists())
        self.assertEqual(self.calls, [])

    def test_reload_missing_step_returns_404(self):
        with self.assertRaises(_HTTPException) as cm:
            self._reload(123)
        self.assertEqual(cm.exception.status_code, 404)
        self.assertEqual(self.calls, [])

    def test_reload_during_aggregation_returns_409_without_side_effects(self):
        self._step_files(100, np.arange(MODEL_SIZE, dtype=np.float32))
        self.ns["round_state"]["is_aggregating"] = True
        with self.assertRaises(_HTTPException) as cm:
            self._reload(100)
        self.assertEqual(cm.exception.status_code, 409)
        self.assertEqual(self.ns["MODEL"].step, 500)
        np.testing.assert_array_equal(self.ns["MODEL"].weights, self.old_model)
        self.assertEqual(self.calls, [])

    def test_reload_latest_loads_engram_from_latest_file(self):
        model = np.arange(MODEL_SIZE, dtype=np.float32)
        engram = np.arange(ENG_PARAMS, dtype=np.float32) + 100
        _write_f32(self.dir / "model_latest.bin", model)
        _write_f32(self.dir / "engram_latest.bin", engram)

        self._reload(-1)

        np.testing.assert_array_equal(self.ns["MODEL"].weights, model)
        np.testing.assert_array_equal(self.ns["MODEL"].engram_weights, engram)

    def test_reload_resets_ratchet_and_runs_post_reload_hooks(self):
        self._step_files(100, np.zeros(MODEL_SIZE), np.zeros(ENG_PARAMS))

        self._reload(100)

        self.assertEqual(self.ns["loss_ratchet_state"],
                         {"lastAcceptedLoss": None, "lastAcceptedStep": None})
        self.assertEqual(self.calls, ["momentum", "average", "_save_loss_state", "save_state",
                                      "sync_huggingface_state", ("update_and_save_status", True)])


class ModelStateBindingTest(unittest.TestCase):
    def test_server_never_rebinds_the_model_state(self):
        # A second ModelState would leave app.state.model, and every reader of it, on the old one.
        tree = ast.parse(SERVER_PY.read_text(encoding="utf-8"))
        binds = [n.lineno for n in ast.walk(tree)
                 if isinstance(n, ast.Name) and n.id == "MODEL" and not isinstance(n.ctx, ast.Load)]
        self.assertEqual(len(binds), 1)


if __name__ == "__main__":
    unittest.main()
