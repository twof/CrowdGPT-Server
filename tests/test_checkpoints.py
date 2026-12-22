"""Saving the model to disk and loading it back."""
import json
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from crowdgpt_server.model.checkpoints import Checkpoints, ModelFiles
from crowdgpt_server.model.state import ModelState
from crowdgpt_server.model.stats import RunStats


def f32(path):
    return np.fromfile(path, dtype=np.float32).tolist()


@pytest.fixture
def model():
    return ModelState(step=7, weights=torch.tensor([1., 2., 3., 4.]), engram_weights=torch.tensor([5., 6., 7.]))


@pytest.fixture
def saved(model, tmp_path):
    files = ModelFiles(tmp_path, tmp_path / "model_latest.bin", tmp_path / "engram_latest.bin", size=4, engram_size=3)
    return Checkpoints(files, model=model, stats=RunStats(), config={"dim": 2}, keep=2, drop_cache=lambda _x: None, trim_heap=lambda: 0.0)


def test_everything_saved_comes_back(saved, model):
    saved.stats.totals.update(totalTokens=9, lossHistory=list(range(150)))
    saved.stats.lora["total_submissions"] = 3
    assert saved.saved_step is None
    saved.save()
    assert saved.saved_step == 7

    model.step, model.weights, model.engram_weights = 0, torch.zeros(4), torch.zeros(3)
    totals, lora = saved.stats.totals, saved.stats.lora
    totals.clear(); lora.clear()
    saved.load_state()
    assert saved.load_model() and saved.load_engram()
    assert (model.step, model.weights.tolist(), model.engram_weights.tolist()) == (7, [1, 2, 3, 4], [5, 6, 7])
    assert saved.stats.totals is totals and saved.stats.lora is lora        # filled in place
    assert totals["totalTokens"] == 9 and totals["lossHistory"] == list(range(50, 150)) and lora["total_submissions"] == 3
    assert not list(saved.files.directory.glob("*.tmp"))
    state = json.loads((saved.files.directory / "global_state.json").read_text())
    assert (state["globalStep"], state["modelSize"], state["engramParams"], state["modelConfig"]) == (7, 4, 3, {"dim": 2})


def test_a_missing_or_unreadable_state_file_changes_nothing(saved, model):
    saved.load_state()
    (saved.files.directory / "global_state.json").write_text("{")
    saved.load_state()
    assert model.step == 7


@pytest.mark.parametrize("kind", ["model", "engram"])
def test_missing_or_short_weights_are_reported(saved, model, kind):
    load = getattr(saved, f"load_{kind}"); field = "weights" if kind == "model" else "engram_weights"
    before = getattr(model, field)
    assert load() is False
    np.zeros(2, dtype=np.float32).tofile(saved.files.directory / f"{kind}_latest.bin")
    assert load() is False
    assert getattr(model, field) is before


def test_step_files_are_renamed_into_place_and_linked(saved, tmp_path):
    saved.save_step()
    assert not list(tmp_path.glob("*.tmp")) and not list(tmp_path.glob("*.lnk"))
    assert f32(tmp_path / "engram_step_7.bin") == [5, 6, 7]
    assert os.path.samefile(tmp_path / "engram_step_7.bin", tmp_path / "engram_latest.bin")
    assert os.path.samefile(tmp_path / "model_step_7.bin", tmp_path / "model_latest.bin")
    assert json.loads((tmp_path / "model_step_7.json").read_text())["globalStep"] == 7


def test_without_hard_links_the_latest_files_are_written_out(saved, tmp_path, monkeypatch):
    def refuse(*_a): raise OSError("not supported")
    monkeypatch.setattr(os, "link", refuse)
    saved.save_step()
    assert f32(tmp_path / "model_latest.bin") == [1, 2, 3, 4] and f32(tmp_path / "engram_latest.bin") == [5, 6, 7]
    assert not os.path.samefile(tmp_path / "model_step_7.bin", tmp_path / "model_latest.bin")


def test_only_the_newest_step_files_are_kept(saved, model, tmp_path):
    for step in (9, 10, 11):
        model.step = step; saved.save_step()
    assert sorted(p.name for p in tmp_path.glob("*_step_*")) == sorted(
        f"{n}_step_{s}.{e}" for s in (10, 11) for n, e in (("model", "bin"), ("model", "json"), ("engram", "bin")))


def test_saving_the_latest_does_not_write_through_a_link(saved, model, tmp_path):
    saved.save_step()
    model.weights = torch.zeros(4); saved.save()
    assert f32(tmp_path / "model_step_7.bin") == [1, 2, 3, 4] and f32(tmp_path / "model_latest.bin") == [0] * 4


def test_a_rollback_point_is_written_only_when_there_is_none(saved, model, tmp_path):
    saved.ensure_rollback_point()
    model.weights = torch.zeros(4)
    saved.ensure_rollback_point()
    assert f32(tmp_path / "model_latest.bin") == [1, 2, 3, 4]
    (tmp_path / "engram_latest.bin").write_bytes(b"cut")
    saved.ensure_rollback_point()
    assert f32(tmp_path / "model_latest.bin") == [0] * 4 and f32(tmp_path / "engram_latest.bin") == [5, 6, 7]
