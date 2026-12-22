"""The moving average of the weights, kept on disk."""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from crowdgpt_server.model.average import WeightAverage
from crowdgpt_server.model.state import ModelState


@pytest.fixture(autouse=True)
def no_env(monkeypatch):
    for name in ("CROWDGPT_WEIGHT_EMA_DECAY", "CROWDGPT_WEIGHT_EMA_MIN_DT"): monkeypatch.delenv(name, raising=False)


@pytest.fixture
def model():
    return ModelState(step=100, weights=torch.full((24,), 2.0), engram_weights=torch.full((12,), 5.0))


@pytest.fixture
def make(model, tmp_path):
    def build(**kw):
        kw = {"decay": 0.8, "min_dt": 0.0, "online": True, "mem_guard": lambda *_a: True, "free_disk": lambda: 10**12, "disk_reserve": 0,
              "drop_cache": lambda *_a, **_k: None, "chunk": 7, **kw}
        return WeightAverage(tmp_path, model=model, model_size=24, **kw)
    return build


def on_disk(avg):
    return tuple(np.fromfile(p, dtype="<f4") for p in (avg.path, avg.engram_path))


def move(model):
    model.weights.fill_(4.0); model.engram_weights.fill_(9.0)


def test_small_steps_compound_to_one_full_step(make, model):
    avg = make()
    avg.update(1.0, 100)                    # starts from the live weights, so nothing changes yet
    move(model)
    for step in range(101, 105): assert avg.update(0.25, step) == pytest.approx(0.8 ** 0.25)
    w, e = on_disk(avg)
    assert np.allclose(w, 0.8 * 2 + 0.2 * 4) and np.allclose(e, 0.8 * 5 + 0.2 * 9)
    assert (avg.updates, avg.step, avg.pending) == (5, 104, 0.0)


def test_online_waits_until_enough_has_been_applied(make, model):
    avg = make(min_dt=0.5)
    avg.update(0.05, 101); move(model)
    for step in range(102, 110): assert avg.update(0.05, step) is None
    assert np.allclose(on_disk(avg)[0], 2.0) and avg.updates == 0 and avg.pending == pytest.approx(0.45)
    assert avg.update(0.05, 110) == pytest.approx(0.8 ** 0.5)
    assert (avg.updates, avg.pending) == (1, 0.0)


def test_round_mode_never_waits(make):
    assert make(min_dt=0.5, online=False).update(0.05, 101) is not None


def test_a_restart_keeps_the_average_and_its_counters(make, model):
    make().update(1.0, 101)
    move(model)
    booted = make()
    assert booted.load_counters() and (booted.updates, booted.step) == (1, 101)
    unbooted = make()                       # without load_counters, the first update reads them
    unbooted.update(1.0, 102)
    assert unbooted.updates == 2 and np.allclose(on_disk(unbooted)[0], 2.4)


def test_counters_need_a_file_of_the_right_size(make):
    avg = make()
    assert not avg.load_counters()
    np.zeros(5, dtype="<f4").tofile(avg.path)
    assert not avg.load_counters() and not avg.available()


def test_the_average_can_become_the_live_weights(make, model):
    avg = make()
    np.full(24, 2.5, dtype="<f4").tofile(avg.path); np.full(12, 4.25, dtype="<f4").tofile(avg.engram_path)
    avg.path.with_suffix(".meta.json").write_text(json.dumps({"decay": 0.95, "step": 3125, "updates": 59, "pending_dt": 0.25}))
    assert avg.load_counters() and (avg.updates, avg.step, avg.pending) == (59, 3125, 0.25)
    assert avg.available() and avg.copy_to_model() and avg.copy_engram_to_model()
    assert torch.equal(model.weights, torch.full((24,), 2.5)) and torch.equal(model.engram_weights, torch.full((12,), 4.25))


def test_a_missing_engram_average_leaves_the_live_one(make, model):
    avg = make()
    assert not avg.copy_engram_to_model() and torch.equal(model.engram_weights, torch.full((12,), 5.0))
    model.engram_weights = None
    avg.update(1.0, 101)
    assert not avg.copy_engram_to_model() and not avg.engram_path.exists()


@pytest.mark.parametrize("kw", [{"mem_guard": lambda *_a: False}, {"free_disk": lambda: 10}])
def test_no_average_without_memory_or_disk(make, kw):
    avg = make(**kw)
    assert avg.update(1.0, 101) is None and not avg.path.exists()


def test_reset_deletes_it(make):
    avg = make()
    avg.update(1.0, 101); avg.reset()
    assert not list(avg.path.parent.iterdir()) and (avg.updates, avg.step, avg.pending) == (0, 0, 0.0)


def test_settings(make, monkeypatch):
    avg = make(decay=0.95, min_dt=0.5)
    assert (avg.decay(), avg.min_dt()) == (0.95, 0.5)
    for raw, decay, min_dt in (("0", 0.0, 0.0), ("junk", 0.0, 0.5), ("nan", 0.0, 0.0), ("9", 0.9999, 4.0), ("", 0.95, 0.5)):
        monkeypatch.setenv("CROWDGPT_WEIGHT_EMA_DECAY", raw); monkeypatch.setenv("CROWDGPT_WEIGHT_EMA_MIN_DT", raw)
        assert (avg.decay(), avg.min_dt()) == (decay, min_dt), raw


def test_zero_decay_turns_it_off(make, monkeypatch):
    monkeypatch.setenv("CROWDGPT_WEIGHT_EMA_DECAY", "0")
    avg = make()
    assert avg.update(0.5, 101) is None and not avg.path.exists()
