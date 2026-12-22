"""The velocity the outer optimizer carries from one aggregation to the next, and the deltas applied with it."""
import json
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from crowdgpt_server import krum_stream, outer_step
from crowdgpt_server.aggregation.apply import apply_base_deltas
from crowdgpt_server.aggregation.momentum import OuterMomentum

GB = 1024 ** 3


@pytest.fixture(autouse=True)
def no_env(monkeypatch):
    for name in ("CROWDGPT_OUTER_MOMENTUM", "CROWDGPT_WTE_OUTER_MOMENTUM"): monkeypatch.delenv(name, raising=False)


@pytest.fixture
def make(tmp_path):
    def build(**kw):
        kw = {"model_size": 16, "config": {"vocabSize": 4, "dim": 2}, "default": 0.5, "wte_default": 0.0, "cross_check": {"TARGET_LR": 1e-4},
              "step_tokens": 50_000_000, "mem_guard": lambda *_a: True, "free_disk": lambda: 100 * GB, "disk_reserve": 0,
              "drop_cache": lambda *_a, **_k: None, **kw}
        return OuterMomentum(tmp_path / "outer_momentum.f32", **kw)
    return build


def meta(m):
    return json.loads(m.path.with_suffix(".meta.json").read_text())


# ---- settings ----------------------------------------------------------------------

def test_the_environment_overrides_the_defaults(make, monkeypatch):
    m = make()
    assert (m.beta(), m.wte_beta()) == (0.5, 0.0)
    monkeypatch.setenv("CROWDGPT_WTE_OUTER_MOMENTUM", "0.3")
    assert m.wte_beta() == 0.3
    monkeypatch.setenv("CROWDGPT_OUTER_MOMENTUM", "0.75")
    for word in ("inherit", " Same "):
        monkeypatch.setenv("CROWDGPT_WTE_OUTER_MOMENTUM", word)
        assert m.wte_beta() == 0.75


def test_the_embedding_is_separate_only_when_it_is_a_real_part_of_the_model(make):
    assert make().wte_end == 8
    assert make(model_size=8).wte_end == 0
    assert make(config={"vocabSize": 151669, "dim": 1536}).wte_end == 0
    assert make(config={}).wte_end == 0


# ---- the buffer on disk ------------------------------------------------------------

def test_velocity_survives_a_restart_but_not_a_new_schedule(make):
    np.full(16, 42.0, dtype=np.float32).tofile(make().path)     # a file from before the schedule was recorded
    first = make()
    v = first.buffer()
    assert torch.equal(v, torch.zeros(16)) and first.wte_zeroed
    assert first.buffer() is v
    assert meta(first) == {"momentum": 0.5, "target_lr": 1e-4, "online_step_tokens": 50_000_000, "wte_momentum": 0.0}
    v.fill_(3.5); first.flush()

    again = make()
    assert torch.equal(again.buffer(), torch.full((16,), 3.5)) and not again.wte_zeroed

    changed = make(cross_check={"TARGET_LR": 2e-4})
    assert torch.equal(changed.buffer(), torch.zeros(16)) and meta(changed)["target_lr"] == 2e-4


def test_the_embedding_beta_is_recorded_only_when_it_differs(make, monkeypatch):
    monkeypatch.setenv("CROWDGPT_WTE_OUTER_MOMENTUM", "inherit")
    m = make(); m.buffer()
    assert "wte_momentum" not in meta(m)


@pytest.mark.parametrize("kw", [{"mem_guard": lambda *_a: False}, {"free_disk": lambda: 63}, {"free_disk": lambda: GB, "disk_reserve": GB}])
def test_no_buffer_without_memory_or_disk(make, kw):
    m = make(**kw)
    assert m.buffer() is None and not m.path.exists()


def test_reset_forgets_everything(make):
    m = make()
    m.reset()       # nothing there yet
    m.buffer().fill_(1.0)
    m.reset("on reload")
    assert m.velocity is None and not m.wte_zeroed and not list(m.path.parent.iterdir())
    assert torch.equal(m.buffer(), torch.zeros(16))


def test_evict_writes_the_pages_out_and_keeps_the_buffer(make):
    dropped = []
    m = make(drop_cache=lambda path, sync=False: dropped.append((path, sync)))
    v = m.buffer(); v.fill_(2.0)
    m.evict()
    assert dropped == [(m.path, True)]
    assert np.fromfile(m.path, dtype=np.float32).tolist() == [2.0] * 16
    assert torch.equal(v, torch.full((16,), 2.0))


def test_flush_and_evict_without_a_buffer(make):
    make().flush(); make().evict()


# ---- applying deltas with it -------------------------------------------------------

def bf16(v):
    return torch.tensor(v, dtype=torch.float32).to(torch.bfloat16).view(torch.int16).numpy().tobytes()


def delta(path: Path, vals, order=None):
    n = len(vals); extra = {}
    if order is None: block = bf16(vals)
    else:
        block = b"SPK1" + struct.pack("<II", n, n) + np.asarray(order, "<u4").tobytes() + bf16([vals[i] for i in order])
        extra = {"baseCodec": "sparse", "baseBytes": len(block)}
    head = json.dumps({"tokensProcessed": 10, **extra}).encode()
    path.write_bytes(struct.pack("<I", len(head)) + head + block + struct.pack("<I", 0))
    return krum_stream.open_delta(str(path), n)


@pytest.mark.parametrize("wte_mom", [0.0, 0.3])
@pytest.mark.parametrize("order", [None, list(range(16)), list(reversed(range(16)))], ids=["dense", "sorted", "unsorted"])
def test_the_embedding_can_have_its_own_momentum(tmp_path, wte_mom, order):
    lr, dt, mom, end = 0.7, 0.25, 0.7, 8
    w, g = torch.zeros(16), torch.zeros(16)
    if wte_mom == 0.0: g[:end] = 99.0       # stale velocity, which has to go
    w_ref, g_ref = torch.zeros(16), torch.zeros(16)
    state = SimpleNamespace(wte_zeroed=False)
    main, wte = (outer_step.streaming_scales(lr=lr, momentum=b, step_fraction=dt) for b in (mom, wte_mom))
    for step in range(3):
        vals = [0.05 * (step + 1) * ((i % 5) - 2) for i in range(16)]
        df = delta(tmp_path / f"d{step}.bin", vals, order)
        apply_base_deltas(w, g, [("p", df.path, 1.0, df, dt, dt)], 16, lr, 0.0, dt, mom, wte_mom, end, main, wte, state=state)
        d = torch.tensor(vals, dtype=torch.bfloat16).float()
        for part, s, beta in ((slice(end, None), main, mom), (slice(0, end), wte, wte_mom)):
            if beta > 0: w_ref[part] += s["carry"] * g_ref[part]; g_ref[part] *= s["decay"]
            w_ref[part] += s["weight"] * dt * d[part]
            if beta > 0: g_ref[part] += s["buffer"] * dt * d[part]
    assert torch.allclose(w, w_ref, atol=1e-5) and torch.allclose(g, g_ref, atol=1e-5)
    assert state.wte_zeroed == (wte_mom == 0.0)


def test_an_older_outer_step_without_decay_zeroes_the_velocity(tmp_path, caplog):
    df = delta(tmp_path / "d.bin", [1.0] * 4)
    w, g = torch.zeros(4), torch.full((4,), 9.0)
    apply_base_deltas(w, g, [("p", df.path, 1.0, df, 1.0, 1.0)], 4, 1.0, 0.0, 1.0, 0.5, 0.5, 0, {"carry": 0.0, "weight": 1.0, "buffer": -1.0}, None)
    assert "missing 'decay' key" in caplog.text
    assert torch.equal(w, torch.ones(4)) and torch.equal(g, -torch.ones(4))
