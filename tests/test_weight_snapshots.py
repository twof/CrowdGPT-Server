"""Weights that clients download stay fixed while the live model moves on."""
import asyncio
import json
import os
import struct
import threading
import time

import pytest

torch = pytest.importorskip("torch")

from crowdgpt_server.model.snapshots import WeightSnapshots
from crowdgpt_server.model.state import ModelState
from crowdgpt_server.model.streaming import WeightStreams

GB = 1024 ** 3


def bf16(t) -> bytes:
    return t.to(torch.bfloat16).view(torch.uint16).numpy().tobytes()


@pytest.fixture
def model():
    return ModelState(step=100, weights=torch.arange(1, 17, dtype=torch.float32), engram_weights=torch.arange(101, 109, dtype=torch.float32))


def snapshots_for(model, directory, ring_max=1, free_disk=lambda: 100 * GB):
    return WeightSnapshots(directory / "snapshots", model=model, lock=threading.RLock(), ring_max=ring_max, free_disk=free_disk,
                           drop_cache=lambda _x: None, trim_heap=lambda: 0.0)


def streams_for(snapshots, model):
    return WeightStreams(snapshots, model=model, model_size=16, engram_size=8, weights_lock=threading.RLock(), drop_cache=lambda _x: None)


def advance(snapshots, model, step, value):
    model.weights = torch.full((16,), float(value))
    model.step = step
    assert snapshots.publish()


async def body_of(gen):
    chunks = [c async for c in gen]
    n = struct.unpack("<I", chunks[0][:4])[0]
    return json.loads(chunks[0][4:4 + n]), b"".join(chunks[1:])


# ---- the ring ----------------------------------------------------------------------

def test_a_pools_base_step_stays_available_while_the_model_moves_on(model, tmp_path):
    snaps = snapshots_for(model, tmp_path, ring_max=3)
    w100 = bf16(model.weights)
    assert snaps.publish()
    advance(snaps, model, 101, 1); advance(snaps, model, 102, 2)
    pinned = snaps.for_step(100)
    assert pinned.step == 100
    assert open(pinned.model_path, "rb").read() == w100

    advance(snaps, model, 103, 3)       # pushes step 100 out of the ring
    assert sorted(snaps.by_step) == [101, 102, 103] and not snaps.holds(100)
    assert snaps.for_step(100).step == 103


def test_a_reset_drops_the_snapshots_of_later_steps(model, tmp_path):
    snaps = snapshots_for(model, tmp_path, ring_max=3)
    snaps.publish(); advance(snaps, model, 101, 1); advance(snaps, model, 0, 7)
    assert list(snaps.by_step) == [0]
    assert open(snaps.for_step(0).model_path, "rb").read() == bf16(torch.full((16,), 7.0))


def test_a_ring_of_one_keeps_only_the_newest_files(model, tmp_path):
    snaps = snapshots_for(model, tmp_path)
    snaps.publish(); advance(snaps, model, 101, 1)
    assert sorted(p.name.split("_")[1] for p in snaps.directory.iterdir()) == ["s101", "s101"]
    snaps.release()
    assert list(snaps.directory.iterdir()) == [] and not snaps.by_step


def test_releasing_a_larger_ring_keeps_what_pools_may_still_need(model, tmp_path):
    snaps = snapshots_for(model, tmp_path, ring_max=3)
    snaps.publish(); snaps.release()
    model.step = 101
    assert snaps.for_step(100).step == 100
    assert snaps.for_step().step == 101


def test_no_snapshot_without_weights_or_disk_space(model, tmp_path):
    assert snapshots_for(model, tmp_path, free_disk=lambda: GB).for_step() is None
    assert snapshots_for(ModelState(step=1), tmp_path).for_step() is None


def test_sweep_deletes_only_old_files_no_snapshot_uses(model, tmp_path):
    snaps = snapshots_for(model, tmp_path)
    assert snaps.sweep(time.time()) == 0        # no directory yet
    snaps.publish()
    for name in ("left.bf16", "fresh.bf16"): (snaps.directory / name).write_bytes(b"x")
    now = time.time()
    for p in snaps.directory.iterdir():
        if p.name != "fresh.bf16": os.utime(p, (now - 3600, now - 3600))
    assert snaps.sweep(now) == 1
    assert {p.name for p in snaps.directory.iterdir()} == {"fresh.bf16", *(os.path.basename(p) for p in (snaps.current.model_path, snaps.current.engram_path))}


# ---- putting weights back ----------------------------------------------------------

def test_restore_puts_the_weights_of_a_step_back(model, tmp_path):
    snaps = snapshots_for(model, tmp_path)
    weights, engram = model.weights.clone(), model.engram_weights.clone()
    snaps.publish()
    model.weights.mul_(100.0); model.engram_weights.zero_()
    assert not snaps.restore(99)
    assert snaps.restore(100)
    assert torch.equal(model.weights, weights) and torch.equal(model.engram_weights, engram)


def test_restore_refuses_a_missing_or_short_file(model, tmp_path):
    snaps = snapshots_for(model, tmp_path)
    snaps.publish(); path = snaps.by_step[100].model_path
    with open(path, "r+b") as f: f.truncate(10)
    assert not snaps.restore(100)
    os.unlink(path)
    assert not snaps.restore(100)


# ---- downloads ---------------------------------------------------------------------

def test_a_slow_download_survives_an_aggregation(model, tmp_path):
    snaps = snapshots_for(model, tmp_path); streams = streams_for(snaps, model)
    old = bf16(model.weights) + bf16(model.engram_weights)

    async def run():
        slow = streams.stream({"taskId": "t1"}, client_key="c1")
        snap = snaps.current
        header = await slow.__anext__()
        assert json.loads(header[4:])["globalStep"] == 100
        first = await slow.__anext__()
        assert snap.refs == 1 and streams.serving == 1

        model.weights.fill_(99.0); model.engram_weights.fill_(-42.0); model.step = 101
        snaps.release()
        assert snap.evicted and os.path.exists(snap.model_path)
        paths = (snap.model_path, snap.engram_path)

        meta, body = await body_of(streams.stream({"taskId": "t2"}, client_key="c2"))
        assert meta["globalStep"] == 101
        assert body == bf16(model.weights) + bf16(model.engram_weights)

        assert first + b"".join([c async for c in slow]) == old
        assert snap.refs == 0 and not any(os.path.exists(p) for p in paths)
        assert streams.serving == 0

    asyncio.run(run())
    assert streams.steps == {"c1": 100, "c2": 101}
    streams.forget_absent({"c2": 0.0})
    assert streams.steps == {"c2": 101}


def test_an_abandoned_download_lets_go_of_its_snapshot(model, tmp_path):
    snaps = snapshots_for(model, tmp_path); streams = streams_for(snaps, model)

    async def run():
        gen = streams.stream({})
        await gen.__anext__(); await gen.__anext__()
        assert snaps.current.refs == 1
        await gen.aclose()

    asyncio.run(run())
    assert snaps.current.refs == 0 and streams.serving == 0


@pytest.mark.parametrize("fmt,free", [("fp16", 100 * GB), ("bf16", GB)])
def test_without_a_snapshot_the_live_weights_are_sent(model, tmp_path, fmt, free):
    streams = streams_for(snapshots_for(model, tmp_path, free_disk=lambda: free), model)
    meta, body = asyncio.run(body_of(streams.stream({"globalStep": 5}, fmt, "c1")))
    both = torch.cat([model.weights, model.engram_weights])
    assert body == (bf16(both) if fmt == "bf16" else both.half().numpy().tobytes())
    assert meta["globalStep"] == 5 and streams.steps == {}


def test_chunks_are_read_off_the_event_loop(model, tmp_path):
    """A sync generator would hold one request thread for the whole 1.3 GB response."""
    streams = streams_for(snapshots_for(model, tmp_path), model); seen = []
    run = streams._run

    async def spy(fn, *args):
        return await run(lambda: (seen.append(threading.current_thread().name), fn(*args))[1])

    streams._run = spy
    asyncio.run(body_of(streams.stream({})))
    assert seen and all(n.startswith("crowd-bulk") for n in seen)


def test_waiting_for_downloads_is_bounded(model, tmp_path, caplog):
    streams = streams_for(snapshots_for(model, tmp_path), model)
    streams.wait_idle()
    streams.serving = 1
    streams.wait_idle(timeout_s=0.01)
    assert "1 weight stream(s) still open" in caplog.text
