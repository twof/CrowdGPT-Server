"""Merging a pool's deltas into one file: the weighted mean of what went in, or nothing changed on disk."""
import json
import os
import struct

import numpy as np
import pytest
import torch

from crowdgpt_server.deltas.files import read_metadata, stored_norm
from crowdgpt_server.deltas.merge import DeltaMerger
from crowdgpt_server.krum_stream import open_delta

SIZE, DIM, BUCKETS = 6, 2, 8


def bf16(values):
    return torch.tensor(values, dtype=torch.float32).to(torch.bfloat16).view(torch.int16).numpy().tobytes()


@pytest.fixture
def merger(tmp_path):
    (tmp_path / "merged").mkdir()
    return DeltaMerger(tmp_path / "merged", model_size=SIZE, engram_dim=DIM, engram_buckets=BUCKETS, drop_cache=lambda path: None)


@pytest.fixture
def write(tmp_path):
    def _write(name, value, rows=(), sparse=False, **meta):
        block = b"SPK1" + struct.pack("<III", 1, SIZE, 0) + bf16([value]) if sparse else bf16([value] * SIZE)
        if sparse: meta.update(baseCodec="sparse", baseBytes=len(block))
        head = json.dumps(meta).encode()
        tail = struct.pack("<I", len(rows)) + np.array([i for i, _ in rows], dtype="<u4").tobytes() + b"".join(bf16(v) for _, v in rows)
        (tmp_path / name).write_bytes(struct.pack("<I", len(head)) + head + block + tail)
        return str(tmp_path / name)
    return _write


def base(path):
    df = open_delta(path, SIZE)
    with open(path, "rb") as f:
        f.seek(df.base_offset)
        return torch.frombuffer(bytearray(f.read(SIZE * 2)), dtype=torch.bfloat16).float().tolist()


def test_the_result_is_the_weighted_mean(merger, write):
    a = write("a", 1.0, rows=[(3, [1.0, 1.0])], tokensProcessed=30, optimizerSteps=63)
    b = write("b", 3.0, rows=[(3, [3.0, 3.0]), (5, [4.0, 4.0])], tokensProcessed=10, optimizerSteps=63)
    merged = merger.merge("p1", [(a, 0.75), (b, 0.25)])
    assert base(merged) == [1.5] * SIZE
    md = read_metadata(merged)
    assert (md["tokens"], md["optimizerSteps"]) == (40, 63)
    assert md["delta_norm"] == pytest.approx(stored_norm(merged, SIZE))
    df = open_delta(merged, SIZE)
    with open(merged, "rb") as f:
        f.seek(df.base_offset + df.base_bytes)
        n, = struct.unpack("<I", f.read(4))
        idx = np.frombuffer(f.read(4 * n), dtype="<u4")
        rows = torch.frombuffer(bytearray(f.read()), dtype=torch.bfloat16).float().view(n, DIM).tolist()
    assert dict(zip(idx.tolist(), rows)) == {3: [1.5, 1.5], 5: [4.0, 4.0]}      # a row's mean is over the clients that sent it
    assert not os.path.exists(a) and not os.path.exists(b)


def test_one_delta_is_returned_as_it_is(merger, write):
    a = write("a", 1.0)
    assert merger.merge("p1", [(a, 1.0)]) == a
    assert merger.merge("p1", []) is None


@pytest.mark.parametrize("other", ["sparse", "cut", "missing"])
def test_a_pool_that_cannot_be_merged_keeps_its_files(merger, write, tmp_path, other):
    a = write("a", 1.0)
    if other == "sparse": b = write("b", 1.0, sparse=True)
    elif other == "missing": b = str(tmp_path / "missing")
    else:
        b = write("b", 1.0)
        with open(b, "r+b") as f: f.truncate(os.path.getsize(b) - 8)
    assert merger.merge("p1", [(a, 0.5), (b, 0.5)]) is None
    assert os.path.exists(a)
    assert list(merger.directory.iterdir()) == []
