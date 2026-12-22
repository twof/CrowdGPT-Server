"""Reading an uploaded delta: every codec, what is refused, and the file that is stored."""
import io
import math
import struct
from unittest import mock

import numpy as np
import pytest
import torch
from fastapi import HTTPException

from crowdgpt_server import bans, krum_stream
from crowdgpt_server.deltas import engram
from crowdgpt_server.deltas.encoding import BYTES_PER_PARAM
from crowdgpt_server.deltas.files import stored_norm
from crowdgpt_server.deltas.sparse import canonical_sparse, encode_sparse_block, top_k
from crowdgpt_server.krum_stream import open_delta
from crowdgpt_server.tasks.requirements import CodecGate, DeltaCodecs
from crowdgpt_server.uploads.delta import DeltaReader, UploadedDelta

SIZE, DIM, IP = 16, 128, "203.0.113.7"
VALUES = torch.arange(1, SIZE + 1) / 8


@pytest.fixture
def reader(tmp_path_factory, monkeypatch):
    monkeypatch.setattr(bans, "blacklisted_subnets", {})
    monkeypatch.setattr("crowdgpt_server.uploads.delta.ENGRAM_IO_ROWS", 8)
    gate = CodecGate(DeltaCodecs(base="off", sparse_frac=0.25, dense_policy="deprecated", engram="q4", engram_policy="prefer"))
    return DeltaReader(gate, model_size=SIZE, engram_dim=DIM, engram_buckets=1000, limits={"ENGRAM_ROW_NORM_MAX": 10.0}, publog=mock.Mock(),
                       work=tmp_path_factory.mktemp("work"), mem_guard=lambda gb, what: True)


def codecs(reader, **changes): reader.gate.codecs = DeltaCodecs(**{**vars(reader.gate.codecs), **changes})


def raw(values, fmt="bf16"):
    t = torch.as_tensor(values, dtype=torch.float32)
    return {"bf16": lambda: t.to(torch.bfloat16).view(torch.uint16), "fp16": lambda: t.to(torch.float16), "fp32": lambda: t,
            "fp8": lambda: t.to(torch.float8_e4m3fn).view(torch.uint8)}[fmt]().numpy().tobytes()


def read(reader, data, **body):
    delta = UploadedDelta()
    reader.read(io.BytesIO(data), body, delta, "peer", IP)
    return delta


def refused(reader, data, **body):
    delta = UploadedDelta()
    try:
        with pytest.raises(HTTPException) as e: reader.read(io.BytesIO(data), body, delta, "peer", IP)
    finally: delta.discard()
    assert not list(reader.work.iterdir())
    return e.value


def store(delta, path, limit=1e9):
    meta = {"tokensProcessed": 1, "normalized": False, "delta_norm": delta.norm}
    delta.write(path, meta, limit, "peer")
    delta.discard()
    df = open_delta(path, SIZE)
    applied = torch.zeros(SIZE); krum_stream.stream_add_base_delta(applied, df, 1.0)
    return df.meta, applied, krum_stream.read_engram_tail(df, DIM)


def sparse(indices, values):
    block = b"SPK1" + struct.pack("<II", len(indices), SIZE) + np.asarray(indices, "<u4").tobytes() + raw(values)
    return block, {"deltaCodec": "sparse", "baseCodec": "sparse", "baseBytes": len(block)}


@pytest.mark.parametrize("fmt", BYTES_PER_PARAM)
def test_a_dense_delta_is_stored_as_bf16(reader, tmp_path, fmt):
    delta = read(reader, raw(VALUES, fmt), weightFormat=fmt)
    assert delta.norm == delta.submitted_norm == pytest.approx(float(VALUES.norm())) and not delta.deprecated
    meta, applied, tail = store(delta, tmp_path / "d")
    assert torch.equal(applied, VALUES) and not meta["normalized"]
    assert [p.name for p in tmp_path.iterdir()] == ["d"]


@pytest.mark.parametrize("fmt", BYTES_PER_PARAM)
def test_a_dense_delta_above_the_limit_is_scaled(reader, tmp_path, fmt):
    delta = read(reader, raw(VALUES, fmt), weightFormat=fmt)
    meta, applied, _ = store(delta, tmp_path / "d", limit=1.0)
    assert meta["normalized"] and meta["delta_norm"] == 1.0 and meta["unclipped_norm"] == pytest.approx(delta.norm)
    assert stored_norm(tmp_path / "d", SIZE) == pytest.approx(1.0, abs=5e-3)


def test_a_sparse_delta_is_stored_sorted_with_repeats_summed(reader, tmp_path):
    block, body = sparse([5, 1, 5], [0.25, -0.5, 0.5])
    delta = read(reader, block, **body)
    assert delta.norm == pytest.approx(math.hypot(0.75, 0.5))
    meta, applied, _ = store(delta, tmp_path / "d")
    assert (meta["baseCodec"], meta["baseCount"], meta["baseBytes"]) == ("sparse", 2, 12 + 2 * 6)
    assert applied[[1, 5]].tolist() == [-0.5, 0.75] and int((applied != 0).sum()) == 2
    meta, applied, _ = store(read(reader, block, **body), tmp_path / "e", limit=0.1)
    assert meta["normalized"] and meta["delta_norm"] == pytest.approx(0.1) and stored_norm(tmp_path / "e", SIZE) == pytest.approx(0.1, abs=1e-3)


@pytest.mark.parametrize("change, detail", [
    ({"baseBytes": 3}, "Invalid baseBytes"), ({"baseBytes": "x"}, "Invalid baseBytes"), ({"baseBytes": 13 + 6 * SIZE}, "Invalid baseBytes"),
    ({"weightFormat": "fp32"}, "Sparse deltas must be bf16"), ({"baseBytes": 15}, "Invalid sparse delta"), ({"baseCodec": "zip"}, "Unsupported delta codec"),
    ({"deltaCodec": "ngd1"}, "Unsupported delta codec"), ({"weightFormat": "int4"}, "Unsupported format"), ({"engramCodec": "q9"}, "Unsupported engram codec"),
    ({"engramSparseCount": -1}, "Invalid engramSparseCount"), ({"engramSparseCount": 1001}, "Invalid engramSparseCount")])
def test_a_bad_description_is_refused(reader, change, detail):
    block, body = sparse([1], [1.0])
    error = refused(reader, block, **{**body, **change})
    assert error.status_code == 400 and detail in error.detail and not bans.blacklisted_subnets


@pytest.mark.parametrize("indices, values, detail", [([SIZE], [1.0], "Sparse index out of range"), ([], [], "Empty sparse delta")])
def test_a_bad_sparse_block_is_refused(reader, indices, values, detail):
    block, body = sparse(indices, values)
    assert refused(reader, block, **body).detail == detail


def test_not_a_number_bans_the_subnet(reader):
    block, body = sparse([1, 2], [1.0, float("nan")])
    assert refused(reader, block, **body).detail == "Invalid delta (NaN/Inf)"
    assert bans.is_blacklisted(IP)
    bans.blacklisted_subnets.clear()
    assert refused(reader, raw([float("inf")] * SIZE)).detail == "Invalid delta (NaN/Inf)" and bans.is_blacklisted(IP)
    assert refused(reader, raw(VALUES)[:-1]).detail == "Incomplete base delta payload"


def test_a_dense_delta_where_sparse_is_asked(reader, tmp_path):
    codecs(reader, base="sparse")
    delta = read(reader, raw(VALUES))
    assert delta.deprecated and delta.submitted_norm == pytest.approx(float(VALUES.norm()))
    assert delta.norm == pytest.approx(float(VALUES[-4:].norm())) and reader.publog.event.call_args.args == ("dense_deprecated",)
    meta, applied, _ = store(delta, tmp_path / "d")
    assert meta["baseCount"] == 4 and torch.equal(applied[-4:], VALUES[-4:]) and not applied[:-4].any()
    reader.mem_guard = lambda gb, what: False       # no room to reduce it: kept dense
    delta = read(reader, raw(VALUES))
    assert torch.equal(store(delta, tmp_path / "e")[1], VALUES)
    delta.discard()
    codecs(reader, dense_policy="reject")
    error = refused(reader, raw(VALUES))
    assert error.status_code == 426 and error.detail["reason"] == "sparse_delta_required" and error.detail["requires"]["sparseFrac"] == 0.25


# ---- engram rows -------------------------------------------------------------------

def rows(n, codec="q4"):
    torch.manual_seed(99)
    values = torch.randn(n, DIM) * 0.05
    values[0] = 2.0                                 # norm 22.6, above the limit of 10
    tail = engram.encode_engram_q4_rows(values) if codec == "q4" else raw(values)
    return values, np.arange(10, 10 + n, dtype="<u4").tobytes() + tail


@pytest.mark.parametrize("codec", ["q4", "bf16"])
def test_engram_rows_are_read_in_pieces_and_clipped(reader, tmp_path, codec):
    values, tail = rows(20, codec)
    delta = read(reader, raw(VALUES) + tail, hasEngram=True, engramSparseCount=20, **({"engramCodec": "q4"} if codec == "q4" else {}))
    assert delta.engram_codec == codec
    _, _, (indices, stored) = store(delta, tmp_path / "d")
    assert indices.tolist() == list(range(10, 30))
    assert float(stored[0].float().norm()) == pytest.approx(10.0, abs=0.15)
    assert float(torch.nn.functional.cosine_similarity(values[1:].reshape(1, -1), stored[1:].float().reshape(1, -1))) > 0.99
    _, _, (_, scaled) = store(read(reader, raw(VALUES) + tail, hasEngram=True, engramSparseCount=20, engramCodec=codec), tmp_path / "e", limit=float(VALUES.norm()) / 2)
    assert torch.allclose(scaled.float(), stored.float() / 2, atol=1e-2)


def test_bf16_rows_are_refused_only_when_q4_is_required(reader):
    _, tail = rows(4, "bf16")
    codecs(reader, engram_policy="reject")
    error = refused(reader, raw(VALUES) + tail, hasEngram=True, engramSparseCount=4)
    assert error.status_code == 426 and error.detail["reason"] == "engram_q4_required" and "peer" in reader.gate.engram.seen
    assert read(reader, raw(VALUES), engramSparseCount=4).engram_indices is None


def test_bad_engram_rows_are_refused(reader):
    _, tail = rows(2)
    def bad(tail, n=2): return refused(reader, raw(VALUES) + tail, hasEngram=True, engramSparseCount=n, engramCodec="q4").detail
    assert bad(tail[:5]) == bad(tail[:-1]) == "Incomplete engram payload"
    assert bad(np.array([1, 1], "<u4").tobytes() + tail[8:]) == "Duplicate engram indices"
    assert bad(np.array([1, 1000], "<u4").tobytes() + tail[8:]) == "Invalid engram index"
    scale = lambda x: struct.pack("<I", 1) + np.array([x], "<f2").tobytes() + bytes([0x88] * (DIM // 2))
    assert "Negative q4 engram block scale" in bad(scale(-1.0), 1) and not bans.blacklisted_subnets
    assert bad(scale(float("nan")), 1) == "Invalid engram delta (NaN/Inf)" and bans.is_blacklisted(IP)


# ---- sparse blocks -----------------------------------------------------------------

def test_canonical_sparse():
    i, v, unchanged = canonical_sparse(torch.tensor([1, 4]), torch.tensor([1.0, 2.0]))
    assert unchanged and i.tolist() == [1, 4]
    i, v, unchanged = canonical_sparse(torch.tensor([4, 1, 4]), torch.tensor([1.0, 2.0, 3.0]))
    assert not unchanged and i.tolist() == [1, 4] and v.tolist() == [2.0, 4.0]
    assert encode_sparse_block(i, v, SIZE) == b"SPK1" + struct.pack("<IIII", 2, SIZE, 1, 4) + raw([2.0, 4.0])


def test_top_k_keeps_the_largest_and_breaks_ties_by_position(tmp_path):
    room = lambda gb, what: True
    (tmp_path / "d").write_bytes(raw([1.0, -3.0, 1.0, 2.0, 1.0, 0.0]))
    i, v = top_k(tmp_path / "d", 6, 0.6, room)
    assert i.tolist() == [0, 1, 2, 3] and v.tolist() == [1.0, -3.0, 1.0, 2.0]
    assert top_k(tmp_path / "d", 6, 1.0, room) is None and top_k(tmp_path / "d", 7, 0.5, room) is None
    assert top_k(tmp_path / "d", 6, 0.5, lambda gb, what: False) is None and top_k(tmp_path / "gone", 6, 0.5, room) is None
