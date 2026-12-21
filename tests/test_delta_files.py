"""What the server reads back from the delta files it has stored."""
import json
import math
import struct

import numpy as np
import pytest
import torch

from crowdgpt_server.deltas.files import (any_sparse, delta_opt_steps, pool_delta_stats, pool_token_count, read_metadata,
                                          stored_norm)

SIZE = 8


@pytest.fixture
def write(tmp_path):
    def _write(name, block=b"", **meta):
        head = json.dumps(meta).encode()
        path = tmp_path / name
        path.write_bytes(struct.pack("<I", len(head)) + head + block + struct.pack("<I", 0))
        return str(path)
    return _write


def dense(*values):
    return torch.tensor(values, dtype=torch.float32).to(torch.bfloat16).view(torch.int16).numpy().tobytes()


def sparse(idx, values):
    return b"SPK1" + struct.pack("<II", len(idx), SIZE) + np.asarray(idx, dtype="<u4").tobytes() + dense(*values)


def write_sparse(write, name, idx, values, **meta):
    block = sparse(idx, values)
    return write(name, block, baseCodec="sparse", baseBytes=len(block), **meta)


def test_metadata_is_the_header(write):
    assert read_metadata(write("a", nodeKey="user:u1", tokens=5)) == {"nodeKey": "user:u1", "tokens": 5}


def test_an_unreadable_file_has_no_metadata(tmp_path):
    (tmp_path / "short").write_bytes(b"\x01")
    assert read_metadata(str(tmp_path / "short")) is None
    assert read_metadata(str(tmp_path / "missing")) is None


@pytest.mark.parametrize("meta,steps", [(None, None), ({}, None), ({"optimizerSteps": 0}, None), ({"optimizerSteps": "bad"}, None),
                                        ({"optimizerSteps": "63"}, 63)])
def test_optimizer_steps_are_none_when_the_client_did_not_say(meta, steps):
    assert delta_opt_steps(meta) == steps


def test_a_pool_sums_tokens_and_takes_the_most_common_step_count(write):
    paths = [(write(str(i), tokensProcessed=t, optimizerSteps=s), 1.0) for i, (t, s) in enumerate([(10, 2), (20, 2), (30, 8)])]
    assert pool_delta_stats(paths) == {"tokens": 60, "optimizerSteps": 2}


def test_a_pool_token_count_comes_from_the_entry_then_from_its_files(write):
    a, b = write("a", tokensProcessed=10), write("b", tokens=5)
    assert pool_token_count({"tokens": 7, "deltas": [(a, 1.0)]}) == 7
    assert pool_token_count({"deltas": [(a, 0.5), (b, 0.5)]}) == 15
    assert pool_token_count({"tokens": "bad", "deltas": []}) == 0


def test_the_norm_of_a_dense_delta(write):
    path = write("d", dense(3, 4, 0, 0, 0, 0, 0, 0))
    assert stored_norm(path, SIZE) == pytest.approx(5.0)


def test_the_norm_of_a_sparse_delta_reads_only_its_block(write):
    assert stored_norm(write_sparse(write, "s", [1, 5], [3, 4]), SIZE) == pytest.approx(5.0)


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_a_delta_that_is_not_finite_has_norm_zero(write, bad):
    assert stored_norm(write("d", dense(bad, 1, 1, 1, 1, 1, 1, 1)), SIZE) == 0.0
    assert stored_norm(write_sparse(write, "s", [1, 5], [bad, 1]), SIZE) == 0.0


def test_a_cut_or_missing_delta_has_norm_zero(write, tmp_path):
    assert stored_norm(write("cut", dense(1, 1)), SIZE) == 0.0
    assert stored_norm(str(tmp_path / "missing"), SIZE) == 0.0


def test_any_sparse(write, tmp_path):
    d, s = write("d", dense(*[1] * SIZE)), write_sparse(write, "s", [1], [1])
    assert not any_sparse([(d, 1.0)], SIZE)
    assert any_sparse([(d, 0.5), (s, 0.5)], SIZE)
    assert any_sparse([(str(tmp_path / "missing"), 1.0)], SIZE)      # unreadable: never assumed dense
