"""ChunkSchedule: which dataset chunk the next pool trains on, on a real file."""
import threading
from types import SimpleNamespace

import pytest

from crowdgpt_server.dataset.chunks import ChunkSchedule, find_hf_chunks, find_local_chunks
from crowdgpt_server.dataset.state import DatasetState


def make(tmp_path, hf=None, local=None, shuffle=False, fallback=0):
    found = SimpleNamespace(hf=hf, local=local)
    chunks = ChunkSchedule(DatasetState(info={"initialized": False, "totalChunks": 0, "validChunkIndices": []}),
                           lock=threading.RLock(), cache_file=tmp_path / "dataset_info.json",
                           config={"SHUFFLE_CHUNKS": shuffle}, fallback_total=fallback,
                           find_hf=lambda: found.hf, find_local=lambda: found.local)
    return chunks, found


def test_every_chunk_is_handed_out_once_per_epoch(tmp_path):
    chunks, _ = make(tmp_path, hf=[3, 5, 8], shuffle=True)
    chunks.reconcile()
    assert sorted(chunks.take() for _ in range(3)) == [3, 5, 8]
    assert chunks.state.position["epoch"] == 1
    assert sorted(chunks.take() for _ in range(3)) == [3, 5, 8]
    assert chunks.state.stats["epochsCompleted"] == 2
    assert chunks.state.stats["totalShardsProcessed"] == 6


def test_nothing_is_handed_out_before_the_chunks_are_known(tmp_path):
    chunks, found = make(tmp_path)
    assert chunks.ensure_initialized() is False
    assert chunks.take() is None
    found.hf = [0, 1]
    assert chunks.ensure_initialized() is True
    assert chunks.take() == 0


def test_a_restart_continues_after_the_last_chunk_taken(tmp_path):
    before, _ = make(tmp_path, hf=[0, 1, 2, 3], shuffle=True)
    before.reconcile()
    taken = [before.take(), before.take()]

    after, _ = make(tmp_path)    # Hugging Face is down now: the saved list is used
    after.load()
    after.reconcile()
    assert sorted(taken + [after.take(), after.take()]) == [0, 1, 2, 3]


@pytest.mark.parametrize("consumed, expected", [(0, 1), (1, 2)])
def test_recovery_skips_a_chunk_that_was_already_trained(tmp_path, consumed, expected):
    chunks, _ = make(tmp_path, hf=[0, 1, 2])
    chunks.reconcile(); chunks.ensure_permutation(); chunks.take()
    chunks.state.position["consumed_through_pos"] = consumed
    chunks.recover()
    assert chunks.take() == expected


def test_local_files_are_used_without_hugging_face_and_the_fallback_last(tmp_path):
    chunks, found = make(tmp_path, local=[7, 9], fallback=2)
    chunks.reconcile()
    assert chunks.state.info["validChunkIndices"] == [7, 9]
    chunks, _ = make(tmp_path, fallback=2)
    chunks.reconcile()
    assert chunks.state.info["validChunkIndices"] == [0, 1]


def test_finding_chunks():
    api = SimpleNamespace(list_repo_files=lambda repo, repo_type: ["README.md", "data/chunk_12.bin", "chunk_3.bin", "xchunk_4.bin"])
    assert find_hf_chunks(api, "org/data") == [3, 12]
    assert find_hf_chunks(SimpleNamespace(list_repo_files=lambda *a, **k: []), "org/data") is None
    assert find_hf_chunks(SimpleNamespace(), "org/data") is None    # any failure means "unknown"


def test_finding_local_chunks(tmp_path):
    assert find_local_chunks(tmp_path / "chunks") is None
    (tmp_path / "chunks").mkdir()
    assert find_local_chunks(tmp_path / "chunks") is None
    for name in ("chunk_2.bin", "chunk_1.bin", "notes.txt"): (tmp_path / "chunks" / name).touch()
    assert find_local_chunks(tmp_path / "chunks") == [1, 2]
