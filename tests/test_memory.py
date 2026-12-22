"""How much memory is left, and giving freed memory back.

A round boundary allocates and drops several full-model buffers (delta read, checkpoint save).
CPython frees them, glibc keeps the arena, and VmRSS climbs a few GB per round with a flat live
heap until a 2.5 GB model runs out of memory after three rounds.
"""
import logging
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from crowdgpt_server import memory
from crowdgpt_server.pools.state import PoolState

GB = 1024 ** 3


def write(directory, **files):
    directory.mkdir(parents=True, exist_ok=True)
    for name, text in files.items(): (directory / name.replace("__", ".")).write_text(str(text))


@pytest.fixture
def cgroup(tmp_path, monkeypatch):
    root = tmp_path / "cgroup"; root.mkdir()
    monkeypatch.setattr(memory, "CGROUP_DIR", str(root)); monkeypatch.setattr(memory, "PROC_CGROUP", str(tmp_path / "self"))
    return root


def test_rss_is_plausible():
    assert 1.0 < memory.rss_mb() < 1024 * 1024


def test_no_cgroup_means_no_limit(cgroup):
    assert memory.cgroup_available_gb() is None


def test_the_tightest_cgroup_v2_limit_counts(cgroup, tmp_path):
    (tmp_path / "self").write_text("0::/docker/abc\n")
    write(cgroup / "docker" / "abc", memory__max="max", memory__current=1)
    write(cgroup / "docker", memory__max=8 * GB, memory__current=5 * GB, memory__stat=f"anon 1\ninactive_file {2 * GB}\n")
    write(cgroup, memory__max=64 * GB, memory__current=1 * GB)
    assert memory.cgroup_available_gb() == 5.0          # 8 GB, less 5 GB in use of which 2 GB can be reclaimed


def test_a_cgroup_v1_limit_counts(cgroup):
    write(cgroup / "memory", memory__limit_in_bytes=4 * GB, memory__usage_in_bytes=3 * GB, memory__stat=f"inactive_file 5\ntotal_inactive_file {GB}\n")
    assert memory.cgroup_available_gb() == 2.0
    write(cgroup / "memory", memory__limit_in_bytes=1 << 62)
    assert memory.cgroup_available_gb() is None


def test_what_is_available_is_the_smallest_limit(monkeypatch):
    monkeypatch.setattr(memory, "psutil", SimpleNamespace(virtual_memory=lambda: SimpleNamespace(available=9 * GB)))
    monkeypatch.setattr(memory, "cgroup_available_gb", lambda: 7.2); monkeypatch.setattr(memory, "rss_mb", lambda: 5120.0)
    monkeypatch.setenv("CROWDGPT_MEM_LIMIT_GB", "12")
    assert memory.available_gb() == pytest.approx(7.0)
    monkeypatch.setenv("CROWDGPT_MEM_LIMIT_GB", "0")
    assert memory.available_gb() == pytest.approx(7.2)
    monkeypatch.setattr(memory, "cgroup_available_gb", lambda: None)
    assert memory.available_gb() == pytest.approx(9.0)


def test_the_guard_says_what_was_skipped(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(memory, "available_gb", lambda: 2.0)
    assert memory.mem_guard(1.5, "upload") and not memory.mem_guard(2.5, "merge")
    assert "'merge' needs ~2.5 GB, only 2.0 GB free" in caplog.text


@pytest.mark.parametrize("sync", [False, True])
def test_the_page_cache_of_a_file_is_dropped(tmp_path, monkeypatch, sync):
    calls = []
    monkeypatch.setattr(memory, "os", SimpleNamespace(posix_fadvise=lambda fd, *a: calls.append(("drop", *a)), POSIX_FADV_DONTNEED=4,
                                                      fdatasync=lambda fd: calls.append(("sync",))))
    (tmp_path / "f").write_bytes(b"x")
    expected = [("sync",)] * sync + [("drop", 0, 0, 4)]
    memory.drop_page_cache(tmp_path / "f", sync=sync); assert calls == expected
    with open(tmp_path / "f") as f: memory.drop_page_cache(f.fileno(), sync=sync)
    assert calls == expected * 2
    memory.drop_page_cache(tmp_path / "missing", sync=sync); assert calls == expected * 2


def test_trimming_does_not_grow_the_process():
    monitor = memory.MemoryMonitor(PoolState())
    blob = torch.zeros(64 * 1024 * 1024 // 4)
    touched = memory.rss_mb()
    del blob
    # Best effort: malloc may already have returned the arena.
    assert 1.0 < monitor.trim_heap() <= touched + 8.0


def test_the_report_names_what_holds_memory(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    rss = iter([100.0, 150.0]); monkeypatch.setattr(memory, "rss_mb", lambda: next(rss)); monkeypatch.setattr(memory, "available_gb", lambda: 3.0)
    monitor = memory.MemoryMonitor(PoolState(by_id={"p": {}}))
    assert monitor.report("boot") == 100.0
    monitor.watch(uploads=SimpleNamespace(by_id={"u": {}, "v": {}}, buffered_bytes=lambda: 3 * 1024 * 1024),
                  snapshots=SimpleNamespace(by_step={7: "x"}), streams=SimpleNamespace(serving=4))
    assert monitor.report("trim") == 150.0
    assert "memory trim: RSS 150 MB (delta +50 MB), avail=3.0 GB, uploads=2 buffered=3 MB, pools=1, snaps=1, serving=4" in caplog.text


def test_every_collection_is_followed_by_a_trim():
    bare = []
    for path in Path(memory.__file__).parent.rglob("*.py"):
        lines = path.read_text(encoding="utf-8").splitlines()
        bare += [f"{path.name}:{i + 1}" for i, line in enumerate(lines) if "gc.collect()" in line and not re.search(r"trim_heap\(\)", " ".join(lines[i:i + 2]))]
    assert not bare
