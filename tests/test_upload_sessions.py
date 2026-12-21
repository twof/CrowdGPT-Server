"""Which uploads are open, how much room they need, and when they expire."""
import os

import pytest
from fastapi import HTTPException

from crowdgpt_server.uploads import sessions as sessions_module
from crowdgpt_server.uploads.sessions import UploadSessions, valid_upload_id

NOW = 100_000.0
FREE = 1000


@pytest.fixture
def uploads(tmp_path, monkeypatch):
    monkeypatch.setattr(sessions_module.time, "time", lambda: NOW)
    limits = {"MAX_OPEN_UPLOADS": 0, "MIN_FREE_DISK_UPLOAD_BYTES": 100, "DIRECT_UPLOADS_PER_SENDER": 2}
    return UploadSessions(tmp_path, ttl_s=1800, limits=limits, free_bytes=lambda: FREE)


def add(uploads, uid, idle=0, status="open"):
    directory = uploads.directory / uid
    directory.mkdir()
    os.utime(directory, (NOW - idle, NOW - idle))
    uploads.by_id[uid] = {"dir": directory, "status": status, "last_activity": NOW - idle}


@pytest.mark.parametrize("uid, ok", [("a" * 32, True), ("A" * 32, True), ("g" * 32, False), ("a" * 31, False), ("../" + "a" * 29, False), (None, False)])
def test_upload_ids_are_plain_hex(uid, ok):
    assert valid_upload_id(uid) is ok


def test_idle_uploads_expire_with_their_files(uploads):
    add(uploads, "idle", idle=1801); add(uploads, "recent", idle=1799)
    (uploads.directory / "leftover.bin.gz").touch()
    os.utime(uploads.directory / "leftover.bin.gz", (NOW - 1801, NOW - 1801))
    uploads.expire()
    assert list(uploads.by_id) == ["recent"]
    assert [p.name for p in uploads.directory.iterdir()] == ["recent"]


def test_an_upload_being_processed_stays_registered(uploads):
    add(uploads, "busy", idle=5000, status="finalizing")
    uploads.expire()
    assert "busy" in uploads.by_id


def test_only_active_uploads_count_against_the_cap(uploads):
    uploads.limits["MAX_OPEN_UPLOADS"] = 2
    add(uploads, "open"); add(uploads, "quiet", idle=601)
    uploads.check_admission(0)
    add(uploads, "busy", idle=601, status="finalizing")
    with pytest.raises(HTTPException) as e: uploads.check_admission(0)
    assert (e.value.status_code, e.value.headers["Retry-After"]) == (503, "90")


def test_an_upload_needs_twice_its_size_on_disk_above_the_floor(uploads):
    uploads.check_admission((FREE - 100) // 2)
    with pytest.raises(HTTPException) as e: uploads.check_admission(FREE)
    assert (e.value.status_code, e.value.headers["Retry-After"]) == (503, "300")
    uploads.check_space()
    uploads.limits["MIN_FREE_DISK_UPLOAD_BYTES"] = FREE + 1
    with pytest.raises(HTTPException) as e: uploads.check_space()
    assert (e.value.status_code, e.value.headers["Retry-After"]) == (503, "600")


def test_direct_uploads_are_capped_per_sender(uploads):
    assert [uploads.take_direct_slot("a") for _ in range(3)] == [True, True, False]
    assert uploads.take_direct_slot("b") is True
    uploads.give_direct_slot("a")
    assert uploads.take_direct_slot("a") is True
    for sender in ("a", "a", "b"): uploads.give_direct_slot(sender)
    assert uploads.direct == {}
    uploads.limits["DIRECT_UPLOADS_PER_SENDER"] = 0    # no cap
    assert all(uploads.take_direct_slot("a") for _ in range(9))


def test_buffered_bytes_counts_chunk_lists_and_byte_counters(uploads):
    assert uploads.buffered_bytes() == 0
    uploads.by_id.update(legacy={"chunks": [b"a" * 10, b"b" * 7]}, disk={"chunks": 4, "bytes_received": 12345})
    assert uploads.buffered_bytes() == 17 + 12345
