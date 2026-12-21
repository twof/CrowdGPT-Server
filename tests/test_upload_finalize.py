"""Finishing an upload: the chunks become one file, and only its owner can finish it or read the outcome.
The background path is in test_upload_to_aggregation.py."""
import hashlib
from unittest import mock

import pytest
from fastapi import HTTPException

from crowdgpt_server.uploads import finalize as finalize_module
from crowdgpt_server.uploads import owners
from crowdgpt_server.uploads.finalize import UploadFinalizer
from crowdgpt_server.uploads.sessions import UploadSessions

UID = "a" * 32
PARTS = [b"first ", b"second"]
LIMITS = {"MAX_CONCURRENT_UPLOADS": 1, "UPLOAD_SLOT_WAIT_ASYNC_S": 1}


@pytest.fixture
def caller(monkeypatch):
    """Requests here are just the caller's client key, or their account id."""
    monkeypatch.setattr(finalize_module, "get_client_key", lambda request: request)
    monkeypatch.setattr(finalize_module, "get_client_ip", lambda request: "1.1.1.1")
    monkeypatch.setattr(owners, "get_client_key", lambda request: request)
    monkeypatch.setattr(owners, "get_current_user", lambda request, users: users.get(request))


@pytest.fixture
def make(tmp_path, caller):
    def build(*, objects=None, submissions=None, process=None, landed=False, **upload):
        sessions = UploadSessions(tmp_path, ttl_s=1800, limits=LIMITS, free_bytes=lambda: 1 << 40)
        (tmp_path / UID).mkdir()
        for i, part in enumerate(PARTS): (tmp_path / UID / f"part_{i:06d}.bin").write_bytes(part)
        body = b"".join(PARTS)
        sessions.by_id[UID] = {
            "dir": tmp_path / UID, "status": "open", "client_key": "ck", "user_uuid": None, "chunks": 2, "received": {0, 1},
            "total_bytes": len(body), "checksum": hashlib.sha256(body).hexdigest(), "meta": {"taskId": "t"}, **upload}
        return UploadFinalizer(
            sessions, users={"owner": {"uuid": "u1"}, "stranger": {"uuid": "u2"}}, submissions=submissions, objects=objects,
            process=process or (lambda path, ip, key, request, meta, slot_wait_s=None: {"body": open(path, "rb").read(), "key": key}),
            already_submitted=lambda key, task: landed, duplicate_response=lambda reason, key: {"duplicate": reason}, limits=LIMITS)
    return build


def refused(call, *args):
    with pytest.raises(HTTPException) as e: call(*args)
    return e.value.status_code, e.value.detail


def test_chunks_are_joined_processed_and_removed(make, tmp_path):
    submissions = mock.Mock(get_upload_result=mock.Mock(return_value=None))
    finalizer = make(submissions=submissions)
    result = finalizer.finalize("ck", {}, UID)
    assert result == {"body": b"first second", "key": "ck"}
    submissions.complete_upload.assert_called_once_with(UID, result)
    assert finalizer.sessions.by_id == {} and list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("upload, reason", [
    ({"received": {0}}, "Missing chunks"), ({"total_bytes": 5}, "Too large"), ({"total_bytes": 99}, "Size mismatch"),
    ({"checksum": "0" * 64}, "Checksum mismatch")])
def test_a_bad_upload_is_refused_and_can_be_sent_again(make, tmp_path, upload, reason):
    finalizer = make(**upload)
    assert refused(finalizer.finalize, "ck", {}, UID) == (400, reason)
    assert finalizer.sessions.by_id[UID]["status"] == "open"
    assert [p.name for p in tmp_path.iterdir()] == [UID]    # the chunks stay, the joined file does not


def test_an_upload_cannot_be_finalized_twice_at_once(make):
    assert refused(make(status="finalizing").finalize, "ck", {}, UID) == (409, "Upload not open")


def test_a_retry_after_the_upload_is_gone_replays_the_outcome(make):
    finalizer = make(landed=True)
    assert finalizer.finalize("ck", {"taskId": "t"}, "b" * 32) == {"duplicate": "already_submitted"}
    assert refused(finalizer.finalize, "ck", {}, "b" * 32) == (404, "Unknown uploadId")


@pytest.mark.parametrize("upload, caller_id, ok", [
    ({}, "ck", True), ({}, "other", False),
    ({"user_uuid": "u1"}, "owner", True), ({"user_uuid": "u1"}, "stranger", False), ({"user_uuid": "u1"}, "ck", False)])
def test_only_the_owner_can_finish_or_follow_an_upload(make, upload, caller_id, ok):
    finalizer = make(**upload)
    assert finalizer.status(UID, caller_id).status_code == (202 if ok else 404)
    if ok: assert finalizer.finalize(caller_id, {}, UID)["key"] == "ck"
    else: assert refused(finalizer.finalize, caller_id, {}, UID) == (403, "Owner mismatch")


@pytest.mark.parametrize("sent, stored, reason", [
    ("other", True, "object_key_mismatch"), ("granted", False, "object_hash_mismatch"), ("granted", True, None)])
def test_an_object_must_be_the_granted_one_with_the_declared_hash(make, tmp_path, sent, stored, reason):
    (tmp_path / "object").write_bytes(b"from the store")
    objects = mock.Mock(verify_file=mock.Mock(return_value=stored), path_for=lambda key: tmp_path / "object")
    finalizer = make(objects=objects, object_key="granted")
    if reason: assert refused(finalizer.finalize, "ck", {"objectKey": sent}, UID) == (400, {"reason": reason})
    else:
        assert finalizer.finalize("ck", {"objectKey": sent}, UID)["body"] == b"from the store"
        objects.delete.assert_called_once_with("granted")


def test_old_outcomes_are_forgotten(make):
    finalizer = make()
    finalizer.results.update(old={"done": True, "finished_at": 0.0}, failed={"error_status": 503, "finished_at": 0.0}, running={"done": False})
    finalizer.purge()
    assert list(finalizer.results) == ["running"]
