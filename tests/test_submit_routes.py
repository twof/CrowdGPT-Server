"""The submit routes on a bare app: a delta sent in chunks, polled, or sent in one request."""
import hashlib
import threading
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from crowdgpt_server.auth.store import UserStore
from crowdgpt_server.geo.dependencies import LiveClients
from crowdgpt_server.pools.state import PoolState
from crowdgpt_server.uploads import router
from crowdgpt_server.uploads.finalize import UploadFinalizer
from crowdgpt_server.uploads.intake import UploadIntake, UploadLimits
from crowdgpt_server.uploads.lane import UploadLane
from crowdgpt_server.uploads.sessions import UploadSessions

ME = "ip:1.1.1.1"
BODY = b"abcdefghij"
SIZES = UploadLimits(direct_bytes=20, total_bytes=100, chunk_bytes=8, chunks=4, engram_rows=10, require_q4_engram=False)
INIT = {"taskId": "t", "totalBytes": 10, "chunkSize": 4, "chunks": 3, "checksum": hashlib.sha256(BODY).hexdigest(),
        "weightFormat": "bf16", "hasEngram": False, "engramSparseCount": 0}


class Server:
    def __init__(self, tmp_path):
        limits = {"MAX_OPEN_UPLOADS": 0, "MIN_FREE_DISK_UPLOAD_BYTES": 0, "DIRECT_UPLOADS_PER_SENDER": 1,
                  "MAX_CONCURRENT_UPLOADS": 2, "UPLOAD_SLOT_WAIT_ASYNC_S": 1}
        self.processed = []
        self.round_state = {"current_round": 1}
        self.pool = {"status": "training", "clients": [ME]}
        self.sessions = UploadSessions(tmp_path, ttl_s=60, limits=limits, free_bytes=lambda: 1 << 40)
        users = UserStore(tmp_path / "users.json", sessions_per_account=0)
        app = FastAPI()
        app.state.users = users
        app.state.orch = None
        app.state.client_versions = SimpleNamespace(check=lambda request: None)
        app.state.live_clients = LiveClients(active={}, hardware={}, round_state=self.round_state, config={})
        app.state.upload_sessions = self.sessions
        app.state.upload_lane = UploadLane(workers=2)
        app.state.upload_intake = self.intake = UploadIntake(
            self.sessions, sizes=SIZES, tasks={"t": {"poolId": "p"}}, pools=PoolState(by_id={"p": self.pool}), users=users,
            round_state=self.round_state, submissions=None, objects=None)
        app.state.upload_finalizer = UploadFinalizer(
            self.sessions, users=users, submissions=None, objects=None, process=self.process,
            already_submitted=lambda key, task: False, duplicate_response=lambda reason, key: {}, limits=limits)
        app.include_router(router.router)
        self.app = app
        self.me, self.other = self.client("1.1.1.1"), self.client("2.2.2.2")

    def client(self, ip): return TestClient(self.app, client=(ip, 1))

    def process(self, path, ip, key, request, meta, slot_wait_s=None):
        self.processed.append((open(path, "rb").read(), key, meta and meta["taskId"]))
        return {"status": "success"}

    def init(self, client=None, **changes): return (client or self.me).post("/fl/submit/init", json={**INIT, **changes})

    def chunk(self, upload_id, index, body=None, client=None, **headers):
        body = BODY[index * 4:index * 4 + 4] if body is None else body
        return (client or self.me).post("/fl/submit/chunk", params={"uploadId": upload_id, "index": index}, content=body, headers=headers)


@pytest.fixture
def server(tmp_path): return Server(tmp_path)


def test_a_chunked_upload(server):
    upload_id = server.init().json()["uploadId"]
    assert [server.chunk(upload_id, i).json()["receivedChunks"] for i in (2, 0, 1)] == [1, 2, 3]
    assert server.me.post("/fl/submit/finalize", json={"uploadId": upload_id}).json() == {"status": "success"}
    assert server.processed == [(BODY, ME, "t")]
    assert ME in server.app.state.live_clients.active


def test_a_chunked_upload_finished_in_the_background(server):
    upload_id = server.init().json()["uploadId"]
    for i in range(3): server.chunk(upload_id, i)
    assert server.me.post("/fl/submit/finalize", json={"uploadId": upload_id, "async": True}).status_code == 202
    for t in threading.enumerate():
        if t.name.startswith("crowd-finalize"): t.join(10)
    poll = lambda client: client.get("/fl/submit/status", params={"uploadId": upload_id})
    assert (poll(server.me).status_code, poll(server.me).json()) == (200, {"status": "success"})
    assert poll(server.other).status_code == 404


@pytest.mark.parametrize("changes, status, detail", [
    ({"taskId": "gone"}, 404, "Task expired"), ({"totalBytes": 101}, 400, "Invalid totalBytes"),
    ({"chunkSize": 9}, 400, "Invalid chunkSize"), ({"chunks": 5}, 400, "Invalid chunks"),
    ({"chunks": 2}, 400, "Inconsistent chunks/chunkSize/totalBytes"), ({"checksum": "x"}, 400, "Invalid checksum"),
    ({"weightFormat": "int4"}, 400, "Unsupported format: int4"), ({"engramSparseCount": 11}, 400, "Invalid engramSparseCount"),
    ({"engramCodec": "q9"}, 400, "Unsupported engram codec: q9")])
def test_init_refuses_what_cannot_be_a_delta(server, changes, status, detail):
    response = server.init(**changes)
    assert (response.status_code, response.json()["detail"]) == (status, detail)
    assert server.sessions.by_id == {}


def test_only_a_member_of_the_training_pool_can_start_an_upload(server):
    assert server.init(server.other).status_code == 403
    server.pool["status"] = "completing"
    assert server.init().status_code == 403


def test_bf16_engram_is_refused_only_when_q4_is_required(server):
    engram = {"hasEngram": True, "engramSparseCount": 5}
    assert server.init(**engram).status_code == 200
    server.intake.sizes = UploadLimits(**{**vars(SIZES), "require_q4_engram": True})
    assert server.init(**engram).json()["detail"]["reason"] == "engram_q4_required"
    assert server.init(**engram, engramCodec="q4").status_code == 200


def test_chunks_are_held_to_the_declared_sizes(server):
    upload_id = server.init().json()["uploadId"]
    refused = lambda *a, **k: (lambda r: (r.status_code, r.json()["detail"]))(server.chunk(upload_id, *a, **k))
    assert refused(0, b"12345") == (413, "Chunk larger than declared chunkSize")
    assert refused(0, b"") == (400, "Empty chunk")
    assert refused(3, b"1") == (400, "Chunk out of range")
    assert refused(0, **{"X-Chunk-Sha256": "00"}) == (400, "Checksum mismatch")
    assert refused(0, client=server.other) == (403, "Owner mismatch")
    for i in range(2): assert server.chunk(upload_id, i).status_code == 200
    assert refused(2, b"1234") == (413, "Upload larger than declared totalBytes")
    assert server.sessions.by_id[upload_id]["bytes_received"] == 8


def test_nothing_is_accepted_while_a_round_is_aggregated(server):
    server.round_state["is_aggregating"] = True
    for response in (server.init(), server.me.post("/fl/submit", content=BODY), server.me.post("/fl/submit/finalize", json={})):
        assert (response.status_code, response.headers["Retry-After"]) == (503, "120")


def test_a_direct_upload(server):
    assert server.me.post("/fl/submit", content=BODY).json() == {"status": "success"}
    assert server.processed == [(BODY, ME, None)]
    assert server.me.post("/fl/submit", content=b"").status_code == 400
    assert server.me.post("/fl/submit", content=b"x" * 21).status_code == 413
    assert server.sessions.direct == {}
