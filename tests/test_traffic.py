"""The counters behind /fl/round_status: refused requests with their reason, and the bytes of the control routes."""
import asyncio
from types import SimpleNamespace
from unittest import mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.responses import JSONResponse

from crowdgpt_server import traffic
from crowdgpt_server.traffic import ControlPlaneTraffic, Refusals


@pytest.fixture
def refusals(monkeypatch):
    monkeypatch.setattr(traffic, "get_client_key", lambda request: "ip:203.0.113.77")
    return Refusals(mock.Mock(who=lambda key: "anonymous"))


def refuse(refusals, content, path="/fl/task", status=403):
    async def call_next(_request): return JSONResponse(content, status_code=status)
    return asyncio.run(refusals.middleware(SimpleNamespace(url=SimpleNamespace(path=path), headers={"X-Client-Version": "4.0"}), call_next))


def test_a_refusal_is_counted_by_route_status_and_reason(refusals):
    refuse(refusals, {"detail": "Not a member of this pool"}, "/fl/submit/init"); refuse(refusals, {"detail": {"reason": "sparse_delta_required"}}, status=426)
    refuse(refusals, {"detail": {"detail": "x" * 200}}); refuse(refusals, {})
    assert refusals.top() == {"/fl/submit/init|403|Not a member of this pool": 1, "/fl/task|426|sparse_delta_required": 1, "/fl/task|403|" + "x" * 90: 1,
                              "/fl/task|403|None": 1}


def test_successes_and_other_routes_are_not_counted(refusals):
    assert refuse(refusals, {}, status=200).status_code == 200
    refuse(refusals, {"detail": "no"}, "/api/stats")
    assert refusals.top() == {}


def test_a_ban_is_counted_without_the_address_or_account(refusals):
    uid = "3f2b8c1e-9a4d-4e7b-8f10-2c6d5e4a1b90"
    for detail in ("client banned (ip:203.0.113.77)", f"client banned (user:{uid}:dev:laptop)", f"account suspended ({uid})"): refuse(refusals, {"detail": detail})
    assert refusals.top() == {"/fl/task|403|client banned (ip:<hidden>)": 1, "/fl/task|403|client banned (user:<hidden>)": 1, "/fl/task|403|account suspended (<id>)": 1}


def test_the_public_log_gets_the_first_refusal_and_every_25th(refusals):
    for _ in range(50): refuse(refusals, {"detail": "no"})
    assert [c.kwargs["n"] for c in refusals.publog.event.call_args_list] == [1, 25, 50]
    refusals.duplicate("stale_round", "ip:203.0.113.77")
    assert refusals.publog.event.call_args.args == ("duplicate",) and refusals.top()["duplicate|stale_round"] == 1


def test_only_the_most_frequent_are_shown_and_the_rest_is_bounded(refusals):
    refuse(refusals, {"detail": "often"}); refuse(refusals, {"detail": "often"})
    for i in range(256): refuse(refusals, {"detail": f"r{i}"})
    assert len(refusals.counts) == 257 - 64 and len(refusals.top()) == 20
    assert next(iter(refusals.top().items())) == ("/fl/task|403|often", 2)


def test_control_plane_bytes_leave_out_the_objects():
    app, seen = FastAPI(), ControlPlaneTraffic({"current_round": 4})
    app.middleware("http")(seen.middleware)
    for path in ("/fl/submit", "/fl/object/x", "/api/stats"): app.post(path)(lambda: "ok")
    client = TestClient(app)
    for path in ("/fl/submit", "/fl/object/x", "/api/stats"): client.post(path, content=b"12345")
    assert seen.counts == {"requests": 1, "bytesIn": 5, "bytesOut": 4, "round": 4}
