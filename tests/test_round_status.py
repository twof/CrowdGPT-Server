"""/fl/round_status on a bare app."""
import json
import threading
import time
from types import SimpleNamespace
from unittest import mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from crowdgpt_server import bans
from crowdgpt_server.auth.store import UserStore
from crowdgpt_server.geo.dependencies import LiveClients
from crowdgpt_server.model.dependencies import ModelSpec
from crowdgpt_server.model.publication import PublicationState
from crowdgpt_server.model.state import ModelState
from crowdgpt_server.pools.state import PoolState
from crowdgpt_server.public_log import PublicLog
from crowdgpt_server.rounds import router
from crowdgpt_server.rounds.status import RoundStatus
from crowdgpt_server.tasks.requirements import CodecGate, DeltaCodecs
from crowdgpt_server.traffic import ControlPlaneTraffic, Refusals

ME, UID = "ip:203.0.113.77", "3f2b8c1e-9a4d-4e7b-8f10-2c6d5e4a1b90"


class Server:
    def __init__(self, tmp):
        self.round_state = {"current_round": 7, "round_start_time": time.time() - 3600, "round_duration_hours": 4.0, "last_aggregation_time": 0, "participating_clients": {}}
        self.live, self.pools, self.saved = LiveClients(active={}, hardware={}, round_state=self.round_state, config={}), PoolState(), []
        self.codecs, self.model, self.published = CodecGate(DeltaCodecs("sparse", 0.0625, "deprecated", "q4", "prefer")), ModelState(step=100), PublicationState(step=90)
        publog = PublicLog(tmp); self.lock = threading.RLock()
        self.flow = {"streams": 2, "metadata_only": 5}
        self.status = RoundStatus(
            live=self.live, pools=self.pools, model=self.model, spec=ModelSpec("v1.6", {}, 10**9, 0, 1), published=self.published, downloads=mock.Mock(metadata=lambda: None),
            codecs=self.codecs, versions=SimpleNamespace(minimum=""), momentum=mock.Mock(beta=lambda: .5, wte_beta=lambda: 0.),
            average=mock.Mock(decay=lambda: 0., min_dt=lambda: 0., pending=0., updates=0, step=0), queue=SimpleNamespace(waiting=[1, 2, 3]), flow=self.flow, gate=mock.Mock(state=lambda: "gate"),
            anchor=mock.Mock(state=lambda: "anchor"), refusals=Refusals(publog), traffic=ControlPlaneTraffic(self.round_state), publog=publog,
            round_config={"AGGREGATION_COOLDOWN_SEC": 60, "TARGET_SUBMISSION_HOURS": 0.5}, matchmaking={"POOL_SIZE": 2}, persist_round=lambda: self.saved.append(1), shard_lock=self.lock,
            stale_steps=128, upload_steps=64, stale_damp_half_steps=32.0)
        app = FastAPI(); app.state.users, app.state.live_clients, app.state.round_status = UserStore(tmp / "users.json", sessions_per_account=0), self.live, self.status
        app.include_router(router.router)
        self.client = TestClient(app, client=("203.0.113.77", 1))

    def get(self): return self.client.get("/fl/round_status").json()


@pytest.fixture
def server(tmp_path): return Server(tmp_path)


def test_asking_joins_the_round_once(server):
    assert server.get()["clients_in_round"] == 1 and server.get()["clients_in_round"] == 1
    entry = server.round_state["participating_clients"][ME]
    assert entry["submitted"] is False and server.saved == [1] and ME in server.live.active
    entry["submitted"] = True
    assert server.get()["submitted_clients"] == 1


def test_a_client_already_in_the_round_does_not_wait_for_an_aggregation(server):
    server.get(); answered = threading.Event()
    with server.lock:                                   # held for minutes while the weights are updated
        threading.Thread(target=lambda: (server.get(), answered.set()), daemon=True).start()
        assert answered.wait(5)


def test_how_long_a_client_may_train(server):
    out = server.get()
    assert out["round_elapsed_hours"] == pytest.approx(1, abs=.01) and out["max_round_hours"] == pytest.approx(1.5, abs=.01)
    server.round_state["round_start_time"] = time.time() - 3.9 * 3600
    assert server.get()["max_round_hours"] == 4.0
    assert (out["in_cooldown"], out["next_round_ready"]) == (False, False)
    server.round_state["last_aggregation_time"] = time.time() - 30; out = server.get(); assert (out["in_cooldown"], out["next_round_ready"]) == (True, False)
    server.round_state["last_aggregation_time"] = time.time() - 61; out = server.get(); assert (out["in_cooldown"], out["next_round_ready"]) == (False, True)


def test_pools_and_weight_downloads(server):
    for i, status in enumerate(("forming", "training", "training", "completing")): server.pools.by_id[i] = {"status": status}
    server.pools.ready.append({}); out = server.get()
    assert out["matchmaking"] == {"poolSize": 2, "activePools": 4, "formingPools": 1, "trainingPools": 2, "readyPools": 1} and out["onlineQueueDepth"] == 3
    assert out["taskFlow"] == {"streams": 2, "metadataOnly": 5, "bytesPerStream": 2 * 10**9, "taskGB": 4.0, "hfLag": None, "hfStaleSteps": 128}
    server.published.revision = "abc"
    assert server.get()["taskFlow"]["hfLag"] == 10


def test_settings_a_client_reads(server):
    out = server.get()
    assert {k: out[k] for k in ("requiredDeltaCodec", "sparseFrac", "engramCodec", "engramCodecPolicy", "denseDeltaPolicy", "minClientVersion", "objectiveGate", "anchor")} == {
        "requiredDeltaCodec": "sparse", "sparseFrac": 0.0625, "engramCodec": "q4", "engramCodecPolicy": "prefer", "denseDeltaPolicy": "deprecated", "minClientVersion": None,
        "objectiveGate": "gate", "anchor": "anchor"}
    server.status.versions.minimum = "4.13"
    assert server.get()["minClientVersion"] == "4.13"


def test_dense_senders_are_listed_without_their_address_or_account(server):
    server.codecs.dense.mark(ME); server.codecs.dense.mark(f"user:{UID}:dev:laptop")
    out = server.get()
    assert "203.0.113.77" not in json.dumps(out) and UID not in json.dumps(out)
    assert len(out["denseDeltas"]) == 2                 # still counted, just not named


def test_a_banned_client_gets_403(server, monkeypatch):
    monkeypatch.setitem(bans.banned_client_keys, ME, 0)
    assert server.client.get("/fl/round_status").status_code == 403 and server.saved == []
