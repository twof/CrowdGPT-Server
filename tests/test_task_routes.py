"""/fl/task, /fl/heartbeat and /fl/task/release on a bare app: real matchmaking and pools, without a model."""
import threading
import time
from types import SimpleNamespace
from unittest import mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from crowdgpt_server import bans
from crowdgpt_server.auth.store import UserStore
from crowdgpt_server.dataset.state import DatasetState
from crowdgpt_server.geo.dependencies import LiveClients
from crowdgpt_server.model.dependencies import ModelSpec
from crowdgpt_server.model.state import ModelState
from crowdgpt_server.pools.compat import Compatibility
from crowdgpt_server.pools.lifecycle import PoolLifecycle
from crowdgpt_server.pools.matchmaker import Matchmaker
from crowdgpt_server.pools.state import PoolState
from crowdgpt_server.pools.waiting import WaitingClients
from crowdgpt_server.tasks import router
from crowdgpt_server.tasks.dispatch import TaskDispatcher
from crowdgpt_server.tasks.payload import TaskPayload
from crowdgpt_server.tasks.requirements import CodecGate, DeltaCodecs

A, B = "ip:1.1.1.1", "ip:2.2.2.2"
HEADERS = {"X-Client-Backend": "CUDA", "X-Client-Batch-Size": "2", "X-Client-Gpu-Name": "RTX 4090", "X-Client-Autocast": "bf16", "X-Client-Optim": "adamw8bit"}
CROSS_CHECK = {"TARGET_LOCAL_STEPS": 500, "TARGET_BATCH_SIZE": 2, "TARGET_ACCUM_STEPS": 8, "TARGET_AUTOCAST": "bf16", "TARGET_OPTIMIZER": "adamw8bit"}
MATCHMAKING = {"POOL_SIZE": 2, "POOL_OVERFLOW_MAX": 0, "STARVED_ADMIT_S": 600, "FORMING_TIMEOUT_S": 1800, "FALLBACK_WAIT_S": 90}


class Server:
    def __init__(self, tmp_path, version="v1.6"):
        self.free, self.time_left, self.hf = 1 << 40, 7200.0, None
        self.round_state = {"current_round": 7, "is_aggregating": False, "last_aggregation_time": 0, "round_duration_hours": 3.0, "participating_clients": {}}
        self.pools, self.tasks, self.model = PoolState(), {}, ModelState(step=100)
        self.live = LiveClients(active={}, hardware={}, round_state=self.round_state, config={"IP_TIMEOUT_S": 900})
        self.users = UserStore(tmp_path / "users.json", sessions_per_account=0)
        self.codecs = DeltaCodecs(base="sparse", sparse_frac=0.0625, dense_policy="deprecated", engram="q4", engram_policy="prefer")
        self.spec = ModelSpec(version=version, config={"maxSeqLen": 2048}, size=16, engram_size=4, engram_dim=2)
        self.dataset = DatasetState(info={"totalChunks": 5, "initialized": True}, position={"epoch": 0})
        self.chunks = mock.Mock(ensure_initialized=lambda: False)
        self.sizer = SimpleNamespace(round_time_left_s=lambda: self.time_left, pool_deadline=lambda pool, now: now + 1000)
        self.compat, self.store, self.times, self.tickets = Compatibility(self.live.hardware, bf16="arch", model_version=version), mock.Mock(), mock.Mock(), mock.Mock(info=lambda k, t: None)
        self.snapshots, self.saved, self.streamed, self.completed = mock.Mock(holds=lambda step: False), [], [], mock.Mock()
        payload = TaskPayload(spec=self.spec, codecs=self.codecs, dataset=self.dataset, dataset_config={"repoId": "r", "subChunkMB": 1, "tokensPerSample": 2049, "tokenBytes": 4},
                              round_state=self.round_state, tasks=self.tasks, model=self.model, cross_check=CROSS_CHECK, sizer=self.sizer, compat=self.compat, store=self.store,
                              snapshots=self.snapshots, downloads=SimpleNamespace(metadata=lambda step=None: self.hf), tickets=self.tickets)
        self.payload = payload
        waiting = WaitingClients()
        matchmaker = Matchmaker(self.pools, self.live, waiting=waiting, rescue=mock.Mock(take=lambda *a: None), compat=self.compat, store=self.store,
                                activate=self.activate, tasks=self.tasks, matchmaking=MATCHMAKING, power={"SOLO_ENABLED": True, "JOIN_ANY_POOL": False})
        lifecycle = PoolLifecycle(self.pools, self.live, rescue=mock.Mock(open=lambda *a: False), activate=self.activate, store=self.store, times=self.times, publog=mock.Mock(),
                                  tasks=self.tasks, matchmaking=MATCHMAKING, cross_check=CROSS_CHECK, model_version=version, complete=self.completed)
        self.dispatcher = TaskDispatcher(
            live=self.live, pools=self.pools, users=self.users, dataset=self.dataset, chunks=self.chunks, sizer=self.sizer, lifecycle=lifecycle, matchmaker=matchmaker,
            times=self.times, tickets=self.tickets, payload=payload, limits={"MIN_FREE_DISK_TASK_BYTES": 10, "MAX_TOKENS_PER_SEC": 1e6}, round_config={"AGGREGATION_COOLDOWN_SEC": 60},
            matchmaking=MATCHMAKING, free_disk=lambda: self.free, persist_round=lambda: self.saved.append(1), shard_lock=threading.RLock(), shortest_s=900, hub_only=False)
        app = FastAPI()
        for name, service in dict(users=self.users, orch=None, client_versions=SimpleNamespace(check=lambda r: None), live_clients=self.live, model_spec=self.spec, model=self.model,
                                  codec_gate=CodecGate(self.codecs), pool_times=self.times, tasks=self.dispatcher, pool_lifecycle=lifecycle, pool_completion=self.completed,
                                  weight_streams=SimpleNamespace(stream=self.stream, steps={A: 1})).items(): setattr(app.state, name, service)
        app.include_router(router.router)
        self.app = app
        self.a, self.b = TestClient(app, client=("1.1.1.1", 1)), TestClient(app, client=("2.2.2.2", 1))

    def activate(self, pool):
        pool.update(status="training", task_id=f"task_{pool['pool_id']}", chunk_idx=3, target_seed=9, target_steps=200, target_autocast="bf16", activated_at=time.time(), base_step=100)
        self.tasks[pool["task_id"]] = {"poolId": pool["pool_id"], "round": 7, "createdAt": 1234, "baseStep": 100}
        return True

    async def stream(self, metadata, fmt, client_key, target_step=None):
        self.streamed.append((metadata["taskId"], fmt, client_key, target_step)); yield b"weights"

    def ask(self, client=None, query="?skip_weights=1", **headers): return (client or self.a).get("/fl/task" + query, headers={**HEADERS, **headers})

    def paired(self): self.ask(self.a); return self.ask(self.b), self.ask(self.a)


@pytest.fixture
def server(tmp_path): return Server(tmp_path)


def test_two_alike_clients_get_the_same_task(server):
    first = server.ask()
    assert first.headers["X-Status"] == "wait" and first.json()["message"] == "Matching pool (1/2)"
    assert first.headers["X-Pool-Id"] == first.json()["poolId"] and first.headers["X-Pool-Fill"] == "1"
    b, a = server.ask(server.b), server.ask()
    assert a.json()["taskId"] == b.json()["taskId"] == a.headers["X-Task-Id"]
    assert (a.headers["X-Round"], a.headers["X-Global-Step"], a.headers["X-Pool-Id"]) == ("7", "100", first.headers["X-Pool-Id"])
    assert [r.json()["crossCheck"]["cohortPosition"] for r in (a, b)] == [0, 1]
    server.tickets.issue.assert_called_with(A, a.json()["taskId"])
    assert server.live.hardware[A]["gpu"] == "RTX 4090" and A in server.live.active


def test_getting_a_task_joins_the_round_and_clears_an_ultimatum(server):
    server.paired()
    entry = server.round_state["participating_clients"][A]
    assert entry["submitted"] is False and entry["poolId"] in server.pools.by_id and len(server.saved) == 2
    entry.update(ultimatum_sent=True, poolId="old"); server.ask()
    assert entry["ultimatum_sent"] is False and entry["poolId"] in server.pools.by_id and len(server.saved) == 2


@pytest.mark.parametrize("change,message", [
    (lambda s: s.round_state.update(is_aggregating=True), "Server aggregating"),
    (lambda s: setattr(s, "free", 9), "Server storage full"),
    (lambda s: s.round_state.update(last_aggregation_time=time.time()), "Aggregating, wait"),
    (lambda s: setattr(s, "time_left", 899.5), "Round 7 closes in 899s, too short"),
    (lambda s: s.dataset.info.update(initialized=False), "Waiting for dataset chunks"),
])
def test_when_there_is_nothing_to_hand_out_the_client_waits(server, change, message):
    change(server)
    answer = server.ask()
    assert answer.status_code == 200 and answer.headers["X-Status"] == "wait" and answer.json()["message"].startswith(message)
    assert server.pools.by_id == {}


def test_a_member_of_a_running_pool_gets_its_task_at_the_end_of_the_round(server):
    server.paired(); server.time_left = 10
    assert "taskId" in server.ask().json()


def test_a_banned_client_gets_nothing(server, monkeypatch):
    server.paired(); task = next(iter(server.tasks))
    monkeypatch.setitem(bans.banned_client_keys, A, 0)
    assert server.ask().status_code == 403
    assert server.a.get("/fl/heartbeat").json() == server.a.post("/fl/task/release", params={"taskId": task}).json() == {"status": "blocked"}


def test_a_power_user_trains_alone_at_once(server):
    server.users.is_power = lambda uid: True
    assert "taskId" in server.ask().json()


def test_a_client_without_the_required_model_version_must_update(tmp_path):
    assert Server(tmp_path, version="v1.7").ask().headers["X-Required-Model-Version"] == "v1.7"


def test_the_weights_come_with_the_task_unless_the_client_skips_them(server):
    server.paired(); flow = server.dispatcher.flow
    assert flow == {"streams": 0, "metadata_only": 2} and server.app.state.weight_streams.steps == {}
    answer = server.ask(query="?format=fp16")
    assert answer.content == b"weights" and answer.headers["content-type"] == "application/octet-stream"
    assert server.streamed == [(answer.headers["X-Task-Id"], "fp16", A, 100)] and flow["streams"] == 1
    server.dispatcher.hub_only = True
    assert server.ask(query="").json()["message"].startswith("Direct coordinator weight streaming disabled") and flow["streams"] == 1


def test_the_payload_names_the_step_of_the_weights_the_client_will_get(server):
    server.paired(); pool = next(iter(server.pools.by_id.values()))
    server.model.step = 130
    assert server.payload.build(pool, A)["globalStep"] == 130                   # nothing older is kept: the live weights
    server.snapshots.holds = lambda step: step == 100
    assert server.payload.build(pool, A)["globalStep"] == 100
    server.hf = {"source": "hf", "step": 96}
    built = server.payload.build(pool, A)
    assert built["globalStep"] == 96 and built["weights"] == server.hf and pool["weight_step"] == 96
    server.hf = None; server.payload.build(pool, A)
    assert pool["weight_step"] == 96                                             # the oldest weights a member trained from


def test_the_payload_of_a_pool(server):
    server.paired(); pool = next(iter(server.pools.by_id.values()))
    built = server.payload.build(pool, B); cross = built["crossCheck"]
    assert built["createdAt"] == 1234 and "ticket" not in built and built["weights"]["source"] == "coordinator"
    assert (cross["targetSeed"], cross["targetLocalSteps"], cross["targetLr"], cross["targetWarmupSteps"], cross["targetOptimizer"]) == (9, 200, 1e-4, 0, "adamw8bit")
    assert (cross["targetDeltaCodec"], cross["targetSparseFrac"], cross["targetEngramCodec"]) == ("sparse", 0.0625, "q4")
    assert cross["deadlineInS"] in (999, 1000) and "targetDeltaNetKernel" not in cross
    pool.update(target_deltanet_kernel="fla"); assert server.payload.build(pool, B)["crossCheck"]["targetDeltaNetKernel"] == "fla"
    pool.update(target_autocast="fp32"); assert server.payload.build(pool, B)["crossCheck"]["targetDeltaNetKernel"] == "torch"
    server.tickets.info = lambda key, task: {"for": [key, task]}
    assert server.payload.build(pool, B)["ticket"] == {"for": [B, pool["task_id"]]}


def test_a_heartbeat_says_whether_the_task_is_still_wanted(server):
    server.paired(); task = next(iter(server.tasks))
    server.live.hardware[A]["last_seen"] = 0
    assert server.a.get("/fl/heartbeat").json() == {"status": "ok"} and server.live.hardware[A]["last_seen"] > 0
    assert server.a.get("/fl/heartbeat", params={"taskId": task}).json() == {"status": "ok", "task": "active"}
    assert server.a.get("/fl/heartbeat", params={"taskId": "x"}).json() == {"status": "ok", "task": "gone"}


def test_a_client_can_give_its_task_back_until_it_has_submitted(server):
    server.paired(); task, pool = next(iter(server.tasks)), next(iter(server.pools.by_id.values()))
    release = lambda client, task_id: client.post("/fl/task/release", params={"taskId": task_id})
    assert release(server.a, "x").json() == {"status": "ok", "released": False}
    pool["deltas"][A] = "delta"
    assert (release(server.a, task).status_code, release(server.a, task).json()["detail"]) == (409, "already_submitted")
    assert release(server.b, task).json() == {"status": "ok", "released": True}
    server.completed.spawn.assert_called_once_with(pool)                         # the last one it waited for has left
