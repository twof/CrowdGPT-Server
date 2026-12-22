"""Builds the real pool services on a test's state, as server.py does on its own.

`ns` is keyed by the names server.py uses; what a test leaves out is empty or a mock."""
from types import SimpleNamespace
from unittest import mock

from crowdgpt_server.aggregation.queue import AggregationQueue
from crowdgpt_server.dataset.state import DatasetState
from crowdgpt_server.geo.dependencies import LiveClients
from crowdgpt_server.model.dependencies import ModelSpec
from crowdgpt_server.model.state import ModelState
from crowdgpt_server.pools.activation import PoolActivator
from crowdgpt_server.pools.completion import PoolCompletion
from crowdgpt_server.pools.lifecycle import PoolLifecycle
from crowdgpt_server.pools.matchmaker import Matchmaker
from crowdgpt_server.pools.rescue import RescueSeats
from crowdgpt_server.pools.state import PoolState
from crowdgpt_server.pools.waiting import WaitingClients
from crowdgpt_server.tasks.payload import TaskPayload
from crowdgpt_server.tasks.requirements import DeltaCodecs


def _pools(ns: dict) -> PoolState:
    return PoolState(by_id=ns.get("pools", {}), by_client=ns.get("client_pool_map", {}))


def _live(ns: dict) -> LiveClients:
    return LiveClients(active=ns.get("active_clients", {}), hardware=ns.get("client_hardware", {}),
                       round_state=ns.get("round_state", {}), config=ns.get("FL_CONFIG", {"IP_TIMEOUT_S": 900}))


def _publog(ns: dict):
    return ns.get("PUB") or SimpleNamespace(event=lambda *a, **k: None)


def rescue_seats(ns: dict) -> RescueSeats:
    return RescueSeats(
        _pools(ns), ns.get("client_hardware", {}),
        waiting=ns.get("WAITING") or WaitingClients(), model=ns["MODEL"], compat=ns.get("COMPAT"), sizer=ns["SIZER"],
        store=ns.get("POOL_STORE") or mock.Mock(), publog=_publog(ns),
        round_state=ns.get("round_state", {}), cross_check=ns.get("CROSS_CHECK", {}), matchmaking=ns["MATCHMAKING"],
        max_seq_len=ns.get("MODEL_CONFIG", {}).get("maxSeqLen", 2048),
        max_stale_steps=ns.get("CROWDGPT_MAX_STALE_STEPS", 64), round_end_margin_s=ns.get("ROUND_END_MARGIN_S", 300))


def activator(ns: dict) -> PoolActivator:
    return PoolActivator(
        ns["client_hardware"], round_state=ns["round_state"], tasks=ns["db"]["tasks"], dataset=ns.get("DATASET") or DatasetState(),
        chunks=ns["CHUNKS"], compat=ns["COMPAT"], sizer=ns["SIZER"], store=ns.get("POOL_STORE") or mock.Mock(),
        publog=_publog(ns), model=ns.get("MODEL") or ModelState(), cross_check=ns["CROSS_CHECK"],
        keep_snapshot=ns.get("keep_snapshot"))


def matchmaker(ns: dict, activate=None) -> Matchmaker:
    return Matchmaker(
        _pools(ns), _live(ns), waiting=ns.get("WAITING") or WaitingClients(),
        rescue=ns.get("RESCUE") or mock.Mock(take=lambda *a: None), compat=ns["COMPAT"],
        store=ns.get("POOL_STORE") or mock.Mock(), activate=activate, tasks=ns.get("db", {"tasks": {}})["tasks"],
        matchmaking=ns["MATCHMAKING"], power=ns.get("POWER", {}))


def lifecycle(ns: dict, activate=None) -> PoolLifecycle:
    return PoolLifecycle(
        _pools(ns), _live(ns), rescue=ns.get("RESCUE") or mock.Mock(open=lambda *a: False), activate=activate,
        store=ns.get("POOL_STORE") or mock.Mock(), times=ns.get("POOL_TIMES") or mock.Mock(), publog=_publog(ns),
        tasks=ns.get("db", {"tasks": {}})["tasks"], matchmaking=ns.get("MATCHMAKING", {"POOL_SIZE": 2}),
        cross_check=ns.get("CROSS_CHECK", {}), model_version=ns.get("MODEL_VERSION", "v1.6"),
        complete=ns.get("complete") or mock.Mock())


def aggregation_queue(pools: PoolState, apply, *, scheduling=None, model=None, wait_idle=lambda: None, max_batch=8) -> AggregationQueue:
    return AggregationQueue(pools, scheduling=scheduling, model=model or ModelState(), apply=apply, wait_idle=wait_idle, max_batch=max_batch)


def task_payload(ns: dict, *, hf=None) -> TaskPayload:
    """`hf` is what Hugging Face can serve; without it the client gets the live weights."""
    return TaskPayload(
        spec=ModelSpec(version="v1.6", config={"maxSeqLen": 2048}, size=1, engram_size=1, engram_dim=1),
        codecs=DeltaCodecs(base="sparse", sparse_frac=0.01, dense_policy="deprecated", engram="q4", engram_policy="prefer"),
        dataset=DatasetState(info={"totalChunks": 1}, position={"epoch": 0}),
        dataset_config={"repoId": "r", "subChunkMB": 1, "tokensPerSample": 2049, "tokenBytes": 4},
        round_state={"current_round": 7, "round_duration_hours": 3}, tasks=ns.get("db", {"tasks": {}})["tasks"], model=ns["MODEL"],
        cross_check=ns["CROSS_CHECK"], sizer=ns["SIZER"], compat=ns.get("COMPAT"), store=ns.get("POOL_STORE") or mock.Mock(),
        snapshots=mock.Mock(holds=lambda step: False), downloads=mock.Mock(metadata=lambda step=None: hf), tickets=mock.Mock(info=lambda key, task: None))


def completion(pools: PoolState, queue: AggregationQueue, survivors, *, online=True, times=None, merger=None) -> PoolCompletion:
    """`survivors(pool)` stands in for the cross-check: the (path, weight) pairs that passed."""
    return PoolCompletion(
        pools, cross_checks=mock.Mock(run=survivors), verdicts=mock.Mock(), merger=merger or mock.Mock(), queue=queue, store=mock.Mock(),
        times=times or mock.Mock(), publog=mock.Mock(), online=online, model_size=16, cross_check={"TARGET_BATCH_SIZE": 2},
        power={"SOLO_WEIGHT": 0.5})
