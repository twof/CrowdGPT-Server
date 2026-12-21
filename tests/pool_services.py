"""Builds the real pool services on a test's state, as server.py does on its own.

`ns` is keyed by the names server.py uses; what a test leaves out is empty or a mock."""
from types import SimpleNamespace
from unittest import mock

from crowdgpt_server.dataset.state import DatasetState
from crowdgpt_server.geo.dependencies import LiveClients
from crowdgpt_server.model.state import ModelState
from crowdgpt_server.pools.activation import PoolActivator
from crowdgpt_server.pools.matchmaker import Matchmaker
from crowdgpt_server.pools.rescue import RescueSeats
from crowdgpt_server.pools.state import PoolState
from crowdgpt_server.pools.waiting import WaitingClients


def _pools(ns: dict) -> PoolState:
    return PoolState(by_id=ns.get("pools", {}), by_client=ns.get("client_pool_map", {}))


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
    live = LiveClients(active=ns.get("active_clients", {}), hardware=ns.get("client_hardware", {}),
                       round_state=ns.get("round_state", {}), config=ns.get("FL_CONFIG", {"IP_TIMEOUT_S": 900}))
    return Matchmaker(
        _pools(ns), live, waiting=ns.get("WAITING") or WaitingClients(),
        rescue=ns.get("RESCUE") or mock.Mock(take=lambda *a: None), compat=ns["COMPAT"],
        store=ns.get("POOL_STORE") or mock.Mock(), activate=activate, tasks=ns.get("db", {"tasks": {}})["tasks"],
        matchmaking=ns["MATCHMAKING"], power=ns.get("POWER", {}))
