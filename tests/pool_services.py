"""Builds the real pool services on a test's state, as server.py does on its own."""
from types import SimpleNamespace
from unittest import mock

from crowdgpt_server.pools.rescue import RescueSeats
from crowdgpt_server.pools.state import PoolState
from crowdgpt_server.pools.waiting import WaitingClients


def rescue_seats(ns: dict) -> RescueSeats:
    """`ns` is keyed by the names server.py uses; what a test leaves out is empty or a mock."""
    return RescueSeats(
        PoolState(by_id=ns.get("pools", {}), by_client=ns.get("client_pool_map", {})), ns.get("client_hardware", {}),
        waiting=ns.get("WAITING") or WaitingClients(), model=ns["MODEL"], compat=ns.get("COMPAT"), sizer=ns["SIZER"],
        store=ns.get("POOL_STORE") or mock.Mock(),
        publog=ns.get("PUB") or SimpleNamespace(event=lambda *a, **k: None),
        round_state=ns.get("round_state", {}), cross_check=ns.get("CROSS_CHECK", {}), matchmaking=ns["MATCHMAKING"],
        max_seq_len=ns.get("MODEL_CONFIG", {}).get("maxSeqLen", 2048),
        max_stale_steps=ns.get("CROWDGPT_MAX_STALE_STEPS", 64), round_end_margin_s=ns.get("ROUND_END_MARGIN_S", 300))
