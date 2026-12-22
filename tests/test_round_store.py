"""Clearing what the last run left behind. Saving and restoring the round is in test_round_restore.py."""
import threading
from types import SimpleNamespace

from crowdgpt_server.geo.dependencies import LiveClients
from crowdgpt_server.model.state import ModelState
from crowdgpt_server.pools.state import PoolState
from crowdgpt_server.rounds.store import RoundStore


def store(orch=None):
    live = LiveClients(active={}, hardware={}, round_state={"current_round": 3, "round_start_time": 1.0, "round_duration_hours": 4.0}, config={})
    return RoundStore(orch, live=live, model=ModelState(step=9), pools=PoolState(), tasks={}, tickets=None, cross_check={}, lock=threading.RLock())


def test_without_an_orchestrator_nothing_is_saved_or_restored():
    rounds = store()
    rounds.save()
    assert rounds.restore() is False and rounds.last_number() is None


def test_a_failing_database_does_not_stop_the_round(caplog):
    def broken(*args, **kwargs): raise OSError("disk full")
    rounds = store(SimpleNamespace(scheduling=SimpleNamespace(save_round=broken, load_round=broken)))
    rounds.save()
    assert rounds.restore() is False
    assert "round state persist failed: disk full" in caplog.text and "restore failed: disk full" in caplog.text


def test_the_number_of_the_last_round():
    assert store(SimpleNamespace(scheduling=SimpleNamespace(load_round=lambda: SimpleNamespace(round=8)))).last_number() == 8
    assert store(SimpleNamespace(scheduling=SimpleNamespace(load_round=lambda: None))).last_number() is None
