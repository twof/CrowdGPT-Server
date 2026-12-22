"""Ending rounds: when, what happens to the pools, and what the next round starts with."""
import threading
import time
from types import SimpleNamespace
from unittest import mock

import pytest

from crowdgpt_server.dataset.state import DatasetState
from crowdgpt_server.geo.dependencies import LiveClients
from crowdgpt_server.model.publication import PublicationState
from crowdgpt_server.model.state import ModelState
from crowdgpt_server.pools.state import PoolState
from crowdgpt_server.rounds.watchdog import RoundWatchdog

HOUR = 3600.0


def member(submitted=False, **fields): return {"submitted": submitted, **fields}


@pytest.fixture
def watchdog():
    round_state = {"current_round": 3, "round_start_time": time.time(), "round_duration_hours": 4.0, "participating_clients": {}, "is_aggregating": False}
    model, pools = ModelState(step=9), PoolState()
    dataset = DatasetState()
    dataset.current_shard["consumed"] = False
    w = RoundWatchdog(
        live=LiveClients(active={}, hardware={}, round_state=round_state, config={"IP_TIMEOUT_S": 900}), pools=pools, times=mock.Mock(),
        completion=mock.Mock(), queue=mock.Mock(lock=threading.Lock()), aggregation=mock.Mock(), ratchet=mock.Mock(), checkpoints=mock.Mock(),
        model=model, budget=mock.Mock(seen=0, limit=1.0, estimate=5.0), dataset=dataset, chunks=mock.Mock(), rounds=mock.Mock(), round_log=mock.Mock(),
        status_files=mock.Mock(), uploader=mock.Mock(), published=PublicationState(), config={"LOSS_CHECK_MODE": "off"},
        round_config={"ULTIMATUM_THRESHOLD": 0.9, "ULTIMATUM_TIMEOUT_MIN": 10}, lock=threading.RLock(), mem_guard=lambda gb, what: True,
        online=False, step_tokens=0, hf_enabled=False)
    w.budget.close_round.return_value = (0.5, 100)
    w.uploader.due.return_value = False
    def update(ready): model.step += 1
    w.aggregation.run.side_effect = update
    return w


def end(w, hours=5): w.live.round_state["round_start_time"] = time.time() - hours * HOUR


def ready(w): w.pools.ready.append({"pool_id": "r", "deltas": []})


def closed(w): return w.round_log.close.call_args.args


def test_a_round_that_is_not_over_goes_on(watchdog):
    watchdog.tick()
    assert watchdog.live.round_state["current_round"] == 3 and not watchdog.round_log.close.called and not watchdog.uploader.upload.called


def test_silent_clients_are_dropped_after_a_warning(watchdog):
    end(watchdog, 3.8)
    watchdog.live.active["live"] = time.time()
    clients = watchdog.live.round_state["participating_clients"]
    clients.update(live=member(), silent=member(), done=member(True, ultimatum_sent=True, ultimatum_time=1.0))
    watchdog.tick()
    assert set(clients) == {"live", "silent", "done"}
    assert clients["silent"]["ultimatum_sent"] and not clients["done"]["ultimatum_sent"] and "ultimatum_sent" not in clients["live"]
    clients["silent"]["ultimatum_time"] -= 11 * 60
    watchdog.tick()
    assert set(clients) == {"live", "done"}


def test_the_ready_pools_are_aggregated_and_the_next_round_starts(watchdog):
    end(watchdog); ready(watchdog)
    watchdog.live.round_state["participating_clients"]["a"] = member(True)
    started = watchdog.live.round_state["round_start_time"]
    watchdog.tick()
    state = watchdog.live.round_state
    assert state["current_round"] == 4 and state["participating_clients"] == {} and state["is_aggregating"] is False
    assert time.time() - state["round_start_time"] < 5 and watchdog.pools.ready == []
    entries = [{"pool_id": "r", "deltas": []}]
    watchdog.aggregation.run.assert_called_once_with(entries)
    watchdog.queue.protect.assert_called_once_with(entries); watchdog.queue.release.assert_called_once_with(entries)
    assert closed(watchdog) == (3, True, False, 1) and watchdog.dataset.current_shard["consumed"]
    watchdog.rounds.close.assert_called_once_with(3, started_at=started)
    assert watchdog.rounds.save.called and watchdog.chunks.save.called
    watchdog.status_files.write.assert_called_once_with(push_hf=False)


def test_an_admin_can_end_a_round_early(watchdog):
    watchdog.live.round_state["force_end_at"] = time.time() + 60
    watchdog.tick()
    assert watchdog.live.round_state["current_round"] == 3
    watchdog.live.round_state["force_end_at"] = time.time() - 1
    watchdog.tick()
    assert watchdog.live.round_state["current_round"] == 4 and watchdog.live.round_state["force_end_at"] is None


def test_a_round_does_not_end_while_the_model_is_changing(watchdog):
    end(watchdog); watchdog.live.round_state["is_aggregating"] = True
    watchdog.tick()
    assert watchdog.live.round_state["current_round"] == 3


def test_pools_with_a_delta_are_completed_and_the_others_dropped(watchdog, tmp_path):
    end(watchdog)
    pool = lambda pid, status, **deltas: {"pool_id": pid, "status": status, "clients": [f"{pid}1", f"{pid}2"], "deltas": deltas}
    (tmp_path / "d").write_bytes(b"x")
    pools = [pool("half", "training", half1="d1"), pool("empty", "training"), pool("forming", "forming", forming1=str(tmp_path / "d"))]
    watchdog.pools.by_id.update({p["pool_id"]: p for p in pools})
    watchdog.pools.by_client.update({c: p["pool_id"] for p in pools for c in p["clients"]}, empty2="elsewhere")
    watchdog.tick()
    watchdog.completion.complete.assert_called_once_with(pools[0])
    assert pools[0]["status"] == "completing" and set(watchdog.pools.by_id) == {"half"}
    assert watchdog.pools.by_client == {"half1": "half", "half2": "half", "empty2": "elsewhere"} and not (tmp_path / "d").exists()
    assert [c.args[1] for c in watchdog.times.ended.call_args_list] == ["dropped", "failed"]


def test_an_online_round_counts_when_pools_were_applied_during_it(watchdog):
    watchdog.online = True
    end(watchdog); watchdog.tick()
    assert closed(watchdog) == (3, False, False, 0) and not watchdog.chunks.save.called
    watchdog.budget.seen = 5
    end(watchdog); watchdog.tick()
    assert closed(watchdog) == (4, True, False, 0) and watchdog.chunks.save.called


def test_a_rejected_loss_rolls_back_and_is_not_published(watchdog):
    watchdog.config["LOSS_CHECK_MODE"] = "enforce"; watchdog.hf_enabled = True
    watchdog.ratchet.finish.return_value = False
    end(watchdog); ready(watchdog); watchdog.tick()
    assert watchdog.checkpoints.ensure_rollback_point.called
    watchdog.ratchet.finish.assert_called_once_with(9)
    assert closed(watchdog) == (3, False, True, 1) and watchdog.dataset.current_shard["consumed"]
    assert not watchdog.uploader.upload.called


def test_a_failed_aggregation_starts_the_next_round_and_frees_the_deltas(watchdog, caplog):
    watchdog.aggregation.run.side_effect = RuntimeError("broke")
    end(watchdog); ready(watchdog); watchdog.tick()
    state = watchdog.live.round_state
    assert state["current_round"] == 4 and state["is_aggregating"] is False and watchdog.queue.release.called and watchdog.rounds.save.called
    assert "Aggregation Failed: broke" in caplog.text and not watchdog.round_log.close.called
    assert not watchdog.queue.lock.locked()


def test_the_weights_are_uploaded_between_rounds_when_due(watchdog):
    uploaded = threading.Event()
    watchdog.upload_and_status = uploaded.set
    watchdog.uploader.due.return_value = True
    watchdog.tick()
    assert uploaded.wait(5) and time.time() - watchdog.uploader.last_attempt < 5


def test_an_upload_needs_memory_and_updates_the_status_even_when_it_fails(watchdog, caplog):
    asked = []
    watchdog.mem_guard = lambda gb, what: asked.append((gb, what))
    watchdog.upload_and_status()
    assert asked == [(2.0, "HF weights upload")] and not watchdog.uploader.upload.called
    watchdog.mem_guard = lambda gb, what: True
    watchdog.uploader.upload.side_effect = OSError("no net")
    watchdog.upload_and_status()
    assert "BG HF upload error: no net" in caplog.text
    watchdog.status_files.write.assert_called_once_with(push_hf=True)


def test_an_error_does_not_end_the_loop(watchdog, caplog):
    class Stop(BaseException): pass
    watchdog.check_every_s = watchdog.retry_s = 0
    watchdog.tick = mock.Mock(side_effect=[ValueError("broke"), None, Stop])
    with pytest.raises(Stop): watchdog.run_forever()
    assert watchdog.tick.call_count == 3 and "round_watchdog error: broke" in caplog.text
