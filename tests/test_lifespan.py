"""Starting the server on what the last run left, and saving it when it stops."""
import asyncio
import time
from types import SimpleNamespace
from unittest import mock

import pytest

from crowdgpt_server.geo.dependencies import LiveClients
from crowdgpt_server.lifespan import ServerLifespan
from crowdgpt_server.model.state import ModelState
from crowdgpt_server.pools.state import PoolState


@pytest.fixture
def server(tmp_path, monkeypatch):
    dirs = {name: tmp_path / name for name in ("deltas", "upload_dir", "work", "snapshots")}
    for d in dirs.values(): d.mkdir()
    s = ServerLifespan(
        chunks=mock.Mock(), users=mock.MagicMock(db={"users": {"u": {}}}), checkpoints=mock.Mock(), ratchet=mock.Mock(), model=ModelState(step=9),
        initialize_model=mock.Mock(), snapshots=mock.Mock(directory=dirs["snapshots"]), momentum=mock.Mock(), countries=mock.Mock(), rounds=mock.Mock(),
        live=LiveClients(active={}, hardware={}, round_state={"current_round": 1, "round_start_time": 0.0, "round_duration_hours": 4.0}, config={}),
        pools=PoolState(), queue=mock.Mock(in_use={}), average=mock.Mock(), uploader=mock.Mock(), status_files=mock.Mock(), publog=mock.Mock(),
        round_config={"MAX_ROUND_HOURS": 3.0}, boot_log=mock.Mock(), deltas=dirs["deltas"], upload_dir=dirs["upload_dir"], work=dirs["work"])
    s.rounds.restore.return_value = False
    s.rounds.last_number.return_value = None
    s.queue.restore.return_value = 0
    s.exit_hooks = []
    # Only this server's hook: atexit is shared with everything else in the process.
    monkeypatch.setattr("crowdgpt_server.lifespan.atexit", SimpleNamespace(register=s.exit_hooks.append, unregister=s.exit_hooks.remove))
    return s


def test_a_new_round_never_reuses_a_number(server):
    asyncio.run(server.start())
    assert server.live.round_state["current_round"] == 10
    server.rounds.last_number.return_value = 30
    server.pools.ready.append({}); server.pools.by_id["p"] = {}; server.pools.by_client["c"] = "p"
    asyncio.run(server.start())
    state = server.live.round_state
    assert state["current_round"] == 31 and time.time() - state["round_start_time"] < 5 and state["round_duration_hours"] == 3.0
    assert not server.pools.ready and not server.pools.by_id and not server.pools.by_client


def test_a_restored_round_goes_on_with_the_configured_duration(server):
    server.rounds.restore.return_value = True
    (server.deltas / "delta_a.bin").write_bytes(b"x")
    asyncio.run(server.start())
    assert server.live.round_state == {"current_round": 1, "round_start_time": 0.0, "round_duration_hours": 3.0}
    assert server.rounds.save.called and (server.deltas / "delta_a.bin").exists()


def test_leftovers_are_cleared(server):
    queued = server.deltas / "queued.bin"
    server.queue.in_use = {str(queued): 1}
    (server.upload_dir / "session").mkdir()
    for path in (queued, server.deltas / "old.bin", server.deltas / "keep.txt", server.upload_dir / "session" / "chunk", server.upload_dir / "x",
                 server.work / "tmp", server.snapshots.directory / "s.bf16"): path.write_bytes(b"x")
    asyncio.run(server.start())
    assert sorted(p.name for p in server.deltas.iterdir()) == ["keep.txt", "queued.bin"]
    assert not [*server.upload_dir.iterdir(), *server.work.iterdir(), *server.snapshots.directory.iterdir()]


@pytest.mark.parametrize("missing", ["load_model", "load_engram"])
def test_it_refuses_to_start_without_the_checkpoint_of_its_step(server, missing):
    getattr(server.checkpoints, missing).return_value = False
    async def run():
        async with server.lifespan(None): pytest.fail("started")
    with pytest.raises(RuntimeError, match="refusing to continue on random weights"): asyncio.run(run())
    assert server.exit_hooks == [] and not server.checkpoints.save_state.called
    server.model.step = 0
    asyncio.run(server.start())


def test_state_is_saved_once_when_the_server_stops(server):
    # uvicorn re-raises SIGTERM after shutdown, so atexit hooks never run: the shutdown itself must save.
    async def run():
        async with server.lifespan(None):
            assert server.exit_hooks == [server.save] and not server.checkpoints.save_state.called
    asyncio.run(run())
    assert server.exit_hooks == []
    for save in (server.momentum.flush, server.checkpoints.save_state, server.checkpoints.save_model, server.checkpoints.save_engram,
                 server.users.save, server.chunks.save): save.assert_called_once_with()
    assert server.status_files.write.call_args_list == [mock.call(push_hf=True), mock.call(push_hf=False)]


def test_the_status_is_written_even_when_saving_fails(server, caplog):
    server.momentum.flush.side_effect = OSError("disk full")
    server.status_files.write.side_effect = OSError("disk full")
    server.save()
    assert "emergency_save: disk full" in caplog.text and server.status_files.write.called
