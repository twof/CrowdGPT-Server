"""Which directory each kind of state lives in."""
from pathlib import Path

import pytest

from crowdgpt_server.paths import StatePaths, resolve_object_dir, resolve_orchestrator_db_path, resolve_state_dir

BASE = Path("/srv/crowdgpt")


@pytest.mark.parametrize("version, override, data_root, expected", [
    ("v1.6", "", "", BASE), ("v1.6", "", "/data", BASE), ("v1.7", "", "", BASE / "runs/v1.7"), ("v1.7", " ", " /data ", Path("/data/runs/v1.7")),
    ("v1.6", "/custom", "", Path("/custom")), ("v1.7", " /custom ", "/data", Path("/custom")),
])
def test_the_state_directory(version, override, data_root, expected):
    assert resolve_state_dir(BASE, version, override, data_root) == expected


@pytest.mark.parametrize("resolve, name", [(resolve_orchestrator_db_path, "orchestrator_state.sqlite3"), (resolve_object_dir, "objects")])
def test_the_data_volume_of_v16_is_not_shared_with_other_versions(resolve, name):
    state = Path("/state")
    assert resolve(state, "v1.6", "", "") == state / name == resolve(state, "v1.7", "", "/data")
    assert resolve(state, "v1.6", "", "/data") == Path("/data") / name
    assert resolve(state, "v1.7", "/custom/x", "/data") == Path("/custom/x")


@pytest.fixture
def home(tmp_path, monkeypatch):
    for name in ("CROWDGPT_STATE_DIR", "CROWDGPT_DATA_ROOT", "CROWDGPT_ORCHESTRATOR_DB", "CROWDGPT_OBJECT_DIR"): monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CROWDGPT_HOME", str(tmp_path))
    return tmp_path


def test_accounts_are_shared_between_versions_and_the_rest_is_not(home):
    paths = StatePaths.from_env("v1.7")
    state = home / "runs" / "v1.7"
    assert (paths.base, paths.state, paths.users_file) == (home, state, home / "users.json")
    assert (paths.latest_checkpoint, paths.engram_checkpoint) == (state / "checkpoints/model_latest.bin", state / "checkpoints/engram_latest.bin")
    assert paths.dataset_cache == state / "data/dataset_info.json"
    assert (paths.orchestrator_db, paths.objects) == (state / "orchestrator_state.sqlite3", state / "data/objects")


def test_the_environment_wins(home, monkeypatch):
    monkeypatch.setenv("CROWDGPT_DATA_ROOT", " /data ")
    paths = StatePaths.from_env("v1.6")
    assert (paths.state, paths.orchestrator_db, paths.objects) == (home, Path("/data/orchestrator_state.sqlite3"), Path("/data/objects"))
    monkeypatch.setenv("CROWDGPT_STATE_DIR", "/s"); monkeypatch.setenv("CROWDGPT_ORCHESTRATOR_DB", "/o.db"); monkeypatch.setenv("CROWDGPT_OBJECT_DIR", "/obj")
    paths = StatePaths.from_env("v1.6")
    assert (paths.state, paths.orchestrator_db, paths.objects) == (Path("/s"), Path("/o.db"), Path("/obj"))


def test_only_the_working_directories_are_created(home):
    paths = StatePaths.from_env("v1.7")
    assert not list(home.iterdir())
    paths.create(); paths.create()
    assert {str(p.relative_to(paths.state)) for p in paths.state.rglob("*")} == {"checkpoints", "checkpoints/pending_deltas", "data", "pending_uploads", "work_tmp"}
