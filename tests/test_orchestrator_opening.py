"""Opening the orchestrator database, its object store and this server's node identity."""
import logging

import pytest

from crowdgpt_server.orchestrator import opening
from crowdgpt_server.orchestrator.nodes import NodeRegistry
from crowdgpt_server.orchestrator.opening import open_orchestrator
from crowdgpt_server.paths import StatePaths


@pytest.fixture
def paths(tmp_path):
    paths = StatePaths(tmp_path / "base", tmp_path / "state", tmp_path / "state/o.sqlite3", tmp_path / "objects")
    paths.base.mkdir()
    paths.create()
    return paths


@pytest.fixture
def opened():
    results = []
    yield lambda *a, **k: results.append(open_orchestrator(*a, **k)) or results[-1]
    for result in results:
        if result.orchestrator is not None:
            result.orchestrator.close()


def test_opens_the_database_the_objects_and_the_identity(paths, opened):
    result = opened(paths, endpoint="https://me")
    assert paths.orchestrator_db.exists() and (paths.base / "orchestrator_node_key.pem").exists()
    assert result.objects.root == paths.objects and result.objects.url_base == "/fl/object"
    node, = NodeRegistry(result.orchestrator.store).active()
    assert node.node_id == result.node_id and node.record["endpoints"] == ["https://me"]


def test_the_object_url_can_be_set(paths, opened, monkeypatch):
    monkeypatch.setenv("CROWDGPT_OBJECT_URL_BASE", "https://cdn/o/")
    assert opened(paths, endpoint="x").objects.url_base == "https://cdn/o"


def test_the_object_secret_is_private_and_survives_a_restart(paths, opened):
    first = opened(paths, endpoint="x")
    secret = paths.base / "orchestrator_object_secret"
    assert len(secret.read_bytes()) == 32 and secret.stat().st_mode & 0o777 == 0o600
    second = opened(paths, endpoint="x")
    assert second.objects.secret == first.objects.secret == secret.read_bytes()
    assert second.node_id == first.node_id


def test_an_unusable_database_leaves_the_server_without_one(paths, caplog):
    paths.orchestrator_db.mkdir()
    assert open_orchestrator(paths, endpoint="x") == (None, None, None)
    assert "Could not open orchestrator state" in caplog.text


def test_an_unusable_object_directory_also_disables_the_orchestrator(paths, caplog):
    paths.objects.write_text("a file")
    assert open_orchestrator(paths, endpoint="x") == (None, None, None)
    assert "Could not open orchestrator state" in caplog.text


def test_a_failed_registration_only_costs_the_node_id(paths, opened, monkeypatch, caplog):
    def fail(*a, **k): raise RuntimeError("no key")
    monkeypatch.setattr(opening, "local_node_record", fail)
    result = opened(paths, endpoint="x")
    assert result.orchestrator is not None and result.objects is not None and result.node_id is None
    assert [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING] == ["⚠️ node registration failed: no key"]
