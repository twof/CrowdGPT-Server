"""The commit on Hugging Face that clients are sent to for the weights."""
from types import SimpleNamespace

import pytest

from crowdgpt_server.model.publication import PublicationState
from crowdgpt_server.model.state import ModelState
from crowdgpt_server.publishing import repository
from crowdgpt_server.publishing.downloads import WeightDownloads
from crowdgpt_server.publishing.repository import HubRepository

MODEL_FILE, ENGRAM_FILE = "model_bf16.safetensors", "engram_bf16.safetensors"
SHA = "a" * 40


class Response:
    def __init__(self, *, ok=True, headers=None, body=None): self.ok, self.headers, self.body = ok, headers or {}, body
    def json(self): return self.body


@pytest.fixture
def web(monkeypatch):
    """Answers by the end of the URL; anything else is a 404, an exception is raised."""
    answers = {}

    def ask(url, **_k):
        found = next((a for end, a in answers.items() if url.endswith(end)), Response(ok=False))
        if isinstance(found, Exception): raise found
        return found
    monkeypatch.setattr(repository.requests, "get", ask)
    monkeypatch.setattr(repository.requests, "head", ask)
    return answers


@pytest.fixture
def repo(): return HubRepository("org/model", enabled=True)


# ---- the repository ----------------------------------------------------------------

@pytest.mark.parametrize("headers, revision", [
    ({"x-repo-commit": SHA}, SHA), ({"location": f"/api/resolve-cache/{SHA}/training_state.json"}, SHA), ({"x-repo-commit": "short"}, None)])
def test_the_newest_commit(web, repo, headers, revision):
    web["/resolve/main/training_state.json"] = Response(headers=headers)
    assert repo.latest_revision() == revision
    assert HubRepository("org/model", enabled=False).latest_revision() is None


def test_the_step_of_a_commit(web, repo):
    web[f"/{SHA}/training_state.json"] = Response(body={"globalStep": 7})
    assert repo.step_at(SHA) == 7
    assert repo.step_at("other") is None and repo.step_at(None) is None


def test_the_weight_files_of_a_commit(web, repo):
    web[f"/tree/{SHA}"] = Response(body=[{"path": MODEL_FILE, "lfs": {"oid": "B" * 64}}, {"path": ENGRAM_FILE, "oid": "not-a-sha256"}])
    web[f"/{SHA}/{MODEL_FILE}"] = Response(headers={"content-length": "10", "etag": "e"})
    web[f"/{SHA}/{ENGRAM_FILE}"] = Response(headers={"content-length": "5"})
    assert repo.weight_files(SHA) == {MODEL_FILE: {"size": 10, "etag": "e", "sha256": "b" * 64},
                                      ENGRAM_FILE: {"size": 5, "etag": None, "sha256": None}}


def test_an_unreachable_hub_is_not_an_error(web, repo):
    web["" ] = OSError("no network")
    assert (repo.latest_revision(), repo.step_at(SHA), repo.weight_files(SHA)) == (None, None, {})


# ---- what clients are offered ------------------------------------------------------

def downloads(*, enabled=True, max_lag=128, step=2670, held=(), keep=8):
    files = {MODEL_FILE: {"size": 100, "sha256": "a" * 64}, ENGRAM_FILE: {"size": 50, "sha256": "b" * 64}}
    repo = HubRepository("org/model", enabled=enabled)
    repo.weight_files = lambda revision: dict(files) if revision != "incomplete" else {MODEL_FILE: files[MODEL_FILE]}
    return WeightDownloads(repo, published=PublicationState(), model=ModelState(step=step),
                           snapshots=SimpleNamespace(holds=lambda s: s in held), max_lag=max_lag, keep=keep)


def test_a_pool_opened_before_the_newest_commit_still_gets_its_own():
    d = downloads()
    assert d.announce("rev2626", 2626) and d.announce("rev2666", 2666)
    assert d.metadata(2670)["revision"] == "rev2666"
    assert d.metadata(2650)["revision"] == "rev2626"


def test_after_a_restart_the_closest_commit_serves_a_slightly_older_pool():
    d = downloads(step=2710)
    d.announce("rev2710", 2710)
    assert d.metadata(2705)["revision"] == "rev2710"
    assert d.metadata(2500) is None
    d = downloads(step=2710, held={2705})       # the coordinator still has exactly those weights
    d.announce("rev2710", 2710)
    assert d.metadata(2705) is None


def test_how_far_behind_a_commit_may_be():
    d = downloads(max_lag=0, step=103)
    d.announce("rev", 100)
    assert d.metadata() is None and d.metadata(100)["step"] == 100
    d.max_lag = 5
    assert d.metadata()["step"] == 100
    d.model.step = 106
    assert d.metadata() is None


def test_the_offer():
    d = downloads(step=5)
    d.announce("rev", 5)
    offer = d.metadata()
    assert offer["files"].pop("engram")["path"] == ENGRAM_FILE
    assert offer == {"source": "huggingface", "repo": "org/model", "revision": "rev", "step": 5, "format": "bf16", "files": {
        "model": {"path": MODEL_FILE, "url": f"https://huggingface.co/org/model/resolve/rev/{MODEL_FILE}", "size": 100, "dtype": "bf16",
                  "layout": "flat", "tensorKey": "weights", "sha256": "a" * 64}}}


def test_nothing_is_offered_when_off_or_before_a_commit():
    assert downloads().metadata() is None
    d = downloads(enabled=False); d.announce("rev", 2670)
    assert d.metadata() is None


def test_an_incomplete_commit_is_not_announced():
    d = downloads()
    assert not d.announce("incomplete", 5) and not d.announce(None, 5)
    assert d.published.revision is None and d.published.recent == []


def test_only_the_last_commits_are_kept_and_none_twice():
    d = downloads(keep=2)
    for revision, step in (("a", 1), ("b", 2), ("b", 3), ("c", 4)): d.announce(revision, step)
    assert [(e["revision"], e["step"]) for e in d.published.recent] == [("c", 4), ("b", 3)]
