"""What the aggregation step keeps between calls: the round's token budget, and the anchor hook."""
import logging

import pytest

from crowdgpt_server.aggregation.anchor import Anchor
from crowdgpt_server.aggregation.budget import RoundBudget


@pytest.fixture(autouse=True)
def no_env(monkeypatch):
    monkeypatch.delenv("CROWDGPT_ANCHOR_EVERY", raising=False)


@pytest.fixture
def budget(tmp_path):
    return RoundBudget(tmp_path / "state" / "round_tokens.json", target=1000)


# ---- budget ------------------------------------------------------------------------

def test_the_estimate_follows_the_rounds_and_survives_a_restart(budget):
    assert budget.estimate == 1000.0
    budget.seen, budget.spent = 3000, 0.7
    assert budget.close_round() == (0.7, 3000)
    assert (budget.estimate, budget.seen, budget.spent) == (2000.0, 0, 0.0)
    again = RoundBudget(budget.path, target=1000); again.load()
    assert again.estimate == 2000.0
    assert [p.name for p in budget.path.parent.iterdir()] == ["round_tokens.json"]


def test_a_quiet_round_cannot_collapse_the_estimate(budget):
    budget.estimate, budget.seen = 1.0, 1
    budget.close_round()
    assert budget.estimate == 100.0


def test_an_empty_round_leaves_the_estimate(budget):
    budget.spent = 0.2
    assert budget.close_round() == (0.2, 0)
    assert budget.estimate == 1000.0 and not budget.path.exists()


@pytest.mark.parametrize("text", [None, "{", "{}", '{"est": -5}'])
def test_a_missing_or_bad_file_keeps_the_target(budget, text):
    if text is not None:
        budget.path.parent.mkdir(); budget.path.write_text(text)
    budget.load()
    assert budget.estimate == 1000.0


def test_reset(budget):
    budget.reset()      # nothing on disk yet
    budget.seen, budget.spent = 3000, 0.7; budget.close_round(); budget.seen = 5
    budget.reset()
    assert (budget.estimate, budget.seen, budget.spent) == (1000.0, 0, 0.0) and not budget.path.exists()


# ---- anchor ------------------------------------------------------------------------

def test_an_anchor_runs_every_n_steps():
    seen, anchor = [], Anchor()
    assert anchor.take(1) == 0 and anchor.state()["level"] == "disabled"
    assert anchor.register(lambda: seen.append(1) or 5, every=2)["level"] == "ok"
    assert [anchor.take(n) for n in (1, 2, 3, 4)] == [0, 2, 0, 2]
    assert len(seen) == 2 and anchor.state()["rounds"] == 2 and anchor.last_loss == 5.0


def test_the_environment_sets_the_cadence(monkeypatch):
    anchor = Anchor(); anchor.register(lambda: 1.0, every=3)
    monkeypatch.setenv("CROWDGPT_ANCHOR_EVERY", "1")
    assert anchor.take(1) == 1 and anchor.state()["every"] == 1


def test_a_failing_anchor_is_logged_and_skipped(caplog):
    def boom(): raise RuntimeError("no corpus")
    anchor = Anchor(); anchor.register(boom, every=1)
    assert anchor.take(1) == 0 and anchor.rounds == 0 and "no corpus" in caplog.text


def test_a_cadence_without_a_step_is_reported(caplog):
    with caplog.at_level(logging.ERROR): assert Anchor().register(None, every=1)["level"] == "misconfigured"
    assert "MISCONFIGURED" in caplog.text
