"""Which submissions count, which are refused as repeats or over quota, and what is kept of them."""
from types import SimpleNamespace
from unittest import mock

import pytest

from crowdgpt_server.model.state import ModelState
from crowdgpt_server.pools.state import PoolState
from crowdgpt_server.uploads.ledger import SubmissionLedger


@pytest.fixture
def ledger():
    pools = PoolState()
    pools.by_id["p"] = {"pool_id": "p", "deltas": {}}
    return SubmissionLedger(None, model=ModelState(step=9), round_state={"current_round": 3, "participating_clients": {}}, pools=pools,
                            tasks={"t": {"poolId": "p"}}, tickets=mock.Mock(), refusals=mock.Mock(),
                            limits={"MAX_SUBMISSIONS_PER_CLIENT_ROUND": 2, "MAX_SUBMISSIONS_PER_SUBNET_ROUND": 3})


def test_the_quotas_of_a_round(ledger):
    ledger.count("a", "8.8.1.1", "t")
    assert ledger.over_quota("a", "8.8.1.1") is None
    ledger.count("a", "8.8.1.1", "t")
    assert ledger.over_quota("a", "9.9.9.9") == "client_round_limit"
    ledger.count("b", "8.8.1.2", "t")
    assert ledger.over_quota("c", "8.8.1.3") == "subnet_round_limit" and ledger.over_quota("c", "9.9.9.9") is None
    ledger.tickets.submitted.assert_called_with("b", "t")
    ledger.round_state["current_round"] = 4
    assert ledger.over_quota("a", "8.8.1.1") is None


def test_zero_means_no_quota(ledger):
    ledger.limits = dict.fromkeys(ledger.limits, 0)
    for _ in range(9): ledger.count("a", "8.8.1.1", "t")
    assert ledger.over_quota("a", "8.8.1.1") is None


def test_counts_of_old_rounds_are_dropped_when_there_are_many(ledger):
    ledger.per_client.update({(2, str(i)): 1 for i in range(5000)}); ledger.per_subnet[(2, "x")] = 1
    ledger.count("a", "8.8.1.1", "t")
    assert list(ledger.per_client) == [(3, "a")] and len(ledger.per_subnet) == 1


def test_a_dropped_delta_is_answered_as_a_success_and_counted(ledger):
    assert ledger.duplicate("stale_round", "a") == {"status": "success", "duplicate": True, "reason": "stale_round", "globalStep": 9,
                                                    "normalized": False, "round": 3, "loss": None, "savedPath": None}
    ledger.refusals.duplicate.assert_called_once_with("stale_round", "a")
    ledger.duplicate("stale_round")
    ledger.refusals.duplicate.assert_called_once()


def test_a_delta_that_already_landed_is_recognised(ledger):
    assert not ledger.already_submitted("a", "t") and not ledger.already_submitted("a", None) and not ledger.already_submitted("", "t")
    ledger.pools.by_id["p"]["deltas"]["a"] = "path"
    assert ledger.already_submitted("a", "t") and not ledger.already_submitted("b", "t") and not ledger.already_submitted("a", "other")


def test_it_is_still_recognised_when_the_pool_is_gone(ledger):
    ledger.pools.by_id.clear()
    ledger.round_state["participating_clients"].update(a={"submitted": True, "poolId": "p"}, b={"submitted": True, "poolId": "q"}, c={"submitted": False, "poolId": "p"})
    assert [ledger.already_submitted(c, "t") for c in "abc"] == [True, False, False]
    ledger.orch = mock.Mock()
    ledger.orch.submission.load_submissions.return_value = [SimpleNamespace(client_key="b")]
    assert ledger.already_submitted("b", "t") and not ledger.already_submitted("c", "t")
    ledger.orch.submission.load_submissions.side_effect = OSError
    assert not ledger.already_submitted("b", "t")


def test_a_submission_is_recorded_once_per_ticket_and_content(ledger, caplog):
    pool = ledger.pools.by_id["p"]
    ledger.record(pool, "a", "/d", {})      # no orchestrator: nothing to do
    ledger.orch = mock.Mock()
    ledger.orch.admission.get.return_value = SimpleNamespace(ticket_id="T")
    save = ledger.orch.submission.record_submission
    ledger.record(pool, "a", "/d", {"checksum": "c", "ticketId": "T", "loss": 2, "tokensProcessed": 7, "localSteps": 5}, user_uuid="u")
    row = save.call_args.kwargs
    assert (row["client_key"], row["round_no"], row["ticket_id"], row["pool_id"], row["delta_path"]) == ("a", 3, "T", "p", "/d")
    assert (row["tokens"], row["steps"], row["loss_reported"], row["user_uuid"]) == (7, 5, "2.000000", "u")
    ledger.record(pool, "a", "/other", {"checksum": "c", "ticketId": "T"})
    assert save.call_args.kwargs["content_sha256"] == row["content_sha256"] and save.call_args.kwargs["loss_reported"] is None
    ledger.record(pool, "a", "/d", {}); by_path = save.call_args.kwargs["content_sha256"]
    ledger.record(pool, "a", "/other", {})
    assert save.call_args.kwargs["content_sha256"] != by_path
    save.side_effect = OSError("disk full")
    ledger.record(pool, "a", "/d", {})
    assert "submission persist failed: disk full" in caplog.text
