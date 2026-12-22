"""What is written down when a round ends: the public log, the signed record, the nutrition file and the mirror."""
import json
from types import SimpleNamespace

import pytest
import torch

from crowdgpt_server.evaluation.heldout import RoundEvaluator
from crowdgpt_server.model.publication import PublicationState
from crowdgpt_server.model.state import ModelState
from crowdgpt_server.orchestrator import Orchestrator
from crowdgpt_server.orchestrator.records import record_hash, verify_certificate
from crowdgpt_server.rounds.records import RoundLog


class Publog:
    def __init__(self): self.events, self.ended, self.exports = [], [], 0
    def end_round(self, rnd, step, applied, heldout=None):
        self.ended.append((rnd, step, applied, heldout))
        return {"loss": 2.5}
    def event(self, name, **fields): self.events.append((name, fields))
    def export_static(self): self.exports += 1


@pytest.fixture
def orch(tmp_path):
    o = Orchestrator.open(tmp_path / "orch.sqlite3", publication_jsonl=tmp_path / "public_rounds.jsonl", identity_path=tmp_path / "key.pem")
    for rnd in (4, 5): o.scheduling.save_round(rnd, state="closed", started_at=1000.0, duration_hours=3, last_aggregation_at=0, force_end_at=None, global_step=9, participating={})
    return o


@pytest.fixture
def rounds(orch, tmp_path, monkeypatch):
    for name in ("CROWDGPT_EVAL_URL", "CROWDGPT_AUDIT_MIRROR"): monkeypatch.delenv(name, raising=False)
    model = ModelState(step=9)
    model.weights, model.engram_weights = torch.ones(4), None
    return RoundLog(orch, node_id="node-1", publog=Publog(), model=model, ratchet=SimpleNamespace(held_out_loss=None),
                    evaluator=RoundEvaluator({"LOSS_CHECK_MODE": "log"}, round_state={"current_round": 5}, model=model, checkpoint=tmp_path / "latest.bin"),
                    traffic=SimpleNamespace(counts={"requests": 1, "bytesIn": 30, "bytesOut": 100}), run_stats=SimpleNamespace(totals={"totalTokens": 77}),
                    published=PublicationState(revision="rev"), tasks={"t": {"trainedParams": ["b", "a"]}, "old": {}}, repo_id="org/model", data_dir=tmp_path)


def records(orch): return [row["record"] for row in orch.publication.all_rounds()]


def test_a_round_is_logged_signed_and_described(rounds, orch, tmp_path):
    rounds.close(4, True, False, 2)
    log = rounds.publog
    assert log.ended == [(4, 9, True, None)] and log.exports == 1
    assert log.events == [("round_end", {"round": 4, "step": 9, "pools": 2, "applied": True, "rolled_back": False, "loss": 2.5, "heldout": None}),
                          ("round_start", {"round": 5, "step": 9})]
    record, = records(orch)
    assert verify_certificate(record, record["certificate"][0]) and record["leader"] == "node-1"
    assert record["bytes"] == {"down": 100, "up": 30} and record["prev_record_hash"] is None
    nutrition = json.loads((tmp_path / "nutrition.json").read_text())
    assert nutrition["model"]["repo"] == "org/model" and nutrition["model"]["revision"] == "rev" and nutrition["model"]["globalStep"] == 9
    assert nutrition["trainedParameters"] == ["a", "b"] and nutrition["tokens"] == {"verified": 0, "reported": 77}
    assert nutrition["evaluation"] == {"status": "unevaluated"}


def test_records_are_chained_and_count_only_their_own_bytes(rounds, orch):
    rounds.close(4, True, False, 1)
    rounds.traffic.counts["bytesOut"] += 11
    rounds.close(5, False, False, 0)
    first, second = records(orch)
    assert second["prev_record_hash"] == record_hash(first)
    assert second["bytes"] == {"down": 11, "up": 0}


def test_an_unknown_round_gets_no_record_but_is_logged(rounds, orch):
    rounds.close(8, True, False, 1)
    assert records(orch) == [] and rounds.publog.ended and rounds.publog.exports == 1


def test_without_an_orchestrator_only_the_public_log_is_written(rounds, tmp_path):
    rounds.orch = None
    rounds.close(4, True, False, 1)
    assert rounds.publog.ended and rounds.publog.exports == 1 and not (tmp_path / "nutrition.json").exists()


def test_the_records_are_mirrored(rounds, tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("CROWDGPT_AUDIT_MIRROR", str(tmp_path / "far" / "rounds.jsonl"))
    rounds.close(4, True, False, 1)
    assert (tmp_path / "far" / "rounds.jsonl").read_bytes() == (tmp_path / "public_rounds.jsonl").read_bytes()
    monkeypatch.setenv("CROWDGPT_AUDIT_MIRROR", "/dev/null/rounds.jsonl")
    rounds.close(5, True, False, 1)
    assert "audit mirror failed" in caplog.text and rounds.publog.exports == 2


def test_a_failed_record_does_not_stop_the_round(rounds, orch, monkeypatch, caplog):
    def broken(*args): raise OSError("disk full")
    monkeypatch.setattr(orch.publication, "publish_round", broken)
    rounds.close(4, True, False, 1)
    assert "signed round record failed: disk full" in caplog.text and rounds.publog.exports == 1
    rounds.publog.end_round = broken
    rounds.close(4, True, False, 1)


def evaluate(monkeypatch, tmp_path, answer, held=None, url="http://eval/"):
    monkeypatch.setenv("CROWDGPT_EVAL_URL", url)
    asked = []
    def post(url, json, timeout):
        asked.append((url, json))
        if isinstance(answer, Exception): raise answer
        return SimpleNamespace(ok=answer[0] < 400, status_code=answer[0], text="oops", json=lambda: answer[1])
    monkeypatch.setattr("crowdgpt_server.evaluation.heldout.requests.post", post)
    evaluator = RoundEvaluator({"LOSS_CHECK_MODE": "log"}, round_state={"current_round": 5}, model=ModelState(step=9), checkpoint=tmp_path / "latest.bin")
    return evaluator.evaluate(held), asked


def test_the_loss_check_comes_before_the_evaluator(monkeypatch, tmp_path):
    result, asked = evaluate(monkeypatch, tmp_path, (200, {"loss": 9}), held=3.25)
    assert result["loss"] == "3.250000" and result["source"] == "loss_check" and result["mode"] == "log" and asked == []


def test_the_evaluator_is_asked_about_the_checkpoint(monkeypatch, tmp_path):
    result, asked = evaluate(monkeypatch, tmp_path, (200, {"loss": 2, "ciLow": 1, "windows": 8}))
    assert (result["loss"], result["ciLow"], result["windows"], result["source"]) == ("2.000000", 1, 8, "eval_service")
    assert asked == [("http://eval/eval", {"round": 5, "globalStep": 9, "checkpoint": str(tmp_path / "latest.bin")})]


@pytest.mark.parametrize("answer", [(500, {}), (200, {}), (200, {"loss": "x"}), OSError("down")])
def test_a_round_stays_unevaluated_without_a_usable_answer(monkeypatch, tmp_path, answer):
    assert evaluate(monkeypatch, tmp_path, answer)[0] is None


def test_a_round_stays_unevaluated_without_an_evaluator(monkeypatch, tmp_path):
    assert evaluate(monkeypatch, tmp_path, (200, {"loss": 2}), url="") == (None, [])
    assert evaluate(monkeypatch, tmp_path, (200, {"loss": 2}), held="junk") == (None, [])
