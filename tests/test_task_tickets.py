"""Task tickets: what a client was given to do, and whether its submission still counts."""
import hashlib
import threading
import time
from types import SimpleNamespace

import pytest

from crowdgpt_server.model.state import ModelState
from crowdgpt_server.orchestrator.identity import NodeIdentity
from crowdgpt_server.orchestrator.records import canonical_json
from crowdgpt_server.orchestrator.service import Orchestrator
from crowdgpt_server.pools.state import PoolState
from crowdgpt_server.tasks import tickets as tickets_module
from crowdgpt_server.tasks.tickets import TaskTickets


class Rig:
    def __init__(self, tmp=None):
        self.now = time.time()
        self.orch = Orchestrator.open(tmp / "state.sqlite3", identity_path=tmp / "node.pem") if tmp else None
        self.pools = PoolState()
        self.pools.by_id["p1"] = {"pool_id": "p1", "target_steps": 200}; self.pools.by_client["a"] = "p1"
        self.model, self.round_state = ModelState(step=100), {"current_round": 7}
        self.limits = {"REQUIRE_TASK_TICKET": False, "MAX_TOKENS_PER_STEP": 10}
        self.tickets = TaskTickets(self.orch, model=self.model, round_state=self.round_state, pools=self.pools, lock=threading.RLock(),
                                   limits=self.limits, cross_check={"TARGET_LOCAL_STEPS": 500}, matchmaking={"POOL_TIMEOUT_S": 3600}, max_stale_steps=64)

    def signed(self, key, **changes):
        ticket = self.tickets.info("a", "t1")
        receipt = {"ticket_id": ticket["ticketId"], "round": 7, "nonce": "d" * 64, "base_weights": hashlib.sha256(b"step:100").hexdigest(), **changes}
        return {"receipt": receipt, "receiptSig": key.sign(canonical_json(receipt).encode()), "clientPubkey": key.public_key_hex}


@pytest.fixture
def rig(tmp_path, monkeypatch):
    rig = Rig(tmp_path)
    monkeypatch.setattr(tickets_module, "time", SimpleNamespace(time=lambda: rig.now))
    yield rig
    rig.orch.store.close()


@pytest.fixture
def bare(monkeypatch):
    rig = Rig()
    monkeypatch.setattr(tickets_module, "time", SimpleNamespace(time=lambda: rig.now))
    return rig


def test_a_ticket_carries_the_budget_of_the_pool(rig):
    rig.tickets.issue("a", "t1")
    info = rig.tickets.info("a", "t1")
    assert (info["round"], info["poolId"], info["stepBudget"], info["tokenBudget"], info["baseWeights"]) == (7, "p1", 200, 2000, "step:100")
    assert rig.tickets.by_client["a"]["ticketId"] == info["ticketId"]
    assert rig.tickets.info("a", "other") is None


def test_asking_again_for_the_same_task_keeps_the_ticket_until_it_expires(rig):
    rig.tickets.issue("a", "t1"); first = rig.tickets.by_client["a"]
    rig.now += 60; rig.tickets.issue("a", "t1")
    assert rig.tickets.by_client["a"] is first
    rig.now += 3600; rig.tickets.issue("a", "t1")
    assert rig.tickets.by_client["a"] is not first


def test_the_previous_task_can_still_be_submitted_after_a_new_one_was_issued(rig):
    rig.tickets.issue("a", "t1"); old = rig.tickets.info("a", "t1")
    rig.tickets.issue("a", "t2")
    assert rig.tickets.rejection("a", "t1") is None
    assert rig.tickets.info("a", "t1") == old
    rig.now += 3601
    assert rig.tickets.rejection("a", "t1") == "ticket_task_mismatch"      # forgotten once expired


def test_why_a_ticket_is_refused(rig):
    assert rig.tickets.rejection("a", "t1") is None                         # tickets are optional here
    rig.limits["REQUIRE_TASK_TICKET"] = True
    assert rig.tickets.rejection("a", "t1") == "ticket_missing"
    rig.tickets.issue("a", "t1")
    assert rig.tickets.rejection("a", "t1", "x") == "ticket_mismatch"
    assert rig.tickets.rejection("a", "t9") == "ticket_task_mismatch"
    rig.model.step = 164; assert rig.tickets.rejection("a", "t1") is None
    rig.model.step = 165; assert rig.tickets.rejection("a", "t1") == "base_weights_changed"
    rig.model.step = 100; rig.tickets.submitted("a", "t1")
    assert rig.tickets.rejection("a", "t1") == "ticket_consumed"
    rig.now += 3601; assert rig.tickets.rejection("a", "t1") == "ticket_expired"
    rig.orch.store.close(); assert rig.tickets.rejection("a", "t1") == "ticket_unavailable"


def test_without_an_orchestrator_the_ticket_in_memory_decides(bare):
    assert bare.tickets.rejection("a", "t1") is None
    bare.limits["REQUIRE_TASK_TICKET"] = True
    assert bare.tickets.rejection("a", "t1") == "ticket_missing"
    bare.tickets.issue("a", "t1")
    assert bare.tickets.rejection("a", "t1") is None and bare.tickets.rejection("a", "t2") == "ticket_task_mismatch"
    bare.tickets.by_client["a"]["expiresAt"] = bare.now - 1
    assert bare.tickets.rejection("a", "t1") == "ticket_expired"
    assert bare.tickets.info("a", "t1") is None
    assert bare.tickets.receipt_rejection("a", {"receipt": {"x": 1}}) == "receipt_unavailable"


def test_issued_at_is_known_only_for_the_task_the_client_has(bare):
    bare.tickets.issue("a", "t1")
    assert bare.tickets.issued_at("a", "t1") == bare.now
    assert bare.tickets.issued_at("a", "t2") is None and bare.tickets.issued_at("b", "t1") is None


def test_a_submission_uses_up_only_the_ticket_of_its_own_task(rig):
    rig.tickets.issue("a", "t1")
    rig.tickets.submitted("a", "t0")
    assert "a" in rig.tickets.by_client and rig.tickets.rejection("a", "t1") is None
    rig.tickets.submitted("a", "t1")
    assert "a" not in rig.tickets.by_client and rig.tickets.rejection("a", "t1") == "ticket_consumed"


def test_receipts(rig):
    rig.tickets.issue("a", "t1"); key = NodeIdentity.generate(); check = rig.tickets.receipt_rejection
    assert check("a", None) is None and check("a", {}) is None
    assert check("a", rig.signed(key)) is None
    assert check("a", {**rig.signed(key), "receiptSig": ""}) == "receipt_signature_missing"
    assert check("a", {**rig.signed(key), "receiptSig": "00" * 64}) == "receipt_signature_invalid"
    assert check("a", rig.signed(key, ticket_id="b" * 32)) == "receipt_ticket_mismatch"
    assert check("b", rig.signed(key)) == "receipt_ticket_missing"
    assert check("a", rig.signed(key, round=6)) == "receipt_round_mismatch"
    assert check("a", rig.signed(key, fingerprint_root="short")) == "receipt_fingerprint_invalid"
    rig.model.step = 164; assert check("a", rig.signed(key)) is None
    rig.model.step = 165; assert check("a", rig.signed(key)) == "receipt_base_mismatch"


def test_a_restart_brings_back_the_open_tickets_of_the_round(rig):
    ticket = lambda task, **k: SimpleNamespace(**{**dict(task_id=task, created_at=5.0, round=7, consumed=False, expires_at=rig.now + 9), **k})
    rig.tickets.by_client["old"] = {"taskId": "x"}
    rig.tickets.restore({"a": ticket("t1"), "used": ticket("t2", consumed=True), "late": ticket("t3", expires_at=rig.now), "before": ticket("t4", round=6)}, 7)
    assert rig.tickets.by_client == {"a": {"taskId": "t1", "createdAt": 5.0, "round": 7}}


def test_both_tables_stay_bounded(bare):
    for i in range(20001): bare.now += 1; bare.tickets.issue(f"c{i}", "t")
    assert len(bare.tickets.by_client) == 15001 and "c0" not in bare.tickets.by_client
    for i in range(5001): bare.tickets.remember(f"c{i}", "t", SimpleNamespace(expires_at=bare.now + i))
    assert len(bare.tickets.by_task) == 4001 and bare.tickets.for_task("c5000", "t") is not None
    bare.now += 4500
    for i in range(1000): bare.tickets.remember(f"d{i}", "t", SimpleNamespace(expires_at=bare.now + 9999))
    assert len(bare.tickets.by_task) == 1501                                 # the expired ones went first
