"""Task tickets: the record that a client was given a task, checked when its delta comes in."""
import hashlib
import logging
import time
from typing import Any, Dict, Optional

from crowdgpt_server.model.state import ModelState
from crowdgpt_server.pools.state import PoolState

log = logging.getLogger(__name__)


class TaskTickets:
    """Signed and kept in the orchestrator's database. Without an orchestrator, only the entry in memory counts."""

    def __init__(self, orch: Optional[Any], *, model: ModelState, round_state: Dict[str, Any], pools: PoolState, lock,
                 limits: Dict[str, Any], cross_check: Dict[str, Any], matchmaking: Dict[str, Any], max_stale_steps: int):
        self.orch = orch                    # the Orchestrator, or None without one
        self.model = model
        self.round_state = round_state
        self.pools = pools
        self.lock = lock                    # the coordinator's shard_lock
        self.limits = limits                # REQUIRE_TASK_TICKET and MAX_TOKENS_PER_STEP
        self.cross_check = cross_check
        self.matchmaking = matchmaking
        self.max_stale_steps = max_stale_steps
        self.by_client: Dict[str, dict] = {}        # client key -> its open ticket
        # The admission store keeps one ticket per client_key, so the next /fl/task replaces the
        # ticket of a task whose delta is still uploading and its finalize answers 403
        # ticket_task_mismatch.  Keep the last ticket per task as well, for the length of one
        # upload, so a legitimate in-flight submission still validates.
        self.by_task: Dict[str, Any] = {}           # "client key|task id" -> TicketView

    def issue(self, client_key: str, task_id: str) -> None:
        with self.lock:
            t = self.by_client.get(client_key)
            if (t and t.get("taskId") == task_id
                    and t.get("expiresAt", float("inf")) > time.time()): return
            self.by_client[client_key] = {"taskId": task_id, "createdAt": time.time(), "round": self.round_state["current_round"]}
            self._sign(client_key, task_id, self.pools.by_id.get(self.pools.by_client.get(client_key, "")))
            if len(self.by_client) > 20000:
                for k in sorted(self.by_client, key=lambda k: self.by_client[k]["createdAt"])[:5000]:
                    self.by_client.pop(k, None)

    def _sign(self, client_key: str, task_id: str, pool: Optional[dict]) -> None:
        if self.orch is None: return
        try:
            ticket = self.orch.admission.issue(client_key, task_id, self.round_state["current_round"],
                                               pool_id=(pool or {}).get("pool_id"),
                                               step_budget=(pool or {}).get("target_steps", self.cross_check["TARGET_LOCAL_STEPS"]),
                                               token_budget=self.limits["MAX_TOKENS_PER_STEP"] * max(1, (pool or {}).get("target_steps", 1)),
                                               ttl_s=self.matchmaking["POOL_TIMEOUT_S"],
                                               base_weights=f"step:{self.model.step}")
            self.remember(client_key, task_id, ticket)
            t = self.by_client.get(client_key)
            if t is not None and t.get("taskId") == task_id:
                t["expiresAt"] = ticket.expires_at
                t["ticketId"] = ticket.ticket_id
                t["signature"] = ticket.signature
                t["publicKey"] = ticket.public_key
        except Exception as e:
            log.warning(f"⚠️ ticket persist failed: {e}")

    def remember(self, client_key: str, task_id: str, ticket) -> None:
        """Keep the ticket that was issued for this (client, task) pair."""
        with self.lock:
            self.by_task[f"{client_key}|{task_id}"] = ticket
            if len(self.by_task) > 5000:
                now = time.time()
                for k, v in list(self.by_task.items()):
                    if getattr(v, "expires_at", 0) < now: self.by_task.pop(k, None)
                if len(self.by_task) > 5000:
                    for k, _ in sorted(self.by_task.items(),
                                       key=lambda kv: getattr(kv[1], "expires_at", 0))[:1000]:
                        self.by_task.pop(k, None)

    def for_task(self, client_key: str, task_id: str):
        """The ticket this client was given for this exact task, if it is still valid."""
        if not task_id: return None
        t = self.by_task.get(f"{client_key}|{task_id}")
        if t is None: return None
        if getattr(t, "expires_at", 0) < time.time():
            self.by_task.pop(f"{client_key}|{task_id}", None)
            return None
        return t

    def info(self, client_key: str, task_id: str) -> Optional[dict]:
        """The signed ticket as the client gets it with its task."""
        if self.orch is None: return None
        try:
            t = self.orch.admission.get(client_key)
            if not t or t.task_id != task_id: t = self.for_task(client_key, task_id)
            if t is None: return None
            return {"schema": "ng-ticket-1", "ticketId": t.ticket_id, "nonce": t.nonce,
                    "round": t.round, "taskId": t.task_id, "poolId": t.pool_id,
                    "stepBudget": t.step_budget, "tokenBudget": t.token_budget,
                    "createdAt": t.created_at, "expiresAt": t.expires_at,
                    "baseWeights": t.base_weights,
                    "signature": t.signature, "publicKey": t.public_key}
        except Exception as e:
            log.warning(f"⚠️ ticket lookup failed: {e}")
            return None

    def issued_at(self, client_key: str, task_id: Optional[str]) -> Optional[float]:
        """When the client was given this task, or None when it is not the task it has."""
        t = self.by_client.get(client_key)
        return t["createdAt"] if t and t.get("taskId") == task_id else None

    def rejection(self, client_key: str, task_id: Optional[str] = None,
                  ticket_id: Optional[str] = None) -> Optional[str]:
        """Return a machine-readable reason when the ticket cannot be used."""
        if self.orch is None:
            t = self.by_client.get(client_key)
            if t is None: return None if not self.limits["REQUIRE_TASK_TICKET"] else "ticket_missing"
            if task_id and t.get("taskId") != task_id: return "ticket_task_mismatch"
            exp = t.get("expiresAt")
            if exp is not None and exp < time.time(): return "ticket_expired"
            return None
        try:
            t = self.orch.admission.get(client_key)
            # The client re-polls /fl/task as soon as a task ends, which replaces its single
            # admission ticket while the delta of the previous task is still uploading.  The
            # submission is legitimate: validate it against the ticket issued for that task.
            if t is None or (task_id and t.task_id != task_id):
                t = self.for_task(client_key, task_id or "") or t
            if t is None: return "ticket_missing" if self.limits["REQUIRE_TASK_TICKET"] else None
            if ticket_id and t.ticket_id != ticket_id: return "ticket_mismatch"
            if task_id and t.task_id != task_id: return "ticket_task_mismatch"
            if t.base_weights:
                try: base_step = int(str(t.base_weights).split(":")[-1])
                except (TypeError, ValueError): base_step = None
                # Equality would refuse every ticket the moment the step advances, and in online
                # mode it advances once per pool.  Refuse only training that is genuinely stale.
                if base_step is not None and self.model.step - base_step > self.max_stale_steps:
                    return "base_weights_changed"
            if t.expires_at < time.time(): return "ticket_expired"
            if t.consumed: return "ticket_consumed"
            return None
        except Exception as e:
            log.warning(f"⚠️ ticket validation failed: {e}")
            return "ticket_unavailable"

    def receipt_rejection(self, client_key: str, init_meta: Optional[dict]) -> Optional[str]:
        """Why the signed receipt of a submission is refused. Clients may leave the receipt out."""
        receipt = (init_meta or {}).get("receipt")
        if not receipt: return None
        if self.orch is None: return "receipt_unavailable"
        sig = (init_meta or {}).get("receiptSig") or ""
        pub = (init_meta or {}).get("clientPubkey") or ""
        if not sig or len(pub) != 64: return "receipt_signature_missing"
        ok, reason = self.orch.receipts.verify_and_record(client_key, receipt, sig, pub)
        if not ok: return reason
        ticket = self.orch.admission.get(client_key)
        if ticket is None: return "receipt_ticket_missing"
        if receipt.get("ticket_id") != ticket.ticket_id: return "receipt_ticket_mismatch"
        if int(receipt.get("round", -1)) != self.round_state["current_round"]: return "receipt_round_mismatch"
        # The receipt carries sha256("step:N"), not N, so a staleness window means hashing the
        # recent steps.  ~64 short hashes, microseconds, and it keeps the anti-staleness check
        # alive while the step advances per pool in online mode.
        claimed, step = receipt.get("base_weights"), self.model.step
        if not any(hashlib.sha256(f"step:{s}".encode()).hexdigest() == claimed
                   for s in range(max(0, step - self.max_stale_steps), step + 1)): return "receipt_base_mismatch"
        fr = receipt.get("fingerprint_root")
        if fr is not None and (not isinstance(fr, str) or len(fr) != 64):
            return "receipt_fingerprint_invalid"
        return None

    def submitted(self, client_key: str, task_id: Optional[str]) -> None:
        """The delta for this task is stored: its ticket is used up."""
        t = self.by_client.get(client_key)
        if not t or t.get("taskId") != task_id: return
        self.by_client.pop(client_key, None)
        if self.orch is None: return
        try: self.orch.admission.consume(client_key, task_id)
        except Exception as e: log.warning(f"⚠️ ticket consume persist failed: {e}")

    def restore(self, tickets: Dict[str, Any], round_no: int) -> None:
        """After a restart: take back the round's tickets that can still be used. The caller holds the lock."""
        self.by_client.clear()
        for client_key, t in tickets.items():
            if t.round == round_no and not t.consumed and t.expires_at > time.time():
                self.by_client[client_key] = {"taskId": t.task_id, "createdAt": t.created_at, "round": t.round}
