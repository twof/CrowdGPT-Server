"""Which deltas each client has handed in this round: quotas, repeats, and the record that survives a restart."""
import hashlib
import logging
from typing import Any, Dict, Optional

from crowdgpt_server.client_ip import get_subnet
from crowdgpt_server.model.state import ModelState
from crowdgpt_server.pools.state import PoolState
from crowdgpt_server.tasks.tickets import TaskTickets
from crowdgpt_server.traffic import Refusals

log = logging.getLogger(__name__)


class SubmissionLedger:
    def __init__(self, orch: Optional[Any], *, model: ModelState, round_state: Dict[str, Any], pools: PoolState, tasks: Dict[str, dict],
                 tickets: TaskTickets, refusals: Refusals, limits: Dict[str, Any]):
        self.orch = orch                            # the Orchestrator, or None without one
        self.model = model
        self.round_state = round_state
        self.pools = pools
        self.tasks = tasks                          # task id -> what its clients were asked to do
        self.tickets = tickets
        self.refusals = refusals
        self.limits = limits
        self.per_client: Dict[tuple, int] = {}      # (round, client key) -> deltas stored
        self.per_subnet: Dict[tuple, int] = {}      # (round, subnet) -> deltas stored
        self.last_submit: Dict[str, float] = {}     # client key -> when its last delta was stored

    def over_quota(self, client_key: str, client_ip: str) -> Optional[str]:
        """The limit this client has reached in this round, or None."""
        rnd = self.round_state["current_round"]
        lc, ls = self.limits["MAX_SUBMISSIONS_PER_CLIENT_ROUND"], self.limits["MAX_SUBMISSIONS_PER_SUBNET_ROUND"]
        if lc > 0 and self.per_client.get((rnd, client_key), 0) >= lc: return "client_round_limit"
        if ls > 0 and self.per_subnet.get((rnd, get_subnet(client_ip)), 0) >= ls: return "subnet_round_limit"
        return None

    def count(self, client_key: str, client_ip: str, task_id: Optional[str]) -> None:
        """A delta was stored: count it, and use up the ticket of its task."""
        rnd = self.round_state["current_round"]
        self.per_client[(rnd, client_key)] = self.per_client.get((rnd, client_key), 0) + 1
        sn = (rnd, get_subnet(client_ip)); self.per_subnet[sn] = self.per_subnet.get(sn, 0) + 1
        if len(self.per_client) > 5000:
            for d in (self.per_client, self.per_subnet):
                for k in [k for k in d if k[0] < rnd]: del d[k]
        self.tickets.submitted(client_key, task_id)

    def duplicate(self, reason: str, client_key: str = "") -> dict:
        """A refusal that answers HTTP 200 {"status": "success"} — the peer believes it worked.

        That is deliberate (the client must not retry a delta the coordinator will never take),
        but it made these drops invisible: `not_pool_member`, `pool_gone`, `stale_round` and the
        quota limits left no trace anywhere.  They are counted in the same ledger as the HTTP
        refusals, so /fl/round_status shows work that was silently thrown away.
        """
        if client_key: self.refusals.duplicate(reason, client_key)
        return {"status": "success", "duplicate": True, "reason": reason, "globalStep": self.model.step,
                "normalized": False, "round": self.round_state["current_round"], "loss": None, "savedPath": None}

    def already_submitted(self, client_key: str, task_id: Optional[str]) -> bool:
        """True when this client's delta for the task is already stored in its pool.

        A submit whose response was lost (proxy 524/502 after the coordinator had
        accepted the delta) is retried with the same, now-consumed ticket. Answering
        from the pool turns that retry into a replay of the landed outcome instead
        of a ticket_consumed 403 the client reports as a lost round.
        """
        if not client_key or not task_id: return False
        task = self.tasks.get(task_id)
        pool_id = task.get("poolId") if task else None
        pool = self.pools.by_id.get(pool_id) if pool_id else None
        if pool and client_key in pool.get("deltas", {}): return True
        # The pool row is popped as soon as the pool completes — often before a
        # lost-response retry arrives (and the retrying client is usually the last
        # member, whose submit completed the pool). The participating-clients
        # record and the orchestrator's submission log survive the pop within the round.
        participating = self.round_state.get("participating_clients")
        entry = participating.get(client_key) if isinstance(participating, dict) else None
        if entry and entry.get("submitted") and (not pool_id or entry.get("poolId") == pool_id): return True
        if self.orch is not None and pool_id:
            try:
                return any(s.client_key == client_key
                           for s in self.orch.submission.load_submissions(pool_id=pool_id))
            except Exception:
                return False
        return False

    def record(self, pool: dict, client_key: str, delta_path: str, meta: dict, user_uuid: Optional[str] = None) -> None:
        """Write a stored delta to the orchestrator's database. A failure is logged: the round goes on from memory."""
        if self.orch is None: return
        try:
            content = meta.get("checksum")
            if content:
                key = hashlib.sha256(f"{meta.get('ticketId') or 'no-ticket'}:{content}".encode()).hexdigest()
            else:
                key = hashlib.sha256(f"path:{pool['pool_id']}:{client_key}:{delta_path}".encode()).hexdigest()
            ticket = self.orch.admission.get(client_key)
            loss = meta.get("loss")
            self.orch.submission.record_submission(
                client_key=client_key, round_no=self.round_state["current_round"],
                content_sha256=key, ticket_id=(ticket.ticket_id if ticket else None),
                pool_id=pool["pool_id"], delta_path=delta_path,
                tokens=int(meta.get("tokensProcessed", 0) or 0),
                steps=int(meta.get("localSteps", 0) or 0),
                loss_reported=None if loss is None else f"{float(loss):.6f}",
                user_uuid=user_uuid,
            )
        except Exception as e:
            log.warning(f"⚠️ submission persist failed: {e}")
