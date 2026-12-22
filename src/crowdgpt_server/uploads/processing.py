"""Takes a submitted delta: unpacks it, checks it against its task, stores it in its pool and credits the work."""
import gzip
import json
import logging
import math
import os
import struct
import tempfile
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO, Callable, Dict, Optional

from fastapi import HTTPException, Request

from crowdgpt_server.auth.dependencies import get_current_user
from crowdgpt_server.auth.store import UserStore
from crowdgpt_server.bans import ban_subnet
from crowdgpt_server.crosschecks.pools import PoolCrossCheck
from crowdgpt_server.model.checkpoints import Checkpoints
from crowdgpt_server.model.state import ModelState
from crowdgpt_server.model.stats import RunStats
from crowdgpt_server.pools.compat import norm_opt
from crowdgpt_server.pools.completion import PoolCompletion
from crowdgpt_server.pools.lifecycle import PoolLifecycle
from crowdgpt_server.pools.state import PoolState
from crowdgpt_server.public_log import PublicLog
from crowdgpt_server.status.files import StatusFiles
from crowdgpt_server.tasks.tickets import TaskTickets
from crowdgpt_server.uploads.delta import DeltaReader, UploadedDelta
from crowdgpt_server.uploads.ledger import SubmissionLedger

log = logging.getLogger(__name__)


@dataclass(eq=False)
class Submission:
    """One delta on its way to its pool, with what its header claims once that is checked."""
    client_key: str
    client_ip: str
    request: Request
    init: Dict[str, Any]                    # what the client said when it started the upload
    delta: UploadedDelta = field(default_factory=UploadedDelta)
    path: Optional[str] = None              # the stored file, until its pool has it
    body: Dict[str, Any] = field(default_factory=dict)      # the header
    task_id: Optional[str] = None
    task: Dict[str, Any] = field(default_factory=dict)
    schema: str = ""
    cross_check: bool = False
    optimizer: str = ""
    paradigm: str = "backprop"
    diloco_inner: int = 0
    rank: int = 0
    local_steps: int = 1
    optimizer_steps: int = 0
    accum: int = 0
    loss: Optional[float] = None
    meta: Dict[str, Any] = field(default_factory=dict)      # the header of the stored file


@dataclass(kw_only=True, eq=False)
class SubmissionProcessor:
    ledger: SubmissionLedger
    reader: DeltaReader
    tickets: TaskTickets
    tasks: Dict[str, dict]                  # task id -> what its clients were asked to do
    pools: PoolState
    round_state: Dict[str, Any]
    model: ModelState
    hardware: Dict[str, dict]               # client key -> what it reported about itself
    cross_checks: PoolCrossCheck
    lifecycle: PoolLifecycle
    completion: PoolCompletion
    users: UserStore
    stats: RunStats
    stats_lock: Any
    checkpoints: Checkpoints
    status_files: StatusFiles
    publog: PublicLog
    deltas: Path                            # directory of the stored deltas
    work: Path                              # directory for temporary files
    limits: Dict[str, Any]
    norms: Dict[str, Any]                   # DELTA_NORM_BASE and DELTA_NORM_ABSOLUTE_MAX
    full_rank: int
    cross_check: Dict[str, Any]
    round_config: Dict[str, Any]
    max_header_bytes: int                   # a submit header is metadata JSON, never delta bytes
    max_unpacked_bytes: int
    # Deltas must carry the 4.13 projection once the anchor has passed. The version header alone
    # is not enough: a build that omits it, or a task whose createdAt the client ignored, still
    # uploads a `plain` delta and the pool silently pairs it with an `embproj1` one. The server
    # never read deltaSchema at all, so that pair only showed up as norm_ratio ~3 and cos ~0.07.
    projected_since: str
    plausible_loss: Callable[[float], bool]

    def __post_init__(self):
        self.slots = threading.BoundedSemaphore(max(1, self.limits["MAX_CONCURRENT_UPLOADS"]))
        self._save_lock = threading.Lock()

    def submit(self, path: str, client_ip: str, client_key: str, request: Request, init_meta: Optional[dict],
               slot_wait_s: Optional[float] = None) -> dict:
        """Process the upload at `path` once a slot is free."""
        # Fail fast when no slot is free instead of queueing inside the request: a
        # proxied submit is cut by the proxy timeout (~100s, HTTP 524) long before
        # the old 800s wait expired, while the queued work then ran anyway and
        # consumed the ticket the client had written off. A 503 + Retry-After lets
        # the client wait outside the request (chunked finalize is resumable).
        wait_s = self.limits["UPLOAD_SLOT_WAIT_S"] if slot_wait_s is None else slot_wait_s
        try: wait_s = max(1.0, float(wait_s))
        except Exception: wait_s = float(self.limits["UPLOAD_SLOT_WAIT_S"])
        if not self.slots.acquire(timeout=wait_s):
            raise HTTPException(status_code=503, detail="Server busy", headers={"Retry-After": "120"})
        try: return self.unpack(path, client_ip, client_key, request, init_meta)
        finally: self.slots.release()

    def unpack(self, path: str, client_ip: str, client_key: str, request: Request, init_meta: Optional[dict] = None) -> dict:
        """Process the upload at `path`, which may be gzipped."""
        unpacked = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".dec", dir=str(self.work)) as tmp:
                unpacked = tmp.name
            size = 0
            with open(path, 'rb') as f:
                gzipped = f.read(2) == b"\x1f\x8b"; f.seek(0)
                with open(unpacked, 'wb') as out, (gzip.open(f, 'rb') if gzipped else f) as source:
                    while True:
                        chunk = source.read(1024 * 1024)
                        if not chunk: break
                        size += len(chunk)
                        if size > self.max_unpacked_bytes:
                            raise HTTPException(status_code=413, detail="Decompressed payload too large" if gzipped else "Payload too large")
                        out.write(chunk)
            return self.process(unpacked, client_ip, client_key, request, init_meta)
        finally:
            if unpacked and os.path.exists(unpacked):
                try: os.unlink(unpacked)
                except Exception: pass

    def process(self, path: str, client_ip: str, client_key: str, request: Request, init_meta: Optional[dict] = None) -> dict:
        """Process an unpacked upload: a length, a JSON header and the values of the delta."""
        replay = self._check_ticket(path, client_key, init_meta)
        if replay is not None: return replay
        sub = Submission(client_key, client_ip, request, init_meta or {})
        try:
            with open(path, 'rb') as f:
                sub.body = self._read_header(f, sub.init)
                over = self.ledger.over_quota(client_key, client_ip)
                if over:
                    log.warning(f"🚫 {client_key} over quota ({over}); delta discarded")
                    return self.ledger.duplicate(over, client_key)
                self.reader.read(f, sub.body, sub.delta, client_key, client_ip)
            sub.task_id = sub.body.get("taskId")
            task = self.tasks.get(sub.task_id)
            if task is None: raise HTTPException(status_code=404, detail="Task expired")
            sub.task = task
            if task.get("round") != self.round_state["current_round"]:
                log.info(f"🚫 {client_key}: stale submission — task round {task.get('round')}, current round {self.round_state['current_round']}")
                return self.ledger.duplicate("stale_round", client_key)
            self._check_schema(sub)
            self._record_training_rule(sub)
            self._check_pace(sub)
            self._read_claims(sub)
            self._write(sub)
            stored_path = sub.path
            dropped = self._add_to_pool(sub)
            if dropped is not None: return dropped
            self._credit(sub)
            return {"status": "success", "globalStep": self.model.step, "normalized": sub.meta["normalized"],
                    "round": self.round_state["current_round"], "loss": sub.loss, "savedPath": stored_path}
        finally:
            sub.delta.discard()
            if sub.path and os.path.exists(sub.path):
                try: os.unlink(sub.path)
                except Exception: pass

    def _check_ticket(self, path: str, client_key: str, init_meta: Optional[dict]) -> Optional[dict]:
        """Refuse a delta without a valid ticket. Returns the answer to give when the delta landed before."""
        init = init_meta or {}
        reason = self.tickets.rejection(client_key, task_id=init.get("taskId"), ticket_id=init.get("ticketId"))
        if reason in ("ticket_expired", "ticket_mismatch", "ticket_task_mismatch", "ticket_consumed", "base_weights_changed"):
            task_id = init.get("taskId") or self._header_task_id(path)
            # base_weights_changed is checked before `consumed` in TaskTickets.rejection, so a
            # landed delta retried late (online mode advances ModelState.step per pool) must
            # still replay when already_submitted proves the delta landed.
            if reason in ("ticket_consumed", "ticket_expired", "base_weights_changed") and self.ledger.already_submitted(client_key, task_id):
                log.info(f"♻️ {client_key}: retry after a lost response; delta already stored, replaying success")
                return self.ledger.duplicate("already_submitted", client_key)
            log.warning(f"🚫 {client_key}: ticket rejected ({reason})")
            raise HTTPException(status_code=403, detail={"reason": reason})
        reason = self.tickets.receipt_rejection(client_key, init_meta)
        if reason:
            log.warning(f"🚫 {client_key}: receipt rejected ({reason})")
            raise HTTPException(status_code=403, detail={"reason": reason})
        return None

    def _header_task_id(self, path: str) -> Optional[str]:
        """taskId from a payload header, or None when it cannot be read safely.

        The 4-byte length is client-controlled: a forged one would make the server read a whole
        delta into memory just to look for a taskId, so anything above max_header_bytes is
        refused without reading.
        """
        try:
            with open(path, 'rb') as f:
                raw = f.read(4)
                if len(raw) < 4: return None
                n = int.from_bytes(raw, "little")
                if n == 0 or n > self.max_header_bytes:
                    log.warning(f"⚠️ submit header length {n:,} refused (cap {self.max_header_bytes:,} B)")
                    return None
                body = json.loads(f.read(n).decode("utf-8"))
            tid = body.get("taskId") if isinstance(body, dict) else None
            return str(tid) if tid else None
        except Exception:
            return None

    def _read_header(self, f: BinaryIO, init: Dict[str, Any]) -> dict:
        size = f.read(4)
        if len(size) < 4: raise HTTPException(status_code=400, detail="Invalid payload")
        n = struct.unpack('<I', size)[0]
        if n > self.max_header_bytes:
            raise HTTPException(status_code=400, detail="Header too large")
        raw = f.read(n)
        if len(raw) < n: raise HTTPException(status_code=400, detail="Incomplete JSON")
        body = json.loads(raw.decode('utf-8'))
        if init:
            for k in ("taskId", "weightFormat", "hasEngram", "engramSparseCount"):
                if k in init and body.get(k) != init.get(k):
                    raise HTTPException(status_code=400, detail=f"Init mismatch: {k}")
            if "engramCodec" in init:
                announced = str(init.get("engramCodec") or "bf16").strip().lower()
                if str(body.get("engramCodec") or "bf16").strip().lower() != announced:
                    raise HTTPException(status_code=400, detail="Init mismatch: engramCodec")
        return body

    def projection_required(self) -> bool:
        try:
            anchor = datetime.fromisoformat(self.projected_since.replace("Z", "+00:00"))
            return datetime.now(timezone.utc) >= anchor
        except Exception:
            return False

    def _check_schema(self, sub: Submission) -> None:
        sub.schema = str(sub.body.get("deltaSchema") or "").strip()
        if self.projection_required() and sub.schema != "embproj1":
            log.warning(f"🚫 {sub.client_key}: delta schema '{sub.schema or 'missing'}' after the "
                        f"projection anchor {self.projected_since} — refusing; the client must run 4.13+")
            raise HTTPException(status_code=426, detail={
                "status": "update_required", "minVersion": "4.13",
                "reason": "projection_required",
                "message": "This delta has no embedding projection; update the client to 4.13+."})

    def _record_training_rule(self, sub: Submission) -> None:
        """Keep how the client says it trained, for the cross-check of its pool."""
        body, task, client_key = sub.body, sub.task, sub.client_key
        sub.cross_check = bool(body.get("crossCheckUsed", False))
        sub.optimizer = (body.get("actualOptimizer") or "").lower()
        # Which training rule produced this delta, and how many local steps
        # it took between synchronisations. Both are advisory: a delta is one
        # flat vector, so the server cannot prove them, only check the round
        # agrees (see solo_check.check_round_paradigms).
        sub.paradigm = (body.get("paradigm") or "backprop")
        try: sub.diloco_inner = int(body.get("dilocoInner") or 0)
        except (TypeError, ValueError): sub.diloco_inner = 0
        self.cross_checks.paradigms[client_key] = {"submissionId": client_key,
                                                   "paradigm": sub.paradigm,
                                                   "dilocoInner": sub.diloco_inner}
        if str(sub.paradigm).strip().lower() != "backprop":
            log.info("🧠 %s: submitted a %s update (inner=%d); the merge path is "
                     "still the whole-model layout, so this is recorded not verified",
                     client_key, sub.paradigm, sub.diloco_inner)
        if body.get("soloModule") is not None:
            self.cross_checks.solo_modules[client_key] = {"submissionId": client_key,
                                                          "soloModule": body.get("soloModule"),
                                                          "soloModules": body.get("soloModules"),
                                                          "soloSplit": body.get("soloSplit")}
        autocast = task.get("targetAutocast")
        if autocast and autocast != "any" and sub.cross_check:
            native = ((self.hardware.get(client_key) or {}).get("autocast") or "any").lower()
            if native in ("bf16", "fp32") and native != autocast:
                log.info(f"ℹ️ {client_key}: pool forced {autocast}, client native {native}")
        # Pre-v2.7 clients don't report actualOptimizer, so an arriving
        # delta implies the client either honored targetOptimizer or the
        # v2.0+ client logic would have aborted the round. Record the
        # expected optimizer in the delta metadata for post-hoc analysis.
        expected = norm_opt(task.get("targetOptimizer"))
        if sub.optimizer and expected not in ("any", "") and norm_opt(sub.optimizer) != expected:
            log.warning(f"⚠️ {client_key}: optimizer mismatch actual={norm_opt(sub.optimizer)} target={expected}")

    def _matches_task(self, sub: Submission) -> bool:
        """Whether the client ran exactly the steps, batch size and seed it was given."""
        if not (sub.cross_check and self.cross_check["ENABLED"]): return False
        pairs = [(sub.task.get(target), sub.body.get(actual)) for target, actual in
                 (("targetLocalSteps", "actualSteps"), ("targetBatchSize", "actualBatchSize"), ("targetSeed", "actualSeed"))]
        try: return all(target is not None and actual is not None and int(actual) == int(target) for target, actual in pairs)
        except (TypeError, ValueError): return False

    def _check_pace(self, sub: Submission) -> None:
        """Refuse a delta that came too soon after its task, or after the client's previous one."""
        matches = self._matches_task(sub)
        shortest, client_key = self.limits["MIN_TRAIN_TIME_S"], sub.client_key
        if shortest > 0 and not matches:
            issued_at = self.tickets.issued_at(client_key, sub.task_id)
            if issued_at is not None:
                elapsed = time.time() - issued_at
                if elapsed < shortest:
                    log.warning(f"🚫 {client_key}: submit after {elapsed:.0f}s < {shortest}s")
                    raise HTTPException(status_code=429, detail=f"Minimum training time not met: {elapsed:.0f}s",
                                        headers={"Retry-After": str(int(shortest - elapsed) + 1), "X-Status": "wait"})
        interval = self.limits["MIN_SUBMIT_INTERVAL_S"]
        if interval > 0 and not matches:
            last = self.ledger.last_submit.get(client_key, 0)
            if last > 0:
                since = time.time() - last
                if since < interval:
                    raise HTTPException(status_code=429, detail=f"Minimum submit interval not met: {since:.0f}s",
                                        headers={"Retry-After": str(int(interval - since) + 1), "X-Status": "wait"})

    def _read_claims(self, sub: Submission) -> None:
        """The rank, steps and loss the client reports, bounded by what its task allows."""
        body, client_key = sub.body, sub.client_key
        try: rank = int(body.get("loraRank", self.full_rank) or self.full_rank)
        except Exception: rank = self.full_rank
        sub.rank = rank if rank > 0 else self.full_rank
        try: local_steps = int(body.get("localSteps", 1) or 1)
        except Exception: local_steps = 1
        if local_steps <= 0: local_steps = 1
        local_steps = min(local_steps, self.limits["MAX_LOCAL_STEPS"])
        # The token cap, merge weight and norm limit all grow with localSteps,
        # so never credit more steps than the task assigned.
        try: assigned_steps = int(sub.task.get("targetLocalSteps") or 0)
        except (TypeError, ValueError): assigned_steps = 0
        if 0 < assigned_steps < local_steps:
            log.warning(f"⚠️ {client_key}: localSteps {local_steps} clamped to assigned {assigned_steps}")
            local_steps = assigned_steps
        sub.local_steps = local_steps
        # A3: the client reports the optimizer steps it actually took (and its accum), so the
        # aggregate can be normalised by steps instead of by an assumed trajectory length.
        # Absent fields mean a legacy client; they are stored as absent, never guessed.
        try: opt_steps = int(body.get("optimizerSteps") or 0)
        except Exception: opt_steps = 0
        sub.optimizer_steps = min(max(opt_steps, 0), local_steps)
        try: accum = int(body.get("accum") or 0)
        except Exception: accum = 0
        sub.accum = min(max(accum, 0), self.limits["MAX_LOCAL_STEPS"])
        loss = body.get("loss", sub.init.get("loss"))
        try:
            if loss is not None:
                loss = float(loss)
                if math.isnan(loss) or math.isinf(loss): loss = None
        except Exception: loss = None
        if loss is not None and not self.plausible_loss(loss):
            log.warning(f"🚫 {client_key}: implausible reported loss {loss}")
            self.publog.event("implausible_loss", client=self.publog.who(client_key), loss=loss)
            raise HTTPException(status_code=400, detail={"reason": "implausible_loss"})
        sub.loss = loss

    def max_norm(self, local_steps: Optional[int], rank: Optional[int] = None) -> float:
        """The norm above which a delta is scaled down."""
        steps = max(1, int(local_steps or 1))
        base = self.norms["DELTA_NORM_BASE"] * math.sqrt(steps / 100.0)
        return base * (math.sqrt(rank / self.full_rank) if rank and rank < self.full_rank else 1.0)

    def bounded_tokens(self, body: dict, client_key: str, local_steps: int) -> int:
        """The tokens the client claims, up to what its steps and the time since its task allow."""
        try: claimed = max(0, int(body.get("tokensProcessed", 0) or 0))
        except Exception: claimed = 0
        issued_at = self.tickets.issued_at(client_key, body.get("taskId"))
        if issued_at is not None:
            age = max(1.0, time.time() - issued_at)
        else:
            if self.limits["REQUIRE_TASK_TICKET"]: raise HTTPException(status_code=403, detail="No task issued to this client")
            age = self.round_config["MAX_ROUND_HOURS"] * 3600.0
        cap = int(min(local_steps * self.limits["MAX_TOKENS_PER_STEP"], age * self.limits["MAX_TOKENS_PER_SEC"]))
        if claimed > cap:
            log.warning(f"⚠️ {client_key}: tokens {claimed:,} clamped to {cap:,}")
            claimed = cap
        return claimed

    def _write(self, sub: Submission) -> None:
        """Write the delta where the aggregation reads it, scaled down if its norm is above the limit."""
        body, delta, client_key = sub.body, sub.delta, sub.client_key
        max_allowed = self.max_norm(sub.local_steps, sub.rank)
        abs_max = max(self.norms["DELTA_NORM_ABSOLUTE_MAX"], max_allowed * 3)
        if delta.submitted_norm > abs_max:
            ban_subnet(self.publog, sub.client_ip, f"delta norm {delta.submitted_norm:.0f} > {abs_max:.0f}")
            raise HTTPException(status_code=400, detail=f"Delta too large ({delta.submitted_norm:.2f})")
        ts = int(time.time() * 1000)
        safe_key = client_key.replace(":", "_").replace(".", "_")
        sub.path = str(self.deltas / f"delta_{safe_key}_{ts}.bin")
        sub.meta = {
            "nodeKey": client_key, "nodeIp": sub.client_ip,
            "ticketId": (sub.init.get("ticketId") or body.get("ticketId")),
            "checksum": (sub.init.get("checksum") or body.get("checksum")),
            "deltaSchema": sub.schema,
            "delta_norm": delta.norm, "rank": sub.rank, "loss": sub.loss,
            "localSteps": sub.local_steps, "tokensProcessed": self.bounded_tokens(body, client_key, sub.local_steps),
            **({"optimizerSteps": sub.optimizer_steps, "accum": sub.accum} if sub.optimizer_steps > 0 else {}),
            "normalized": False, "submittedAt": int(time.time() * 1000), "weightFormat": "bf16",
            "shardId": sub.task.get("shardId"), "taskId": sub.task_id, "crossCheckUsed": sub.cross_check,
            "actualSeed": body.get("actualSeed"), "actualSteps": body.get("actualSteps"),
            "actualBatchSize": body.get("actualBatchSize"), "actualOptimizer": sub.optimizer,
            **({"soloModule": body.get("soloModule"), "soloModules": body.get("soloModules"),
                "soloSplit": body.get("soloSplit")} if body.get("soloModule") is not None else {}),
            "paradigm": sub.paradigm, "dilocoInner": sub.diloco_inner,
            "expected_optimizer": norm_opt(sub.task.get("targetOptimizer")),
            # A dense delta is aggregated like any other; this only records that it came in
            # on the deprecated transport, and how much of it survived the strip, so the log
            # and the round record can show it without re-reading the whole file.
            # `baseCodec` is set by UploadedDelta.write when the strip succeeded.
            **({"deprecated": "dense", "submittedNorm": round(delta.submitted_norm, 4)}
               if delta.deprecated else {}),
            **({"engramCodec": delta.engram_codec} if delta.engram_indices is not None else {}),
        }
        delta.write(sub.path, sub.meta, max_allowed, client_key)
        delta.discard()

    def _add_to_pool(self, sub: Submission) -> Optional[dict]:
        """Hand the stored file to its pool. Returns the answer to give when the pool no longer takes it."""
        client_key, tokens = sub.client_key, sub.meta["tokensProcessed"]
        complete = False
        with self.pools.lock:
            if self.round_state.get("is_aggregating", False):
                log.warning(f"🚫 {client_key}: round ended during upload; discarding")
                return self.ledger.duplicate("round_ended_during_upload", client_key)
            over = self.ledger.over_quota(client_key, sub.client_ip)
            if over:
                log.warning(f"🚫 {client_key} over quota ({over}); discarded")
                return self.ledger.duplicate(over, client_key)
            pool_id = sub.task.get("poolId")
            pool = self.pools.by_id.get(pool_id) if pool_id else None
            if not pool or pool["status"] != "training":
                log.warning(f"🚫 {client_key}: pool {pool_id} missing/not training")
                return self.ledger.duplicate("pool_gone", client_key)

            # NEW: the submitter must be one of the clients the server
            # itself placed in this pool. Closes the "fill remaining
            # delta slots from outside" attack even if an attacker gets
            # past submit_init via a stale uploadId or direct /fl/submit.
            if client_key not in pool["clients"]:
                log.warning(f"🚫 {client_key}: not a member of pool {pool_id} — rejecting submission")
                return self.ledger.duplicate("not_pool_member", client_key)

            if client_key in pool["deltas"]:
                log.warning(f"🚫 {client_key}: already submitted to {pool_id}")
                return self.ledger.duplicate("already_submitted", client_key)
            self.ledger.count(client_key, sub.client_ip, sub.task_id)
            pool["deltas"][client_key] = sub.path
            pool.setdefault("submitted_at", {})[client_key] = time.time()
            self.ledger.record(pool, client_key, sub.path, sub.meta,
                               user_uuid=((get_current_user(sub.request, self.users) or {}).get("uuid")))
            sub.path = None
            self.pools.by_client.pop(client_key, None)
            entry = self.round_state["participating_clients"].get(client_key)
            if entry is None:
                self.round_state["participating_clients"][client_key] = {
                    "joined": time.time(), "submitted": True, "ultimatum_sent": False, "poolId": pool_id}
            else:
                entry["submitted"] = True; entry["ultimatum_sent"] = False; entry["poolId"] = pool_id
            filled = f"{len(pool['deltas'])}/{len(pool['clients'])}"
            log.info(f"📥 {client_key} → pool {pool_id} ({filled}, chunk={pool['chunk_idx']}, "
                     f"norm={sub.delta.norm:.2f}, cc={sub.cross_check}, "
                     f"tgt_opt={norm_opt(sub.task.get('targetOptimizer'))}, "
                     f"tokens={tokens:,})")
            self.publog.event("submission", user=self.publog.who(client_key), tokens=tokens, pool=pool_id, filled=filled, cross_check=sub.cross_check)
            complete = self.lifecycle.maybe_complete(pool)
            self.ledger.last_submit[client_key] = time.time()
        if complete: self.completion.spawn(pool)
        return None

    def _credit(self, sub: Submission) -> None:
        tokens = sub.meta["tokensProcessed"]
        with self.stats_lock:
            self.stats.add(tokens=tokens, steps=sub.local_steps, loss=sub.loss, rank=sub.rank)
        user = get_current_user(sub.request, self.users)
        if user: self.users.credit(user["uuid"], tokens, sub.local_steps)
        with self._save_lock:
            # The crash-recovery record only; the display files (status.json,
            # leaderboard.json, public log) are debounced by the status writer, so a
            # submission's latency no longer scales with the size of users.json.
            self.checkpoints.save_state()
        self.status_files.mark_dirty()
