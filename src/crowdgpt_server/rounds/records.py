"""What is written down when a round ends: the public log, the signed record and the model's nutrition file."""
import hashlib
import json
import logging
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from crowdgpt_server.evaluation.heldout import RoundEvaluator
from crowdgpt_server.evaluation.ratchet import LossRatchet
from crowdgpt_server.model.publication import PublicationState
from crowdgpt_server.model.state import ModelState
from crowdgpt_server.model.stats import RunStats
from crowdgpt_server.orchestrator.records import build_round_record, digest_of, merkle_root, record_hash, sign_record
from crowdgpt_server.public_log import PublicLog
from crowdgpt_server.traffic import ControlPlaneTraffic

log = logging.getLogger(__name__)


class RoundLog:
    """Without an orchestrator only the public log is written. A failure is logged: the next round starts anyway."""

    def __init__(self, orch: Optional[Any], *, node_id: Optional[str], publog: PublicLog, model: ModelState, ratchet: LossRatchet,
                 evaluator: RoundEvaluator, traffic: ControlPlaneTraffic, run_stats: RunStats, published: PublicationState,
                 tasks: Dict[str, dict], repo_id: str, data_dir: Path):
        self.orch = orch                    # the Orchestrator, or None without one
        self.node_id = node_id or "node-unknown"
        self.publog = publog
        self.model = model
        self.ratchet = ratchet
        self.evaluator = evaluator
        self.traffic = traffic
        self.run_stats = run_stats
        self.published = published
        self.tasks = tasks                  # task id -> what its clients were asked to do
        self.repo_id = repo_id
        self.data_dir = data_dir
        self.bytes_start = {"requests": 0, "bytesIn": 0, "bytesOut": 0}     # the traffic counters when the last record was signed

    def close(self, rnd: int, success: bool, loss_rejected: bool, n_pools: int) -> None:
        try:
            held = self.ratchet.held_out_loss
            row = self.publog.end_round(rnd, self.model.step, bool(success), heldout=held)
            self.publog.event("round_end", round=rnd, step=self.model.step, pools=n_pools, applied=bool(success),
                              rolled_back=bool(loss_rejected), loss=row.get("loss"), heldout=held)
            self.publog.event("round_start", round=rnd + 1, step=self.model.step)
            self._sign(rnd, success, held)
            self.publog.export_static()
        except Exception: pass

    def _sign(self, rnd: int, success: bool, held) -> None:
        if self.orch is None: return
        try:
            view = self.orch.scheduling.load_round(rnd)
            if view is None: return
            opened = datetime.fromtimestamp(view.started_at, tz=timezone.utc).isoformat()
            closed = datetime.now(timezone.utc).isoformat()
            tickets_root, submissions_root, deltas_root = self._roots(rnd)
            prev = None
            prior = self.orch.publication.all_rounds()
            if prior: prev = record_hash(prior[-1]["record"])
            weights_hash = self._model_digest()
            rec = build_round_record(
                round_no=rnd, opened_at=opened, closed_at=closed,
                base_weights=digest_of({"model": weights_hash,
                                        "step": view.global_step - (1 if success else 0)}),
                aggregate_weights=digest_of({"model": weights_hash,
                                             "step": view.global_step}),
                leader=self.node_id, witnesses=(),
                tickets_root=tickets_root, submissions_root=submissions_root,
                deltas_root=deltas_root, prev_record_hash=prev, eval=self.evaluator.evaluate(held),
                bytes_down=max(0, self.traffic.counts["bytesOut"] - self.bytes_start["bytesOut"]),
                bytes_up=max(0, self.traffic.counts["bytesIn"] - self.bytes_start["bytesIn"]),
                code_versions=("3.2",))
            rec = sign_record(rec, self.orch.identity, self.node_id)
            self.orch.publication.publish_round(rnd, rec)
            self._write_nutrition(rec, rnd)
            self._mirror()
            self.bytes_start.update({k: self.traffic.counts[k] for k in self.bytes_start})
            log.info(f"🧾 Signed round record {rnd} ({record_hash(rec)[:12]}…)")
        except Exception as e:
            log.warning(f"⚠️ signed round record failed: {e}")

    def _model_digest(self) -> str:
        h = hashlib.sha256()
        for t in (self.model.weights, self.model.engram_weights):
            if t is None: continue
            view = t.detach().cpu().contiguous().view(torch.uint8).numpy()
            h.update(memoryview(view))
        return h.hexdigest()

    def _roots(self, rnd: int) -> tuple[str, str, str]:
        t_leaves = [digest_of({"ticket": t.ticket_id, "client": t.client_key,
                               "task": t.task_id, "round": t.round})
                    for t in self.orch.admission.load_all(rnd).values()]
        subs = self.orch.submission.load_submissions(round_no=rnd)
        s_leaves = [digest_of({"id": s.submission_id, "client": s.client_key,
                               "content": s.content_sha256, "tokens": s.tokens})
                    for s in subs]
        d_leaves = [digest_of({"content": s.content_sha256, "path": s.delta_path or ""})
                    for s in subs]
        return merkle_root(t_leaves), merkle_root(s_leaves), merkle_root(d_leaves)

    def _write_nutrition(self, rec: dict, rnd: int) -> None:
        try:
            subs = self.orch.submission.load_submissions(round_no=rnd)
            receipts = self.orch.receipts.all(rnd)
            contributors = len({r.get("client_key") for r in receipts if r.get("client_key")})
            nutrition = {
                "schema": "ng-nutrition-1",
                "model": {"repo": self.repo_id, "revision": self.published.revision,
                          "globalStep": int(self.model.step), "baseWeights": rec.get("base_weights"),
                          "aggregateWeights": rec.get("aggregate_weights")},
                "round": int(rnd), "leader": rec.get("leader"),
                "codeVersions": list(rec.get("code_versions") or []),
                "tokens": {"verified": sum(int(s.tokens) for s in subs),
                           "reported": int(self.run_stats.totals.get("totalTokens", 0))},
                "contributors": contributors,
                "trainedParameters": sorted({p for t in self.tasks.values()
                                             for p in (t.get("trainedParams") or [])}),
                "evaluation": rec.get("eval") or {"status": "unevaluated"},
                "limitations": [
                    "Reported training loss is not a held-out evaluation.",
                    "A leader signature is not a witness quorum until P6.6 is operated.",
                    "Bulk weights and deltas live outside the signed record.",
                ],
                "writtenAt": datetime.now(timezone.utc).isoformat(),
            }
            tmp = self.data_dir / "nutrition.json.tmp"
            tmp.write_text(json.dumps(nutrition, indent=2, sort_keys=True), encoding="utf-8")
            os.replace(tmp, self.data_dir / "nutrition.json")
        except Exception as exc:
            log.warning(f"⚠️ nutrition write failed: {exc}")

    def _mirror(self) -> None:
        mirror = os.getenv("CROWDGPT_AUDIT_MIRROR", "").strip()
        if mirror:
            try:
                Path(mirror).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(self.data_dir / "public_rounds.jsonl", mirror)
            except Exception as e:
                log.warning(f"⚠️ audit mirror failed: {e}")
