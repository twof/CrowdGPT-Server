"""The loss ratchet: after a round, an external evaluator measures the held-out loss of the new weights.
If it got worse, the round is logged or undone, depending on LOSS_CHECK_MODE. Round mode only."""
import hashlib
import json
import logging
import math
import os
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import requests
import torch

from crowdgpt_server.model.checkpoints import Checkpoints, ModelFiles
from crowdgpt_server.model.state import ModelState
from crowdgpt_server.public_log import PublicLog

log = logging.getLogger(__name__)

MODES = ("off", "log", "enforce")
HISTORY_MAX = 200


def _write_bf16(path: Path, src: torch.Tensor, n: int, piece: int = 10_000_000) -> str:
    """Write the weights as bf16. Returns the sha256 of the file."""
    h = hashlib.sha256()
    with open(path, "wb") as f:
        for i in range(0, n, piece):
            b = src[i:i + piece].cpu().float().to(torch.bfloat16).view(torch.uint16).numpy().tobytes()
            f.write(b); h.update(b)
    return h.hexdigest()


class LossRatchet:
    def __init__(self, files: ModelFiles, *, model: ModelState, checkpoints: Checkpoints, config: Dict[str, Any], round_state: dict,
                 publog: PublicLog, shard_lock: Any, stats_lock: Any):
        self.files = files
        self.model = model
        self.checkpoints = checkpoints
        self.config = config            # the LOSS_* settings and PUBLIC_URL; an admin can change the mode
        self.round_state = round_state
        self.publog = publog
        self.shard_lock = shard_lock
        self.stats_lock = stats_lock
        self.state_file = files.directory / "loss_ratchet.json"
        self.candidates = {"model": files.directory / "candidate_model_bf16.bin", "engram": files.directory / "candidate_engram_bf16.bin"}
        self.state: Dict[str, Any] = {"lastAcceptedLoss": None, "lastAcceptedStep": None, "history": []}
        self._token: Optional[str] = None       # lets the evaluator download the candidate, while there is one

    @property
    def held_out_loss(self) -> Optional[float]:
        """The last accepted loss, or None while the ratchet is off."""
        return self.state.get("lastAcceptedLoss") if self.config["LOSS_CHECK_MODE"] != "off" else None

    def load(self) -> None:
        try:
            if self.state_file.exists():
                with open(self.state_file, "r", encoding="utf-8") as f: self.state.update(json.load(f))
        except Exception as e: log.error(f"❌ loss_ratchet.json unreadable: {e}")

    def forget(self, *, history: bool = False) -> None:
        """The weights were replaced: the next measurement is the first one."""
        self.state.update({"lastAcceptedLoss": None, "lastAcceptedStep": None})
        if history: self.state["history"] = []
        self._save()

    def finish(self, step_before: int) -> bool:
        """Judge the round that was just applied. False if it was undone."""
        mode, step = self.config["LOSS_CHECK_MODE"], self.model.step
        try: loss = self._ask(step, self._stage())
        except Exception as e: log.error(f"❌ Staging failed: {e}"); loss = None
        finally: self._unstage()
        accepted, reason = self._judge(loss)
        self.state["history"].append({"step": step, "loss": loss, "verdict": "accept" if accepted else "reject", "mode": mode,
                                      "reason": reason, "at": datetime.now(timezone.utc).isoformat()})
        if not accepted and mode == "enforce":
            self.publog.event("loss_ratchet_reject", step=step, loss=loss, reason=reason)
            log.warning(f"🛑 LOSS RATCHET: step {step} REJECTED; rolling back to {step_before}")
            with self.shard_lock:
                if not (self.checkpoints.load_model() and self.checkpoints.load_engram()):
                    log.error("🚨 LOSS RATCHET: rollback reload FAILED; in-memory weights still contain the rejected round")
                with self.stats_lock: self.model.step = step_before
            self._save(); return False
        if not accepted: log.warning(f"🟡 LOSS RATCHET: would reject ({reason})")
        else: log.info(f"🟢 LOSS RATCHET: accepted ({reason})")
        if accepted and loss is not None:
            self.state["lastAcceptedLoss"] = loss; self.state["lastAcceptedStep"] = step
        self._save(); self.checkpoints.save_step(); return True

    def allows(self, token: str) -> bool:
        return bool(self._token and token) and secrets.compare_digest(token, self._token)

    def _judge(self, loss: Optional[float]) -> tuple[bool, str]:
        last, tolerance = self.state.get("lastAcceptedLoss"), self.config["LOSS_TOLERANCE"]
        if loss is None:
            if self.config["LOSS_FAIL_OPEN"]: return True, "evaluator unavailable (fail-open)"
            return False, "evaluator unavailable (fail-closed)"
        if not math.isfinite(loss): return False, "non-finite held-out loss"
        if last is None: return True, f"first measurement, loss={loss:.5f}"
        d = loss - float(last)
        if d <= tolerance: return True, f"delta={d:+.5f} <= tol={tolerance:.5f}"
        return False, f"delta={d:+.5f} > tol={tolerance:.5f}"

    def _stage(self) -> dict:
        """Write the new weights where the evaluator can download them."""
        with self.shard_lock:
            m_sha = _write_bf16(self.candidates["model"], self.model.weights, self.files.size)
            e_sha = _write_bf16(self.candidates["engram"], self.model.engram_weights, self.files.engram_size)
        self._token = secrets.token_urlsafe(24)
        base = self.config["PUBLIC_URL"]
        return {"modelUrl": f"{base}/api/admin/candidate/model?token={self._token}",
                "engramUrl": f"{base}/api/admin/candidate/engram?token={self._token}",
                "format": "bf16", "modelSize": self.files.size, "engramParams": self.files.engram_size,
                "modelSha256": m_sha, "engramSha256": e_sha}

    def _unstage(self) -> None:
        self._token = None
        for p in self.candidates.values():
            try: p.unlink(missing_ok=True)
            except Exception: pass

    def _ask(self, step: int, candidate: dict) -> Optional[float]:
        """The candidate's held-out loss, or None if the evaluator has no answer."""
        url, token = self.config["LOSS_CHECK_URL"], self.config["LOSS_CHECK_TOKEN"]
        if not url:
            log.warning("⚠️ LOSS_CHECK_MODE on but URL empty"); return None
        headers = {"Content-Type": "application/json"}
        if token: headers["Authorization"] = f"Bearer {token}"
        payload = {"step": step, "round": self.round_state["current_round"],
                   "previousAcceptedLoss": self.state.get("lastAcceptedLoss"), "candidate": candidate}
        try:
            r = requests.post(url, json=payload, headers=headers, timeout=self.config["LOSS_TIMEOUT_S"])
            r.raise_for_status()
            loss = float(r.json()["loss"])
            return loss if math.isfinite(loss) else float("nan")
        except Exception as e: log.error(f"❌ Evaluator failed: {e}"); return None

    def _save(self) -> None:
        try:
            self.state["history"] = self.state["history"][-HISTORY_MAX:]
            tmp = self.state_file.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as f: json.dump(self.state, f, indent=2)
            os.replace(tmp, self.state_file)
        except Exception as e: log.error(f"❌ loss_ratchet save failed: {e}")
