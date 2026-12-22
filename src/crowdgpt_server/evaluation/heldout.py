"""The held-out evaluation that goes into a round's record."""
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import requests

from crowdgpt_server.model.state import ModelState

log = logging.getLogger(__name__)


class RoundEvaluator:
    def __init__(self, config: Dict[str, Any], *, round_state: Dict[str, Any], model: ModelState, checkpoint: Path):
        self.config = config                # HARDEN: LOSS_CHECK_MODE is read here
        self.round_state = round_state
        self.model = model
        self.checkpoint = checkpoint

    def evaluate(self, held) -> Optional[dict]:
        """Held-out evaluation for a round, or None when nothing was evaluated.

        A configured loss-check service is the first source. Otherwise an
        ``CROWDGPT_EVAL_URL`` sidecar may return ``{loss, ciLow, ciHigh, windows,
        manifestSha256, modelSha256, source}``. A round without either stays
        explicitly unevaluated; it is never filled with a reported training loss.
        """
        if held is not None:
            try:
                return {"mode": self.config["LOSS_CHECK_MODE"], "loss": f"{float(held):.6f}",
                        "ciLow": None, "ciHigh": None, "windows": None, "source": "loss_check",
                        "manifestSha256": None, "evaluatedAt": datetime.now(timezone.utc).isoformat()}
            except (TypeError, ValueError):
                return None
        url = os.getenv("CROWDGPT_EVAL_URL", "").strip()
        if not url:
            return None
        try:
            r = requests.post(url.rstrip("/") + "/eval", json={
                "round": self.round_state["current_round"], "globalStep": self.model.step,
                "checkpoint": str(self.checkpoint),
            }, timeout=float(os.getenv("CROWDGPT_EVAL_TIMEOUT_S", "1800")))
            if not r.ok:
                log.warning(f"⚠️ evaluator HTTP {r.status_code}: {r.text[:200]}")
                return None
            body = r.json()
            loss = body.get("loss")
            if loss is None:
                return None
            return {"mode": "heldout", "loss": f"{float(loss):.6f}",
                    "ciLow": body.get("ciLow"), "ciHigh": body.get("ciHigh"),
                    "windows": body.get("windows"),
                    "manifestSha256": body.get("manifestSha256"),
                    "modelSha256": body.get("modelSha256"), "source": "eval_service",
                    "evaluatedAt": datetime.now(timezone.utc).isoformat()}
        except Exception as exc:
            log.warning(f"⚠️ evaluator unavailable: {exc}")
            return None
