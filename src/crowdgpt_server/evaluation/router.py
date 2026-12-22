"""The loss ratchet's settings for admins, and the candidate weights for its evaluator."""
import logging

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse

from crowdgpt_server.admin.dependencies import require_admin
from crowdgpt_server.evaluation.dependencies import Ratchet
from crowdgpt_server.evaluation.ratchet import MODES
from crowdgpt_server.model.dependencies import Model

log = logging.getLogger(__name__)

router = APIRouter()


@router.get("/api/admin/candidate/{part}")
def get_candidate(ratchet: Ratchet, model: Model, part: str, token: str = ""):
    """Guarded by a token that is only valid while the evaluator is being asked, not by the admin secret."""
    if not ratchet.allows(token): raise HTTPException(403, "Invalid or expired token")
    p = ratchet.candidates.get(part)
    if p is None or not p.exists(): raise HTTPException(404, "No candidate")
    return FileResponse(str(p), media_type="application/octet-stream", headers={"X-Global-Step": str(model.step)})


@router.api_route("/api/admin/loss_ratchet", methods=["GET", "POST"], dependencies=[Depends(require_admin)])
def admin_loss_ratchet(ratchet: Ratchet, mode: str = ""):
    config, state = ratchet.config, ratchet.state
    if mode:
        if mode not in MODES: raise HTTPException(400, "mode must be off|log|enforce")
        config["LOSS_CHECK_MODE"] = mode
        log.warning(f"🔧 Loss ratchet mode → {mode}")
    return {"mode": config["LOSS_CHECK_MODE"], "failOpen": config["LOSS_FAIL_OPEN"],
            "tolerance": config["LOSS_TOLERANCE"], "evaluatorConfigured": bool(config["LOSS_CHECK_URL"]),
            "lastAcceptedLoss": state.get("lastAcceptedLoss"),
            "lastAcceptedStep": state.get("lastAcceptedStep"),
            "recent": state["history"][-10:]}
