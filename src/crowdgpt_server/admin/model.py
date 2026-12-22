"""Admin control of the model: replace the weights, or publish them now. Every route here needs the admin secret."""
import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request

from crowdgpt_server.admin.dependencies import require_admin
from crowdgpt_server.admin.weights import WeightAdmin
from crowdgpt_server.auth.dependencies import Users
from crowdgpt_server.model.dependencies import Published, Spec
from crowdgpt_server.model.norm import flat_norm
from crowdgpt_server.publishing.uploader import WeightUploader
from crowdgpt_server.status.files import StatusFiles

log = logging.getLogger(__name__)

router = APIRouter(dependencies=[Depends(require_admin)])


async def get_weight_admin(request: Request) -> WeightAdmin:
    return request.app.state.weight_admin


async def get_uploader(request: Request) -> WeightUploader:
    return request.app.state.uploader


async def get_status_files(request: Request) -> StatusFiles:
    return request.app.state.status_files


Weights = Annotated[WeightAdmin, Depends(get_weight_admin)]
Uploader = Annotated[WeightUploader, Depends(get_uploader)]
Status = Annotated[StatusFiles, Depends(get_status_files)]


@router.post("/api/admin/reload")
def reload_checkpoint(weights: Weights, uploader: Uploader, status: Status, step: int = -1):
    weights.reload(step)
    uploader.sync(); status.write(push_hf=True)
    return {"status": "reloaded", "step": weights.model.step}


@router.post("/api/admin/push_hf")
def force_hf_push(uploader: Uploader, status: Status, published: Published):
    published.last_upload = 0
    ok = uploader.upload()
    status.write(push_hf=True)
    return {"status": "uploaded" if ok else "failed"}


@router.post("/api/admin/promote_ema")
def admin_promote_ema(weights: Weights, uploader: Uploader, status: Status, published: Published, push: int = 1):
    """Promote the smoothed disk EMA weights to live weights, reset outer momentum, and optionally push HF."""
    done = weights.promote_average()
    pushed = False
    if push:
        published.last_upload = 0
        pushed = bool(uploader.upload())
    status.write(push_hf=bool(push))
    model, average = weights.model, weights.average
    log.warning(f"✨ Promoted disk EMA → live weights at step {model.step} (‖W‖ {done.norm_before:.2f} → {done.norm_after:.2f}, engram={done.engram}, pushed={pushed})")
    return {
        "status": "promoted_ema", "step": model.step,
        "emaUpdates": average.updates, "emaStep": average.step,
        "engramPromoted": done.engram,
        "normBefore": round(done.norm_before, 3), "normAfter": round(done.norm_after, 3),
        "pushedToHuggingFace": pushed,
    }


@router.post("/api/admin/restore_from_hf")
def admin_restore_from_hf(weights: Weights, uploader: Uploader, status: Status, spec: Spec, revision: str = "", step: int = -1):
    if not uploader.repo.enabled: raise HTTPException(503, "HF disabled")
    if not revision: raise HTTPException(400, "revision required (commit SHA or tag)")
    log.warning(f"🔧 Restore-from-HF: revision={revision[:12]} requested_step={step}")
    hub_step = weights.restore(revision, step)
    if step < 0: step = hub_step
    pushed = uploader.upload()
    try: status.write(push_hf=True)
    except Exception as e: log.error(f"status: {e}")
    wte_norm = flat_norm(weights.model.weights[:spec.config["vocabSize"] * spec.config["dim"]])
    return {"status": "restored", "revision": revision, "step": step, "hf_step": hub_step,
        "model_size": spec.size, "wte_norm": wte_norm, "pushed_to_hf": pushed}


@router.post("/api/admin/reset")
def admin_reset(weights: Weights, uploader: Uploader, status: Status, push: int = 1):
    """Weights back to init; step, tokens, contributions and loss state to 0.
    push=0 skips the Hugging Face upload (use it if HF_REPO_ID is not the repo you want overwritten)."""
    weights.reset()
    if push: uploader.sync()
    status.write(push_hf=bool(push))
    return {"status": "reset", "pushedToHuggingFace": bool(push), "globalStep": weights.model.step}


@router.post("/api/admin/reset_run")
def admin_reset_run(weights: Weights, uploader: Uploader, status: Status, users: Users, dataset: int = 1, pools_and_round: int = 1, push: int = 0):
    """Full fresh run: weights/step/tokens/contributions (as /reset) + optionally the dataset position and the
    live pools/round. Users, tokens and the leaderboard are NOT touched. HF push is off by default."""
    cleared = weights.reset_run(dataset=bool(dataset), pools_and_round=bool(pools_and_round))
    if push: uploader.sync()
    status.write(push_hf=bool(push))
    log.warning(f"🔁 admin reset_run: {cleared} push={bool(push)}")
    return {"ok": True, "cleared": cleared, "globalStep": weights.model.step, "pushedToHuggingFace": bool(push),
            "usersPreserved": len(users.db.get("users", {}))}
