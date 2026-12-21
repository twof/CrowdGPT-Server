"""Checkpoint downloads, and the list of saved checkpoints for admins."""
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from crowdgpt_server.admin.dependencies import require_admin
from crowdgpt_server.model.dependencies import Files, Model
from crowdgpt_server.model.encoding import stream_f32_file

router = APIRouter()


@router.get("/api/checkpoints", dependencies=[Depends(require_admin)])
def list_checkpoints(model: Model, files: Files):
    checkpoints = []
    for f in files.directory.iterdir():
        if f.name.startswith("model_step_") and f.suffix == ".bin":
            try: checkpoints.append({"step": int(f.stem.split("_")[2]), "size": f.stat().st_size, "mtime": f.stat().st_mtime})
            except Exception: continue
    return {"current_step": model.step, "checkpoints": sorted(checkpoints, key=lambda x: x["step"], reverse=True)}


@router.get("/api/checkpoint")
def get_checkpoint(model: Model, files: Files, format: str = "bf16"):
    if not files.latest.exists(): raise HTTPException(404, "No checkpoint")
    return StreamingResponse(stream_f32_file(files.latest, files.size, format),
        media_type="application/octet-stream",
        headers={"X-Global-Step": str(model.step), "X-Model-Size": str(files.size)})


@router.get("/api/engram_checkpoint")
def get_engram_checkpoint(model: Model, files: Files, format: str = "bf16"):
    if not files.engram_latest.exists(): raise HTTPException(404, "No engram checkpoint")
    return StreamingResponse(stream_f32_file(files.engram_latest, files.engram_size, format),
        media_type="application/octet-stream",
        headers={"X-Global-Step": str(model.step), "X-Engram-Size": str(files.engram_size)})
