"""What the upload routes ask FastAPI for."""
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Optional

from fastapi import Depends, Request

from crowdgpt_server.uploads.finalize import UploadFinalizer
from crowdgpt_server.uploads.intake import UploadIntake
from crowdgpt_server.uploads.lane import UploadLane
from crowdgpt_server.uploads.sessions import UploadSessions


@dataclass(frozen=True)
class ObjectUploads:
    store: Optional[Any]    # the orchestrator's LocalObjectStore; None when disabled
    tmp_dir: Path           # where an object is written until its hash is checked
    max_bytes: int


async def get_object_uploads(request: Request) -> ObjectUploads:
    return request.app.state.object_uploads


async def get_upload_sessions(request: Request) -> UploadSessions:
    return request.app.state.upload_sessions


async def get_upload_intake(request: Request) -> UploadIntake:
    return request.app.state.upload_intake


async def get_upload_finalizer(request: Request) -> UploadFinalizer:
    return request.app.state.upload_finalizer


async def get_upload_lane(request: Request) -> UploadLane:
    return request.app.state.upload_lane


Objects = Annotated[ObjectUploads, Depends(get_object_uploads)]
Sessions = Annotated[UploadSessions, Depends(get_upload_sessions)]
Intake = Annotated[UploadIntake, Depends(get_upload_intake)]
Finalizer = Annotated[UploadFinalizer, Depends(get_upload_finalizer)]
Lane = Annotated[UploadLane, Depends(get_upload_lane)]
