"""What the upload routes ask FastAPI for."""
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Optional

from fastapi import Depends, Request


@dataclass(frozen=True)
class ObjectUploads:
    store: Optional[Any]    # the orchestrator's LocalObjectStore; None when disabled
    tmp_dir: Path           # where an object is written until its hash is checked
    max_bytes: int


async def get_object_uploads(request: Request) -> ObjectUploads:
    return request.app.state.object_uploads


Objects = Annotated[ObjectUploads, Depends(get_object_uploads)]
