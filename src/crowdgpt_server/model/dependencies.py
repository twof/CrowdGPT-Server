"""What the model routes ask FastAPI for."""
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from fastapi import Depends, Request

from crowdgpt_server.model.state import ModelState


@dataclass(frozen=True)
class ModelFiles:
    """Where the checkpoints are, and how many float32 parameters each kind holds."""
    directory: Path
    latest: Path
    engram_latest: Path
    size: int
    engram_size: int


def get_model(request: Request) -> ModelState:
    return request.app.state.model


def get_model_files(request: Request) -> ModelFiles:
    return request.app.state.model_files


Model = Annotated[ModelState, Depends(get_model)]
Files = Annotated[ModelFiles, Depends(get_model_files)]
