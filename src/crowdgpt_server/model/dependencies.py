"""What the model routes ask FastAPI for."""
from dataclasses import dataclass
from typing import Annotated, Any, Callable, Dict

from fastapi import Depends, Request

from crowdgpt_server.model.checkpoints import ModelFiles
from crowdgpt_server.model.norm import WeightNorm
from crowdgpt_server.model.publication import PublicationState
from crowdgpt_server.model.state import ModelState
from crowdgpt_server.model.streaming import WeightStreams
from crowdgpt_server.model.stats import RunStats


@dataclass(frozen=True)
class ModelSpec:
    """Which model is being trained. Sizes are float32 parameters."""
    version: str
    config: Dict[str, Any]
    size: int
    engram_size: int
    engram_dim: int


@dataclass(frozen=True)
class Hub:
    """The Hugging Face repository the weights are published to."""
    repo_id: str
    enabled: bool
    upload_interval_hours: float
    direct_downloads: Callable[[], bool]    # whether clients can fetch the current weights from there


async def get_model(request: Request) -> ModelState:
    return request.app.state.model


async def get_model_files(request: Request) -> ModelFiles:
    return request.app.state.model_files


async def get_model_spec(request: Request) -> ModelSpec:
    return request.app.state.model_spec


async def get_weight_norm(request: Request) -> WeightNorm:
    return request.app.state.weight_norm


async def get_published(request: Request) -> PublicationState:
    return request.app.state.published


async def get_hub(request: Request) -> Hub:
    return request.app.state.hub


async def get_run_stats(request: Request) -> RunStats:
    return request.app.state.run_stats


async def get_weight_streams(request: Request) -> WeightStreams:
    return request.app.state.weight_streams


Model = Annotated[ModelState, Depends(get_model)]
Files = Annotated[ModelFiles, Depends(get_model_files)]
Spec = Annotated[ModelSpec, Depends(get_model_spec)]
Norm = Annotated[WeightNorm, Depends(get_weight_norm)]
Published = Annotated[PublicationState, Depends(get_published)]
HubInfo = Annotated[Hub, Depends(get_hub)]
Totals = Annotated[RunStats, Depends(get_run_stats)]
Streams = Annotated[WeightStreams, Depends(get_weight_streams)]
