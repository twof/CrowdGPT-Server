"""What routes ask FastAPI for to reach the dataset state."""
from typing import Annotated

from fastapi import Depends, Request

from crowdgpt_server.dataset.state import DatasetState


async def get_dataset(request: Request) -> DatasetState:
    return request.app.state.dataset


Dataset = Annotated[DatasetState, Depends(get_dataset)]
