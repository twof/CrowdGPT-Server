"""What routes ask FastAPI for to reach the pools."""
from typing import Annotated

from fastapi import Depends, Request

from crowdgpt_server.pools.state import PoolState


def get_pools(request: Request) -> PoolState:
    return request.app.state.pools


Pools = Annotated[PoolState, Depends(get_pools)]
