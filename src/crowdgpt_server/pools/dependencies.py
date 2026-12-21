"""What routes ask FastAPI for to reach the pools."""
from typing import Annotated

from fastapi import Depends, Request

from crowdgpt_server.pools.lag import PoolLag
from crowdgpt_server.pools.state import PoolState
from crowdgpt_server.pools.times import PoolTimes


async def get_pools(request: Request) -> PoolState:
    return request.app.state.pools


async def get_pool_lag(request: Request) -> PoolLag:
    return request.app.state.pool_lag


async def get_pool_times(request: Request) -> PoolTimes:
    return request.app.state.pool_times


Pools = Annotated[PoolState, Depends(get_pools)]
Lag = Annotated[PoolLag, Depends(get_pool_lag)]
Times = Annotated[PoolTimes, Depends(get_pool_times)]
