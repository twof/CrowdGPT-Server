"""What routes ask FastAPI for to reach the pools."""
from typing import Annotated

from fastapi import Depends, Request

from crowdgpt_server.pools.completion import PoolCompletion
from crowdgpt_server.pools.lag import PoolLag
from crowdgpt_server.pools.lifecycle import PoolLifecycle
from crowdgpt_server.pools.state import PoolState
from crowdgpt_server.pools.times import PoolTimes


async def get_pools(request: Request) -> PoolState:
    return request.app.state.pools


async def get_pool_lag(request: Request) -> PoolLag:
    return request.app.state.pool_lag


async def get_pool_times(request: Request) -> PoolTimes:
    return request.app.state.pool_times


async def get_pool_lifecycle(request: Request) -> PoolLifecycle:
    return request.app.state.pool_lifecycle


async def get_pool_completion(request: Request) -> PoolCompletion:
    return request.app.state.pool_completion


Pools = Annotated[PoolState, Depends(get_pools)]
Lag = Annotated[PoolLag, Depends(get_pool_lag)]
Times = Annotated[PoolTimes, Depends(get_pool_times)]
Lifecycle = Annotated[PoolLifecycle, Depends(get_pool_lifecycle)]
Completion = Annotated[PoolCompletion, Depends(get_pool_completion)]
