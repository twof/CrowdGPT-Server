"""What the status routes ask FastAPI for.

The providers /health uses are ``async`` so that it never waits for a worker thread.
"""
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, Request


@dataclass(frozen=True)
class ServerInfo:
    version: str
    started_at: float


async def get_server_info(request: Request) -> ServerInfo:
    return request.app.state.server_info


Info = Annotated[ServerInfo, Depends(get_server_info)]
