"""/fl/round_status, which every client polls."""
import time
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request

from crowdgpt_server.auth.dependencies import banned_reason, get_client_key
from crowdgpt_server.geo.dependencies import Live
from crowdgpt_server.rounds.status import RoundStatus

router = APIRouter()


async def get_status(request: Request) -> RoundStatus:
    return request.app.state.round_status


@router.get("/fl/round_status")
def get_round_status(request: Request, live: Live, status: Annotated[RoundStatus, Depends(get_status)]):
    reason = banned_reason(request)
    if reason: raise HTTPException(status_code=403, detail=reason)
    client_key = get_client_key(request)
    live.active[client_key] = time.time()
    status.join(client_key)
    return status.report()
