"""What the evaluation routes ask FastAPI for."""
from typing import Annotated

from fastapi import Depends, Request

from crowdgpt_server.evaluation.ratchet import LossRatchet


async def get_loss_ratchet(request: Request) -> LossRatchet:
    return request.app.state.loss_ratchet


Ratchet = Annotated[LossRatchet, Depends(get_loss_ratchet)]
