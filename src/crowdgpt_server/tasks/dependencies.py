"""What the task routes ask FastAPI for."""
from typing import Annotated

from fastapi import Depends, Request

from crowdgpt_server.tasks.dispatch import TaskDispatcher
from crowdgpt_server.tasks.requirements import CodecGate


async def get_tasks(request: Request) -> TaskDispatcher:
    return request.app.state.tasks


async def get_codec_gate(request: Request) -> CodecGate:
    return request.app.state.codec_gate


Tasks = Annotated[TaskDispatcher, Depends(get_tasks)]
Codecs = Annotated[CodecGate, Depends(get_codec_gate)]
