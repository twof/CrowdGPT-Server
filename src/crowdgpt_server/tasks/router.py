"""The /fl/task routes: a client asks for work, says it is still there, or gives its task back."""
import json
import time
from typing import Optional

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from crowdgpt_server.auth.dependencies import banned_reason, get_client_key, remember_signing_key
from crowdgpt_server.client_ip import get_client_ip
from crowdgpt_server.dependencies import Orch, Versions
from crowdgpt_server.geo.dependencies import Live
from crowdgpt_server.model.dependencies import Spec, Streams
from crowdgpt_server.pools.dependencies import Completion, Lifecycle, Times
from crowdgpt_server.tasks.dependencies import Codecs, Tasks
from crowdgpt_server.tasks.dispatch import Wait
from crowdgpt_server.tasks.hardware import describe_client
from crowdgpt_server.tasks.requirements import check_model_version

router = APIRouter()


def _status(body: dict, headers: Optional[dict] = None) -> Response:
    return Response(content=json.dumps(body), media_type="application/json", headers=headers)


def _wait(message: str, pool: Optional[dict] = None, pool_size: int = 0) -> Response:
    body, headers = {"status": "wait", "message": message}, {"X-Status": "wait"}
    if pool is not None:
        fill = len(pool["clients"])
        body.update(poolId=pool["pool_id"], poolFill=fill, poolSize=pool_size)
        headers.update({"X-Pool-Id": pool["pool_id"], "X-Pool-Fill": str(fill)})
    return _status(body, headers)


@router.get("/fl/task")
def get_task(request: Request, tasks: Tasks, live: Live, versions: Versions, codecs: Codecs, spec: Spec, orch: Orch, times: Times,
             streams: Streams, format: str = "bf16", skip_weights: bool = False):
    if live.round_state.get("is_aggregating", False): return _wait("Server aggregating")
    reason = banned_reason(request)
    if reason: raise HTTPException(status_code=403, detail=reason)
    refusal = versions.check(request) or codecs.check(request) or check_model_version(request, spec.version)
    if refusal is not None: return refusal
    client_key = get_client_key(request)
    remember_signing_key(orch, client_key, request)
    live.active[client_key] = time.time()
    times.asked(client_key)
    hw = describe_client(request.headers, client_ip=get_client_ip(request), client_key=client_key, model_version=spec.version,
                         max_rate=tasks.limits["MAX_TOKENS_PER_SEC"])
    found = tasks.assign(client_key, hw)
    if isinstance(found, Wait): return _wait(found.message, found.pool, tasks.matchmaking["POOL_SIZE"])
    pool, metadata = found
    headers = {"X-Task-Id": pool["task_id"], "X-Round": str(live.round_state["current_round"]),
               "X-Global-Step": str(metadata["globalStep"]), "X-Pool-Id": pool["pool_id"]}
    if skip_weights:
        tasks.flow["metadata_only"] += 1
        streams.steps.pop(client_key, None)
        return JSONResponse(metadata, headers=headers)
    if tasks.hub_only: return _wait("Direct coordinator weight streaming disabled; waiting for Hugging Face weights")
    tasks.flow["streams"] += 1
    return StreamingResponse(streams.stream(metadata, format, client_key, target_step=pool.get("base_step")),
                             media_type="application/octet-stream", headers=headers)


@router.get("/fl/heartbeat")
def heartbeat(request: Request, live: Live, lifecycle: Lifecycle, taskId: Optional[str] = None):
    if banned_reason(request): return Response(content='{"status":"blocked"}', media_type="application/json")
    client_key = get_client_key(request)
    live.active[client_key] = time.time()
    if client_key in live.hardware:
        live.hardware[client_key]["last_seen"] = time.time()
    if not taskId: return Response(content='{"status":"ok"}', media_type="application/json")
    return _status({"status": "ok", "task": "active" if lifecycle.task_alive_for(taskId, client_key) else "gone"})


@router.post("/fl/task/release")
def release_task(request: Request, taskId: str, live: Live, lifecycle: Lifecycle, completion: Completion):
    """The client gives its pool task back because it can't finish it in time.  The member
    leaves the pool at once, so its seat can be offered while there is still time to use it,
    instead of the pool waiting POOL_COMPLETE_S for a delta that won't come."""
    if banned_reason(request): return Response(content='{"status":"blocked"}', media_type="application/json")
    client_key = get_client_key(request)
    live.active[client_key] = time.time()
    status, to_complete = lifecycle.release(taskId, client_key, time.time())
    if to_complete is not None: completion.spawn(to_complete)
    if status == "already_submitted":
        raise HTTPException(status_code=409, detail="already_submitted")
    return {"status": "ok", "released": status == "released"}
