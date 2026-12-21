"""Proposals for what to improve next, and votes weighted by verified work."""
from fastapi import APIRouter, HTTPException, Request

from crowdgpt_server.auth.dependencies import ClientKey, CurrentUser
from crowdgpt_server.dependencies import Orch

router = APIRouter()


@router.get("/api/proposals")
def list_proposals(orch: Orch, limit: int = 100):
    if orch is None: return {"proposals": []}
    return {"proposals": orch.proposals.list(limit)}


@router.post("/api/proposals")
async def create_proposal(request: Request, orch: Orch, user: CurrentUser, client_key: ClientKey):
    if orch is None: raise HTTPException(404, "Orchestrator state disabled")
    body = await request.json()
    actor = (user or {}).get("uuid") or client_key
    try:
        return orch.proposals.create(body.get("title", ""), body.get("body", ""), actor)
    except ValueError as exc:
        raise HTTPException(400, {"reason": str(exc)})


@router.post("/api/proposals/{proposal_id}/vote")
def vote_proposal(proposal_id: str, orch: Orch, user: CurrentUser, client_key: ClientKey):
    if orch is None: raise HTTPException(404, "Orchestrator state disabled")
    actor = (user or {}).get("uuid") or client_key
    try:
        return orch.proposals.vote_with_ledger(proposal_id, actor)
    except KeyError:
        raise HTTPException(404, {"reason": "proposal_not_found"})
    except PermissionError as exc:
        raise HTTPException(403, {"reason": str(exc)})
