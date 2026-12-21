"""Admin control of the round: end it early, or require a newer client. Every route here needs the
admin secret."""
import logging
import time
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException

from crowdgpt_server.admin.dependencies import Coord, require_admin
from crowdgpt_server.client_version import version_tuple
from crowdgpt_server.dependencies import Pub, Versions

log = logging.getLogger(__name__)

router = APIRouter(dependencies=[Depends(require_admin)])


@router.post("/api/admin/force_round_end")
def admin_force_round_end(coordinator: Coord, pub: Pub, minutes: float = 0):
    if minutes < 0 or minutes > 24 * 60: raise HTTPException(400, "minutes must be 0..1440")
    with coordinator.round_lock:
        if coordinator.round_state.get("is_aggregating"): raise HTTPException(409, "Round is already ending — wait for the next round")
        coordinator.round_state["force_end_at"] = time.time() + minutes * 60
        coordinator.persist_round_state()
        ends_at, current = coordinator.round_state["force_end_at"], coordinator.round_state["current_round"]
    pub.event("admin", action="force_round_end", minutes=minutes)
    log.warning(f"⏱️ Admin scheduled end of round {current} in {minutes:.1f} min")
    return {"status": "scheduled", "round": current, "minutes": minutes,
        "endsAt": datetime.fromtimestamp(ends_at, tz=timezone.utc).isoformat()}

@router.delete("/api/admin/force_round_end")
def admin_cancel_force_round_end(coordinator: Coord):
    with coordinator.round_lock: old = coordinator.round_state.pop("force_end_at", None)
    coordinator.persist_round_state()
    return {"status": "cancelled" if old is not None else "no_pending_force_end",
        "cancelledAt": datetime.fromtimestamp(old, tz=timezone.utc).isoformat() if old else None}

@router.post("/api/admin/force_update")
def admin_force_update(coordinator: Coord, versions: Versions, pub: Pub, min_version: str = "", end_round: bool = True):
    if min_version and not version_tuple(min_version): raise HTTPException(400, "min_version must look like 1.9")
    versions.set(min_version)
    ended = "skipped"
    if end_round:
        with coordinator.round_lock:
            if coordinator.round_state.get("is_aggregating"): ended = "already_ending"
            else:
                coordinator.round_state["force_end_at"] = time.time()
                ended = "scheduled_now"
    pub.event("admin", action="force_update", min_version=min_version or "", round_end=ended)
    log.warning(f"⬆️ Admin force_update: min_version={min_version or '(none)'} round_end={ended}")
    return {"status": "ok", "minClientVersion": min_version or None, "roundEnd": ended,
            "blockUnversioned": versions.block_unversioned}

@router.get("/api/admin/force_update")
def admin_force_update_status(versions: Versions):
    return {"minClientVersion": versions.minimum or None, "blockUnversioned": versions.block_unversioned}
