"""Admin view of the connected clients and their pools, and dissolving a stuck pool. Every route here
needs the admin secret."""
import logging
import os
import time
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException

from crowdgpt_server.admin.dependencies import Coord, require_admin
from crowdgpt_server.auth.dependencies import Users, user_id_from_key
from crowdgpt_server.bans import byzantine_flag_counts
from crowdgpt_server.dataset.dependencies import Dataset
from crowdgpt_server.dependencies import Config
from crowdgpt_server.geo.dependencies import Live
from crowdgpt_server.model.dependencies import Model
from crowdgpt_server.pools.dependencies import Pools
from crowdgpt_server.pools.gpu import force_fp32_arch, gpu_arch_class, gpu_card_class

log = logging.getLogger(__name__)

router = APIRouter(dependencies=[Depends(require_admin)])


@router.get("/api/admin/clients")
def admin_list_clients(pools: Pools, live: Live, users: Users):
    now = time.time()
    with pools.lock:
        client_to_pool = {}
        for pool in pools.by_id.values():
            for c in pool["clients"]:
                client_to_pool[c] = {"poolId": pool["pool_id"], "status": pool["status"],
                    "poolSize": len(pool["clients"]), "chunk": pool["chunk_idx"],
                    "ageS": int(now - pool["created_at"])}
        clients = []
        for ck, last_seen in sorted(live.active.items(), key=lambda x: -x[1]):
            age = now - last_seen
            if age > live.config["IP_TIMEOUT_S"]: continue
            hw = live.hardware.get(ck, {})
            clients.append({"clientKey": ck, "lastSeenS": int(age),
                "hardware": {"backend": hw.get("backend", "?"), "bs": hw.get("bs", 0),
                    "vram_gb": hw.get("vram_gb", 0.0), "gpu": hw.get("gpu", ""),
                    "autocast": hw.get("autocast", "any"), "optim": hw.get("optim", "any"),
                    "arch": gpu_arch_class(hw.get("gpu") or ""),
                    "card": gpu_card_class(hw.get("gpu") or ""),
                    "force_fp32": force_fp32_arch(hw.get("gpu") or "")},
                "power": users.is_power(user_id_from_key(ck)),
                "pool": client_to_pool.get(ck)})
    return {"now": datetime.now(timezone.utc).isoformat(), "activeClients": len(clients),
        "formingPools": sum(1 for p in pools.by_id.values() if p["status"] == "forming"),
        "trainingPools": sum(1 for p in pools.by_id.values() if p["status"] == "training"),
        "clients": clients}

@router.get("/api/chunk_state")
def chunk_state(pools: Pools, live: Live, dataset: Dataset, model: Model, settings: Config):
    with pools.lock:
        pool_snapshot = [{"poolId": p["pool_id"], "status": p["status"], "clients": list(p["clients"]),
            "chunkIdx": p["chunk_idx"], "deltas": len(p["deltas"]),
            "ageS": int(time.time() - p["created_at"]),
            "targetAutocast": p.get("target_autocast"),
            "targetOptimizer": p.get("target_optimizer"),
            "targetLr": p.get("target_lr"),
            "targetWarmupSteps": p.get("target_warmup_steps")}
            for p in pools.by_id.values()]
        ready_count = len(pools.ready)
    return {"epoch": dataset.position["epoch"], "permutationPos": dataset.position["permutationPos"],
        "permutationLength": len(dataset.position["permutation"]),
        "currentChunkIdx": dataset.position["currentChunkIdx"],
        "consumedThroughPos": dataset.position.get("consumed_through_pos", -1),
        "currentShard": {"chunkIdx": dataset.current_shard["chunkIdx"], "round": dataset.current_shard.get("round"),
            "consumed": dataset.current_shard.get("consumed", False), "shardId": dataset.current_shard["shardId"],
            "assignedClients": list(dataset.current_shard.get("assignedClients", []))},
        "currentRound": live.round_state["current_round"], "globalStep": model.step,
        "totalChunks": dataset.info["totalChunks"],
        "validChunkRange": [min(dataset.info["validChunkIndices"]), max(dataset.info["validChunkIndices"])]
                           if dataset.info["validChunkIndices"] else None,
        "force_end_at": live.round_state.get("force_end_at"),
        "is_aggregating": live.round_state.get("is_aggregating", False),
        "crossCheck": {"enabled": settings.cross_check["ENABLED"], "cohortSize": settings.cross_check["COHORT_SIZE"],
            "maxOverflow": settings.cross_check["MAX_OVERFLOW"], "threshold": settings.cross_check["DISTANCE_THRESHOLD_RATIO"],
            "targetOptimizer": settings.cross_check["TARGET_OPTIMIZER"], "targetLr": settings.cross_check["TARGET_LR"],
            "targetWarmupSteps": settings.cross_check["TARGET_WARMUP_STEPS"]},
        "matchmaking": {"poolSize": settings.matchmaking["POOL_SIZE"], "poolTimeoutS": settings.matchmaking["POOL_TIMEOUT_S"],
            "bf16SoloDissolveS": settings.matchmaking["BF16_SOLO_DISSOLVE_S"],
            "fp32SoloDissolveS": settings.matchmaking["FP32_SOLO_DISSOLVE_S"],
            "activePools": pool_snapshot, "readyPoolCount": ready_count},
        "byzantineFlagCounts": dict(byzantine_flag_counts),
        "clientHardware": {k: v for k, v in live.hardware.items()
                           if k in dataset.current_shard.get("assignedClients", [])}}

@router.post("/api/admin/dissolve_pool")
def admin_dissolve_pool(pools: Pools, coordinator: Coord, pool_id: str = ""):
    if not pool_id: raise HTTPException(400, "pool_id required")
    with pools.lock:
        pool = pools.by_id.pop(pool_id, None)
        if not pool: raise HTTPException(404, "Pool not found")
        freed = []
        for c in pool.get("clients", []):
            if pools.by_client.get(c) == pool_id:
                pools.by_client.pop(c, None)
                freed.append(c)
        for p in pool.get("deltas", {}).values():
            try: os.remove(p)
            except Exception: pass
        coordinator.persist_pool_removed(pool_id)
    log.warning(f"🔧 Admin dissolved pool {pool_id} ({len(freed)} clients freed)")
    return {"status": "dissolved", "pool_id": pool_id, "clients_freed": freed}
