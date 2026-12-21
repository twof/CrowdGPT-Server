"""Public status: the liveness probe, the statistics the site shows, and what model is being trained."""
import time

from fastapi import APIRouter

from crowdgpt_server.auth.dependencies import CurrentUser, Users
from crowdgpt_server.bans import byzantine_flag_counts
from crowdgpt_server.dataset.dependencies import Dataset
from crowdgpt_server.dependencies import Config
from crowdgpt_server.geo.dependencies import Live
from crowdgpt_server.model.dependencies import HubInfo, Model, Norm, Published, Spec, Totals
from crowdgpt_server.pools.dependencies import Lag, Pools, Times
from crowdgpt_server.pools.gpu import pool_hardware_breakdown
from crowdgpt_server.status.dependencies import Info

router = APIRouter()


@router.get("/health")
async def health(info: Info, live: Live, spec: Spec):
    """Liveness for uptime checks and the site status pill.

    Deliberately cheap: no model work, no disk, no locks. A monitor has to be able
    to tell "the process is up" apart from "the process is gone" without competing
    with a round for the coordinator's memory, and a missing /health makes a
    healthy server look offline to anything that probes it.
    """
    return {
        "status": "ok",
        "version": info.version,
        "round": int(live.round_state.get("current_round", 0) or 0),
        "aggregating": bool(live.round_state.get("is_aggregating", False)),
        "uptimeSeconds": round(time.time() - info.started_at, 1),
        "modelSize": int(spec.size),
    }

@router.get("/api/stats")
def get_stats(info: Info, auth_user: CurrentUser, users: Users, live: Live, pools: Pools, pool_lag: Lag, pool_times: Times,
              dataset: Dataset, model: Model, spec: Spec, weight_norm: Norm, run_stats: Totals, published: Published,
              hub: HubInfo, settings: Config):
    recent = run_stats.totals["lossHistory"][-10:]
    avg_loss = sum(recent) / len(recent) if recent else 0.0
    loss_history = run_stats.totals["lossHistory"]
    training_loss_change = (round(((loss_history[-1] - loss_history[0]) / loss_history[0]) * 100, 1)
        if len(loss_history) >= 2 and loss_history[0] > 0 else 0.0)
    with users.lock: total_users = len(users.db["users"])
    active_gpus = live.active_count()
    your_contribution = 0.0
    if auth_user:
        total_tokens = run_stats.totals["totalTokens"]
        if total_tokens > 0: your_contribution = round((auth_user["stats"].get("totalTokens", 0) / total_tokens) * 100, 4)
    with pools.lock:
        mm = {"poolSize": settings.matchmaking["POOL_SIZE"], "activePools": len(pools.by_id),
            "formingPools": sum(1 for p in pools.by_id.values() if p["status"] == "forming"),
            "trainingPools": sum(1 for p in pools.by_id.values() if p["status"] == "training"),
            "readyPools": len(pools.ready)}
        mm["poolBreakdown"] = pool_hardware_breakdown(pools.by_id.values(), live.hardware)
        mm["poolTimes"] = pool_times.summary()
    return {"serverVersion": info.version, "modelVersion": spec.version,
        "totalParticipants": total_users, "totalContributions": run_stats.lora.get("total_submissions", 0),
        "activeGpus": active_gpus, "totalTokens": run_stats.totals["totalTokens"],
        "trainingLossChange": training_loss_change, "yourContribution": your_contribution,
        "activeNow": active_gpus, "totalSteps": run_stats.totals["totalSteps"], "globalStep": model.step,
        "modelSize": spec.size, "lastLoss": run_stats.totals["lastLoss"], "avgLoss": avg_loss,
        "weightNorm": weight_norm.value(model, live.round_state.get("is_aggregating", False)),
        "loraStats": run_stats.lora, "totalUsers": total_users, "activeContributors": active_gpus,
        "lossHistory": run_stats.totals["lossHistory"][-20:],
        "datasetStats": {"totalChunks": dataset.info["totalChunks"], "currentChunk": dataset.position["currentChunkIdx"],
            "currentEpoch": dataset.position["epoch"], "totalShardsProcessed": dataset.stats["totalShardsProcessed"],
            "epochsCompleted": dataset.stats["epochsCompleted"],
            "shuffleEnabled": live.config.get("SHUFFLE_CHUNKS", True),
            "permutationProgress": dataset.position.get("permutationPos", 0),
            "permutationSize": len(dataset.position.get("permutation", [])),
            "consumedThroughPos": dataset.position.get("consumed_through_pos", -1)},
        "currentRound": live.round_state["current_round"], "forceEndAt": live.round_state.get("force_end_at"),
        "crossCheck": {"enabled": settings.cross_check["ENABLED"], "cohortSize": settings.cross_check["COHORT_SIZE"],
            "maxOverflow": settings.cross_check["MAX_OVERFLOW"], "threshold": settings.cross_check["DISTANCE_THRESHOLD_RATIO"],
            "targetBatchSize": settings.cross_check["TARGET_BATCH_SIZE"], "targetLocalSteps": settings.cross_check["TARGET_LOCAL_STEPS"],
            "targetOptimizer": settings.cross_check["TARGET_OPTIMIZER"], "targetLr": settings.cross_check["TARGET_LR"],
            "targetWarmupSteps": settings.cross_check["TARGET_WARMUP_STEPS"],
            "banThreshold": settings.cross_check["BAN_THRESHOLD"]},
        "matchmaking": mm, "byzantineFlagCounts": dict(byzantine_flag_counts),
        "poolLag": pool_lag.summary(),
        "huggingface": {"repoId": hub.repo_id, "enabled": hub.enabled,
            "uploadIntervalHours": hub.upload_interval_hours,
            "revision": published.revision, "revisionStep": published.step,
            "directDownloads": hub.direct_downloads()} if hub.enabled else {}}

@router.get("/api/model_info")
def get_model_info(model: Model, spec: Spec, live: Live, published: Published, hub: HubInfo, settings: Config):
    return {"modelVersion": spec.version, "architecture": spec.config["architecture"],
        "parameters": spec.size, "engramParams": spec.engram_size, "engramDim": spec.engram_dim,
        "config": spec.config, "globalStep": model.step, "currentRound": live.round_state["current_round"],
        "crossCheck": {"enabled": settings.cross_check["ENABLED"], "cohortSize": settings.cross_check["COHORT_SIZE"],
            "maxOverflow": settings.cross_check["MAX_OVERFLOW"], "threshold": settings.cross_check["DISTANCE_THRESHOLD_RATIO"],
            "targetBatchSize": settings.cross_check["TARGET_BATCH_SIZE"], "targetLocalSteps": settings.cross_check["TARGET_LOCAL_STEPS"],
            "targetOptimizer": settings.cross_check["TARGET_OPTIMIZER"], "targetLr": settings.cross_check["TARGET_LR"],
            "targetWarmupSteps": settings.cross_check["TARGET_WARMUP_STEPS"]},
        "matchmaking": {"poolSize": settings.matchmaking["POOL_SIZE"], "poolTimeoutS": settings.matchmaking["POOL_TIMEOUT_S"],
            "formingTimeoutS": settings.matchmaking["FORMING_TIMEOUT_S"],
            "bf16SoloDissolveS": settings.matchmaking["BF16_SOLO_DISSOLVE_S"],
            "fp32SoloDissolveS": settings.matchmaking["FP32_SOLO_DISSOLVE_S"],
            "hwBsTolerance": settings.matchmaking["HW_BS_TOLERANCE"],
            "matchingRule": "v2.3: backend exact; optim normalize+wildcard+fp32/8bit mix; autocast asymmetric (fp32 pool accepts any, bf16 pool bf16 only); solo forming pools re-matched on every poll"},
        "huggingface": {"repoId": hub.repo_id, "enabled": hub.enabled, "revision": published.revision,
            "revisionStep": published.step,
            "directDownloads": hub.direct_downloads()} if hub.enabled else {}}
