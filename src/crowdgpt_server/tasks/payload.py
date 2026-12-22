"""The task as a client gets it: what to train on, exactly how, and where to get the weights."""
import time
from dataclasses import dataclass
from typing import Any, Dict

from crowdgpt_server.dataset.state import DatasetState
from crowdgpt_server.model.dependencies import ModelSpec
from crowdgpt_server.model.snapshots import WeightSnapshots
from crowdgpt_server.model.state import ModelState
from crowdgpt_server.pools.compat import Compatibility
from crowdgpt_server.pools.sizing import LEGACY_CLIENT_LR, TaskSizer
from crowdgpt_server.pools.store import PoolStore
from crowdgpt_server.publishing.downloads import WeightDownloads
from crowdgpt_server.tasks.requirements import DeltaCodecs
from crowdgpt_server.tasks.tickets import TaskTickets


@dataclass(kw_only=True)
class TaskPayload:
    spec: ModelSpec
    codecs: DeltaCodecs
    dataset: DatasetState
    dataset_config: Dict[str, Any]
    round_state: Dict[str, Any]
    tasks: Dict[str, dict]              # task id -> what its clients were asked to do
    model: ModelState
    cross_check: Dict[str, Any]
    sizer: TaskSizer
    compat: Compatibility
    store: PoolStore
    snapshots: WeightSnapshots
    downloads: WeightDownloads
    tickets: TaskTickets

    def build(self, pool: dict, client_key: str) -> dict:
        task_meta = self.tasks.get(pool["task_id"]) or {}
        # Server-side pool creation time. Every member of the pool gets the same value, which is
        # what the client's embedding-projection grace period keys on; a local clock would let two
        # members of one pool straddle the switch.
        created_ms = int(task_meta.get("createdAt") or int(pool.get("activated_at", time.time()) * 1000))
        base_step = pool.get("base_step")
        if base_step is None:
            base_step = task_meta.get("baseStep")
        hf = self.downloads.metadata(base_step)
        if hf is not None and hf.get("step") is not None:
            weight_step = int(hf["step"])
        elif base_step is not None and self.snapshots.holds(base_step):
            weight_step = int(base_step)
        else:
            weight_step = int(self.model.step)
        # Record the actual weight step handed to pool members (may be older than pool['base_step']
        # when served from HF) so online staleness damping sees the true gradient delay.
        previous = pool.get("weight_step")
        pool["weight_step"] = min(int(previous), weight_step) if previous is not None else weight_step
        if pool["weight_step"] != previous: self.store.weight_step(pool)
        kernel = self._deltanet_kernel(pool, task_meta)
        cross_check, hours = self.cross_check, self.round_state["round_duration_hours"]
        metadata = {
            "taskId": pool["task_id"], "globalStep": weight_step,
            "currentRound": self.round_state["current_round"],
            "createdAt": created_ms,
            "modelVersion": self.spec.version,
            "modelSize": self.spec.size, "engramParams": self.spec.engram_size, "modelConfig": self.spec.config,
            "weightFormat": "bf16",
            "datasetConfig": {"repoId": self.dataset_config["repoId"], "chunkIdx": pool["chunk_idx"],
                "totalChunks": self.dataset.info["totalChunks"], "subChunkSize": self.dataset_config["subChunkMB"] * 1024 * 1024,
                "epoch": self.dataset.position["epoch"], "tokensPerSample": self.dataset_config["tokensPerSample"],
                "tokenBytes": self.dataset_config["tokenBytes"]},
            "shardConfig": {"shardId": pool["pool_id"], "slot": pool["clients"].index(client_key),
                "total": len(pool["clients"])},
            "roundConfig": {"maxHours": hours, "targetDurationHours": hours},
            "crossCheck": {"enabled": True, "cohortSize": len(pool["clients"]),
                "cohortPosition": pool["clients"].index(client_key),
                "targetSeed": pool["target_seed"],
                "targetLocalSteps": pool.get("target_steps", cross_check["TARGET_LOCAL_STEPS"]),
                "targetBatchSize": cross_check["TARGET_BATCH_SIZE"],
                "targetAccumSteps": cross_check["TARGET_ACCUM_STEPS"],
                "targetAutocast": pool.get("target_autocast") or cross_check["TARGET_AUTOCAST"],
                "targetOptimizer": pool.get("target_optimizer") or cross_check["TARGET_OPTIMIZER"],
                "targetLr": pool.get("target_lr") if pool.get("target_lr") is not None else LEGACY_CLIENT_LR,
                "targetWarmupSteps": int(pool.get("target_warmup_steps")) if pool.get("target_warmup_steps") is not None else 0,
                **({"targetDeltaNetKernel": kernel} if kernel is not None else {}),
                # Seconds left until the coordinator stops waiting for this pool (relative, so the
                # client's clock does not matter).  A client that can't make it can hand the task
                # back with POST /fl/task/release.
                "deadlineInS": int(max(0.0, self.sizer.pool_deadline(pool, time.time()) - time.time())),
                # The transfer cut, decided by the coordinator: every client gets the same codec
                # without a per-machine env var. The server accepts both encodings either way.
                "targetDeltaCodec": self.codecs.base,
                "targetSparseFrac": self.codecs.sparse_frac,
                "targetEngramCodec": self.codecs.engram,
                "harmonizeMode": "strict" if cross_check["TARGET_BATCH_SIZE"] > 0 else "per_client_bs",
                "instruction": ("Train on the assigned shard with EXACTLY: "
                    "seed=targetSeed, micro_steps=targetLocalSteps, "
                    "batch_size=min(your_max_bs, targetBatchSize), autocast=targetAutocast, "
                    "lr=targetLr. "
                    "Use accum_steps=targetAccumSteps; report the actual optimizerSteps and accum in "
                    "the submit body. "
                    "If targetOptimizer is set (adamw_fp32/adamw8bit), use that optimizer. "
                    "Report actualOptimizer in submit body. "
                    "If targetDeltaCodec is 'sparse', send the base delta as a top-k SPK1 block "
                    "(crowd_sparse) at targetSparseFrac of the coordinates, with error feedback; "
                    "omit the field to keep the local codec.")},
        }
        ticket = self.tickets.info(client_key, pool["task_id"])
        if ticket: metadata["ticket"] = ticket
        metadata["weights"] = hf or {"source": "coordinator", "reason": "hf_unavailable_or_step_mismatch"}
        return metadata

    def _deltanet_kernel(self, pool: dict, task_meta: dict):
        kernel = pool.get("target_deltanet_kernel") or task_meta.get("targetDeltaNetKernel")
        autocast = str(pool.get("target_autocast") or self.cross_check["TARGET_AUTOCAST"] or "").strip().lower()
        if kernel is None and self.spec.version == "v1.7":
            return self.compat.target_deltanet_kernel(pool, autocast)
        return "torch" if kernel == "fla" and autocast == "fp32" else kernel
