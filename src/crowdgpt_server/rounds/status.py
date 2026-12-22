"""What a client polls between tasks: where the round is, what the deployment asks for, and how it is doing."""
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict

from crowdgpt_server.aggregation.anchor import Anchor
from crowdgpt_server.aggregation.momentum import OuterMomentum
from crowdgpt_server.aggregation.queue import AggregationQueue
from crowdgpt_server.client_version import ClientVersionGate
from crowdgpt_server.crosschecks.gate import CrossCheckGate
from crowdgpt_server.geo.dependencies import LiveClients
from crowdgpt_server.model.average import WeightAverage
from crowdgpt_server.model.dependencies import ModelSpec
from crowdgpt_server.model.publication import PublicationState
from crowdgpt_server.model.state import ModelState
from crowdgpt_server.pools.state import PoolState
from crowdgpt_server.public_log import PublicLog
from crowdgpt_server.publishing.downloads import WeightDownloads
from crowdgpt_server.tasks.requirements import CodecGate
from crowdgpt_server.traffic import ControlPlaneTraffic, Refusals


@dataclass(kw_only=True)
class RoundStatus:
    live: LiveClients
    pools: PoolState
    model: ModelState
    spec: ModelSpec
    published: PublicationState
    downloads: WeightDownloads
    codecs: CodecGate
    versions: ClientVersionGate
    momentum: OuterMomentum
    average: WeightAverage
    queue: AggregationQueue
    flow: Dict[str, int]                # TaskDispatcher.flow
    gate: CrossCheckGate
    anchor: Anchor
    refusals: Refusals
    traffic: ControlPlaneTraffic
    publog: PublicLog
    round_config: Dict[str, Any]        # AGGREGATION_COOLDOWN_SEC and TARGET_SUBMISSION_HOURS
    matchmaking: Dict[str, Any]         # POOL_SIZE
    persist_round: Callable[[], None]
    shard_lock: Any
    stale_steps: int                    # published weights may be this far behind
    upload_steps: int
    stale_damp_half_steps: float

    def join(self, client_key: str) -> None:
        """Count the client into the round."""
        round_state = self.live.round_state
        # Aggregation holds shard_lock for minutes; known clients must not queue behind it on every poll.
        if client_key in round_state["participating_clients"]: return
        with self.shard_lock:
            if client_key not in round_state["participating_clients"]:
                round_state["participating_clients"][client_key] = {"joined": time.time(), "submitted": False, "ultimatum_sent": False}
                self.persist_round()

    def report(self) -> dict:
        round_state, codecs, average = self.live.round_state, self.codecs.codecs, self.average
        pool_size, step = self.matchmaking["POOL_SIZE"], self.model.step
        in_cooldown = (time.time() - round_state["last_aggregation_time"]) < self.round_config["AGGREGATION_COOLDOWN_SEC"]
        elapsed, duration = (time.time() - round_state["round_start_time"]) / 3600, round_state["round_duration_hours"]
        max_round = duration if duration - elapsed < 0.25 else elapsed + self.round_config["TARGET_SUBMISSION_HOURS"]
        dense = sorted(self.codecs.dense.recent().items(), key=lambda kv: kv[1])[:20]
        stream_params = self.spec.size + self.spec.engram_size
        return {
            "current_round": round_state["current_round"], "round_elapsed_hours": elapsed,
            "max_round_hours": max_round, "round_duration_hours": duration,
            "clients_in_round": len(round_state["participating_clients"]),
            "submitted_clients": sum(1 for c in round_state["participating_clients"].values() if c["submitted"]),
            "in_cooldown": in_cooldown, "global_step": step, "modelVersion": self.spec.version,
            "next_round_ready": not in_cooldown and round_state["last_aggregation_time"] > 0,
            "is_aggregating": round_state.get("is_aggregating", False),
            "force_end_at": round_state.get("force_end_at"),
            "hfDirectDownloads": bool(self.downloads.metadata()),
            "requiredDeltaCodec": codecs.base, "sparseFrac": codecs.sparse_frac,
            "engramCodec": codecs.engram, "engramCodecPolicy": codecs.engram_policy,
            "outerMomentum": self.momentum.beta(), "wteOuterMomentum": self.momentum.wte_beta(),
            "weightEma": {"enabled": average.decay() > 0.0, "decay": average.decay(),
                          "minDt": average.min_dt(), "pendingDt": round(average.pending, 4),
                          "updates": average.updates, "step": average.step},
            "hfStaleSteps": self.stale_steps, "hfRevisionsCached": len(self.published.recent),
            "hfUploadSteps": self.upload_steps, "staleDampHalfSteps": self.stale_damp_half_steps,
            "onlineQueueDepth": len(self.queue.waiting),
            "taskFlow": {"streams": self.flow["streams"], "metadataOnly": self.flow["metadata_only"],
                         "bytesPerStream": stream_params * 2,
                         "taskGB": round(self.flow["streams"] * stream_params * 2 / 1e9, 1),
                         "hfLag": max(0, int(step) - int(self.published.step)) if self.published.revision else None,
                         "hfStaleSteps": self.stale_steps},
            "minClientVersion": self.versions.minimum or None,
            "cohortSize": pool_size, "maxCohortSize": pool_size,
            "matchmaking": self._matchmaking(), "controlPlane": dict(self.traffic.counts),
            # Why work is being dropped, without reading server.log.  `refusals` is every >=400 under
            # /fl/ since start (path|status|reason -> count); `denseDeltas` is the peers that submitted
            # a DENSE delta, with their age in seconds — accepted, but they are the ones to nudge.
            "refusals": self.refusals.top(), "denseDeltaPolicy": codecs.dense_policy,
            "denseDeltas": [(self.publog.who(k), int(age)) for k, age in dense],   # anonymous / salted name, never the key
            "objectiveGate": self.gate.state(), "anchor": self.anchor.state()}

    def _matchmaking(self) -> dict:
        with self.pools.lock:
            statuses = [p["status"] for p in self.pools.by_id.values()]
            return {"poolSize": self.matchmaking["POOL_SIZE"], "activePools": len(statuses), "formingPools": statuses.count("forming"),
                    "trainingPools": statuses.count("training"), "readyPools": len(self.pools.ready)}
