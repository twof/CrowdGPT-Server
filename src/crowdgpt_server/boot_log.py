"""The summary of the configuration in the log at each start."""
import logging
from dataclasses import dataclass
from typing import Any, Dict

from crowdgpt_server.aggregation.weighting import round_ref_steps
from crowdgpt_server.client_ip import TRUSTED_PROXY_NETS
from crowdgpt_server.client_version import ClientVersionGate
from crowdgpt_server.dataset.state import DatasetState
from crowdgpt_server.geo.dependencies import LiveClients
from crowdgpt_server.tasks.requirements import DeltaCodecs

log = logging.getLogger(__name__)


@dataclass(kw_only=True, eq=False)
class BootLog:
    port: int
    live: LiveClients
    dataset: DatasetState
    codecs: DeltaCodecs
    versions: ClientVersionGate
    model_size: int
    matchmaking: Dict[str, Any]
    cross_check: Dict[str, Any]
    config: Dict[str, Any]              # HARDEN

    def write(self) -> None:
        log.info("=" * 60)
        log.info(f"🚀 CrowdGPT Coordinator on port {self.port} (v2.3 solo-rematch + optim-normalize)")
        log.info(f"⏱️  Round: {self.live.round_state['round_duration_hours']}h")
        log.info(f"🎲 Shuffle: {self.live.config['SHUFFLE_CHUNKS']} | epoch={self.dataset.position['epoch']} | "
                 f"pos={self.dataset.position['permutationPos']}/{len(self.dataset.position['permutation'])}")
        log.info(f"📦 Dataset: {self.dataset.info['totalChunks']} chunks")
        log.info(f"🎚️ Delta codec: ask={self.codecs.base} frac={self.codecs.sparse_frac}, "
                 f"dense={self.codecs.dense_policy}, engram={self.codecs.engram} ({self.codecs.engram_policy}), "
                 f"min_client={self.versions.minimum or 'none'}")
        if self.codecs.base == "sparse" and self.codecs.dense_policy == "deprecated":
            log.warning(f"⚠️ Dense deltas are ACCEPTED (deprecated): one costs "
                        f"{self.model_size * 2 / 2**30:.2f} GB on disk, twice transiently. A peer's "
                        f"training cycle is not discarded for it; it is recorded in the delta "
                        f"metadata and listed under denseDeltas in /fl/round_status.")
        log.info(f"👥 Matchmaking: pool_size={self.matchmaking['POOL_SIZE']} "
                 f"overflow={self.matchmaking['POOL_OVERFLOW_MAX']} (duos only) "
                 f"ticket_ttl={self.matchmaking['POOL_TIMEOUT_S']}s "
                 f"complete_by={self.matchmaking['POOL_COMPLETE_S']}s")
        log.info(f"   → bf16 solo dissolve={self.matchmaking['BF16_SOLO_DISSOLVE_S']}s, "
                 f"fp32 solo dissolve={self.matchmaking['FP32_SOLO_DISSOLVE_S']}s")
        log.info(f"🎯 Priority: FP32 pools > BF16 pools; FP32 accepts any, BF16 bf16-only")
        log.info(f"🎯 Optim: normalize aliases + allow fp32/8bit AdamW to mix; 'any' = wildcard")
        log.info(f"🔄 Solo forming pools re-matched on every poll (v2.3)")
        log.info(f"🔒 Exactly-once: chunk advances per-pool at activation; merge only at round-end.")
        log.info(f"🔄 Initialized round {self.live.round_state['current_round']}")
        self._hardening()
        self._cross_checks()

    def _hardening(self) -> None:
        log.info("🛡️ Hardening: proxies=%s | quota client/subnet=%s/%s | krum f=%s ram=%dMB | "
                 "slots=%s | loss=%s | cross-check=%s" % (
            [str(n) for n in TRUSTED_PROXY_NETS] or "NONE (headers ignored)",
            self.config["MAX_SUBMISSIONS_PER_CLIENT_ROUND"], self.config["MAX_SUBMISSIONS_PER_SUBNET_ROUND"],
            self.config["KRUM_F"], self.config["KRUM_RAM_BYTES"] // (1024 * 1024),
            self.config["MAX_CONCURRENT_UPLOADS"], self.config["LOSS_CHECK_MODE"],
            "ON" if self.cross_check["ENABLED"] else "OFF"))
        if not TRUSTED_PROXY_NETS: log.warning("⚠️ CROWDGPT_TRUSTED_PROXIES is empty: forwarding headers are ignored and every client is identified by its socket address.")

    def _cross_checks(self) -> None:
        if not self.cross_check["ENABLED"]: log.info(f"🔍 Cross-check: DISABLED"); return
        log.info(f"🔍 Cross-check: ENABLED — pool={self.matchmaking['POOL_SIZE']} (MANDATORY)")
        log.info(f"   → targetBatchSize={self.cross_check['TARGET_BATCH_SIZE']} targetLocalSteps={self.cross_check['TARGET_LOCAL_STEPS']}")
        log.info(f"   → accum={self.cross_check['TARGET_ACCUM_STEPS']} (mainline), derived steps={round_ref_steps(self.cross_check.get('TARGET_LOCAL_STEPS'), self.cross_check) or 'legacy'}")
        log.info(f"   → targetOptimizer={self.cross_check['TARGET_OPTIMIZER']} targetLr={self.cross_check['TARGET_LR']:g} targetWarmupSteps={self.cross_check['TARGET_WARMUP_STEPS']}")
        log.info(f"   → distance threshold={self.cross_check['DISTANCE_THRESHOLD_RATIO']}x (2% absolute floor)")
        log.info(f"   → ban at {self.cross_check['BAN_THRESHOLD']} subnet strikes")
        log.info(f"   → BACKEND exact; OPTIM normalize(adamw32→adamw_fp32, adamw8bit) + wildcard; OPTIM mix fp32/8bit allowed")
        log.info(f"   → ASYMMETRIC autocast: FP32 pools accept any client (forced fp32), BF16 pools accept bf16 only")
        log.info(f"   → POOL OPTIMIZER: weakest-link (any fp32-only member → whole pool trains fp32)")
        log.info(f"   → POOL AUTOCAST: same-cc → bf16; mixed-cc → fp32")
        log.info(f"   → SOLO RE-MATCHING: solo forming pools re-scanned on every poll (v2.3)")
        log.info(f"   → solo BF16 pools dissolve after {self.matchmaking['BF16_SOLO_DISSOLVE_S']}s")
        log.info(f"   → solo FP32 pools dissolve after {self.matchmaking['FP32_SOLO_DISSOLVE_S']}s")
