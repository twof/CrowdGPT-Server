"""Which delta formats clients are asked to send, and what happens to the others."""
import math
import os

from crowdgpt_server.tasks.requirements import DeltaCodecs


def _choice(name: str, default: str, other: str) -> str:
    value = (os.getenv(name, default) or default).strip().lower()
    return value if value in (default, other) else default


# Announced in every task payload (`crossCheck.targetDeltaCodec`, `targetSparseFrac`), so a
# fleet of volunteers does not each need CROWDGPT_DELTA_CODEC set on the machine. A dense bf16
# delta is 1.26 GB; at this density the same delta is ~48 MB, written once.
#
# 0.03125 = 1/32 is the density SparseLoCo actually measures, not a round number we picked.
# arXiv 2508.15706 Table 1 (512M, R=8, H=15) sweeps dyadic densities and the result is NOT
# monotone: 0.78% (1/128) gives loss 2.79 -- *worse* than dense DiLoCo's 2.76 -- while 3.12%
# (1/32) gives 2.70, better than dense, for 17.21 MB against 512.40 MB. Anything between those
# two (2%, say) was never evaluated, so the documented operating point is the one to ship.
#
# A client whose own env sets CROWDGPT_DELTA_CODEC keeps its value; "off" makes the fleet ship
# dense again.
def _sparse_frac() -> float:
    try: frac = float(os.getenv("CROWDGPT_SPARSE_FRAC", "0.0625"))
    except ValueError: return 0.0625
    return frac if math.isfinite(frac) and 0.0 < frac <= 1.0 else 0.0625


# What the coordinator does with a delta that arrives DENSE while it is asking for sparse.
#
#   "reject"     answer 426. Right for a 100-client deployment on a 150 GB disk, and what the
#                2026-12-01 rollout did. Measured cost over 24 h: 176 refusals across 8 peers,
#                one of them retrying for twelve hours — every one of those was a full training
#                cycle discarded, and it is what left pools sitting at 1/2 and 1/3. The disk
#                budget it was protecting is not real here: 5.2 TB free.
#   "deprecated" accept it, aggregate it exactly like any other delta, and mark it deprecated:
#                recorded in the delta metadata, counted, published, logged. The peer's work
#                counts and the upgrade stays a nudge instead of a veto.
#
# Engram delta tail wire codec:
#   "q4"    4-bit per-128-block symmetric [-7, +7] with fp16 block scales (~792 B/row at d=1536,
#           3.88x smaller raw / ~2.2-3.8x smaller gzipped than bf16, cos ~0.994).
#   "bf16"  raw bfloat16 rows (3072 B/row, legacy format).
# Announced in `/fl/task` as `crossCheck.targetEngramCodec`. Clients <= 4.23 ignore it and keep
# sending bf16. With ENGRAM_CODEC_POLICY="prefer" (default) both q4 and bf16 are accepted so
# rolling upgrades never break; switch CROWDGPT_ENGRAM_CODEC_POLICY=reject once the fleet updates
# to refuse legacy bf16 engram senders with HTTP 426 (which triggers client auto-update).
def delta_codecs() -> DeltaCodecs:
    return DeltaCodecs(base="sparse", sparse_frac=_sparse_frac(),
                       dense_policy=_choice("CROWDGPT_DENSE_DELTA_POLICY", "deprecated", "reject"),
                       engram=_choice("CROWDGPT_ENGRAM_CODEC", "q4", "bf16"),
                       engram_policy=_choice("CROWDGPT_ENGRAM_CODEC_POLICY", "prefer", "reject"))
