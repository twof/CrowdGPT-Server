#!/usr/bin/env python3
"""
CrowdGPT Server - Continuous FL Coordinator (Matchmaking Pools)

v2.3 — strict pooling, mandatory cross-check, FP32-first, solo-pool re-matching:
  - Pools require EXACT backend match.
  - Optimizer matching normalizes aliases (adamw32/adamw_fp32/adamw → adamw_fp32,
    adamw8/adamw_8bit/8bit → adamw8bit) and allows fp32/8bit AdamW to mix
    in the same pool ('any' stays a wildcard on both sides). Real divergence
    is caught by the mandatory cross-check (5x threshold).
  - Autocast matching is ASYMMETRIC:
      * FP32 pools accept any compatible client (bf16 joiners are forced to
        fp32 training via the task payload's crossCheck.targetAutocast).
      * BF16 pools accept only bf16-native clients.
  - Cross-check is MANDATORY. Pools that can't be verified are discarded.
  - Threshold: 5× core_dist or 2% floor (whichever is larger).
  - Matchmaking priority: FP32 forming pools > BF16 forming pools >
    new pool with client's native autocast.
  - v2.3: solo forming pools are re-matched on every poll (client escapes
    to a better-compatible pool immediately). Training pools and forming
    pools with 2+ clients remain locked.
  - Solo BF16 pools dissolve after BF16_SOLO_DISSOLVE_S (default 30 min).
  - Solo FP32 pools dissolve after FP32_SOLO_DISSOLVE_S (default 60 min).
"""

import os as _cap_os
# Containers with a low pids.max die with "libgomp: Thread creation failed" + heap corruption when
# torch/OpenMP spawn too many threads. Cap them BEFORE torch/numpy load. Raise with CROWDGPT_TORCH_THREADS.
_CAP_N = _cap_os.environ.get("CROWDGPT_TORCH_THREADS", "4")
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    _cap_os.environ.setdefault(_k, _CAP_N)

# RSS ratchet mitigation (glibc only). Every worker thread gets its own malloc arena and the
# dynamic mmap threshold drifts up after the first big free, so mid-size buffers (8-32 MB chunks,
# per-row engram tensors) end up on fragmented heaps that malloc_trim cannot give back.
# M_ARENA_MAX=2 and a fixed 1 MiB mmap threshold keep large buffers on mmap, which is returned to
# the OS on free. Tunable/disable with CROWDGPT_MALLOC_TUNE=0.
if _cap_os.environ.get("CROWDGPT_MALLOC_TUNE", "1") != "0":
    try:
        import ctypes as _cap_ct
        _libc = _cap_ct.CDLL("libc.so.6")
        _libc.mallopt(-8, int(_cap_os.environ.get("CROWDGPT_MALLOC_ARENAS", "2")))   # M_ARENA_MAX
        _libc.mallopt(-3, 1 << 20)                                                   # M_MMAP_THRESHOLD (fixes it, no drift)
    except Exception:
        pass   # musl / non-Linux: nothing to tune

# ==================================================================
# VOCAB DIAGNOSTIC — read-only. Remove after diagnosis.
# ==================================================================
import os as _dg_os
import json as _dg_json
from pathlib import Path as _dg_Path

from crowdgpt_server.paths import home as _dg_home
_DG_BASE = _dg_home()   # the server's state directory (see BASE_DIR)
_DG_MODEL_VERSION = (_dg_os.getenv("CROWDGPT_MODEL_VERSION", "v1.6") or "v1.6").strip().lower()
_DG_IS_V17 = _DG_MODEL_VERSION in ("v1.7", "1.7")
_DG_STATE_ENV = (_dg_os.getenv("CROWDGPT_STATE_DIR") or "").strip()
_DG_STATE = _dg_Path(_DG_STATE_ENV) if _DG_STATE_ENV else ((_DG_BASE / "runs" / "v1.7") if _DG_IS_V17 else _DG_BASE)
_DG_CKPT = _DG_STATE / "checkpoints"
_DG_DIM = 1536
_DG_N_LAYERS = 24
_DG_N_HEADS = 16
_DG_N_KV_HEADS = 4
_DG_HEAD_DIM = 96
_DG_MLP_HIDDEN = 2560
_DG_ENG_BUCKETS = 683593 if _DG_IS_V17 else 227865
_DG_ENG_DIM = 512 if _DG_IS_V17 else _DG_DIM

def _dg_rest_params():
    d = _DG_DIM; r = 0
    for _ in range(_DG_N_LAYERS):
        r += d*2 + d*(_DG_N_HEADS*_DG_HEAD_DIM) + d*(_DG_N_KV_HEADS*_DG_HEAD_DIM)*2 + d*d + d*2
        r += d*_DG_MLP_HIDDEN*2 + _DG_MLP_HIDDEN*d
    return r + d*2

_DG_REST = _dg_rest_params()
_DG_ENG_PARAMS = _DG_ENG_BUCKETS * _DG_ENG_DIM
_DG_V17_CORE_PARAMS = 661_049_233

def _dg_vocab_from_params(p):
    v = (p - _DG_REST) / _DG_DIM
    return int(v) if v == int(v) and v > 0 else None

def _dg_log(msg): print(f"[VOCAB-DIAG] {msg}", flush=True)

_dg_log("=" * 72)
if _DG_IS_V17:
    _dg_log(f"model_version               = v1.7 (CrowdV17 6+8x2+6, core={_DG_V17_CORE_PARAMS:,})")
else:
    _dg_log(f"rest_params (non-vocab)     = {_DG_REST:,}")
_dg_log(f"engram_params               = {_DG_ENG_PARAMS:,} ({_DG_ENG_BUCKETS:,} x {_DG_ENG_DIM})")
_dg_log("=" * 72)

def _dg_check(path, is_engram=False):
    if not path.exists():
        _dg_log(f"MISSING: {path.name}"); return
    b = path.stat().st_size
    _dg_log(f"{path.name}: {b:,} bytes")
    if is_engram:
        if b == _DG_ENG_PARAMS * 4: _dg_log("  -> fp32 engram OK")
        elif b == _DG_ENG_PARAMS * 2: _dg_log("  -> bf16 engram OK")
        else: _dg_log(f"  -> UNEXPECTED")
        return
    if _DG_IS_V17:
        if b == _DG_V17_CORE_PARAMS * 4: _dg_log("  -> fp32 v1.7 core OK")
        elif b == _DG_V17_CORE_PARAMS * 2: _dg_log("  -> bf16 v1.7 core OK")
        else: _dg_log("  -> UNEXPECTED size for v1.7 core")
        return
    for db, lbl in ((4, "fp32"), (2, "bf16")):
        if b % db: continue
        v = _dg_vocab_from_params(b // db)
        if v is not None:
            tag = "OK" if v == 151669 else "STALE — needs migration"
            _dg_log(f"  -> {lbl}, inferred vocab = {v}  [{tag}]"); return
    _dg_log("  -> cannot infer vocab from size")

if _DG_CKPT.exists():
    _dg_check(_DG_CKPT / "model_latest.bin")
    _dg_check(_DG_CKPT / "engram_latest.bin", is_engram=True)
_dg_log("=" * 72)
# ==================================================================

import os, time, threading
import math, shutil, tempfile, re
from typing import Dict, List

import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s', datefmt='%H:%M:%S')
log = logging.getLogger(__name__)

# Bumped on every merge into main, with its entry at the top of CHANGELOG.md
# (tests/test_server_version.py checks that the two agree).
SERVER_VERSION = "3.4"

import torch
try:
    torch.set_num_threads(max(1, int(_CAP_N)))
    torch.set_num_interop_threads(1)
except Exception: pass
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

try:
    from huggingface_hub import HfApi, login, hf_hub_download, CommitOperationAdd
    from safetensors.torch import save_file
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False
    log.warning("⚠️ huggingface_hub not installed - HF uploads disabled")

from crowdgpt_server.public_log import PUB, PublicLog   # public event log + loss history
from crowdgpt_server import bans
from crowdgpt_server.bans import byzantine_flag_counts
from crowdgpt_server.client_version import ClientVersionGate
from crowdgpt_server.config.crosschecks import cross_check_settings, pool_bf16, two_delta_limits
from crowdgpt_server.config.env import env_float, env_int
from crowdgpt_server.config.matchmaking import matchmaking_settings, power_settings, round_end
from crowdgpt_server.admin import accounts as account_admin_router, geo as geo_admin_router, moderation as moderation_router, pools as pool_admin_router, rounds as round_admin_router
from crowdgpt_server.admin import disk as disk_admin_router, model as model_admin_router
from crowdgpt_server.admin.purge import WorkPurge
from crowdgpt_server.admin.weights import WeightAdmin
from crowdgpt_server.admin.dependencies import Coordinator
from crowdgpt_server.aggregation.anchor import Anchor
from crowdgpt_server.aggregation.budget import RoundBudget
from crowdgpt_server.aggregation.momentum import OuterMomentum
from crowdgpt_server.aggregation.queue import AggregationQueue
from crowdgpt_server.aggregation.step import AggregationStep
from crowdgpt_server.auth import router as auth_router
from crowdgpt_server.public_records import router as records_router
from crowdgpt_server.crosschecks.flags import ByzantineFlags
from crowdgpt_server.crosschecks.gate import CrossCheckGate
from crowdgpt_server.crosschecks.geometric import GeometricCheck
from crowdgpt_server.crosschecks.pools import PoolCrossCheck
from crowdgpt_server.crosschecks.verdicts import PoolVerdicts
from crowdgpt_server.dataset.chunks import ChunkSchedule, find_hf_chunks, find_local_chunks
from crowdgpt_server.dataset.state import DatasetState
from crowdgpt_server.deltas.merge import DeltaMerger
from crowdgpt_server.dependencies import Settings
from crowdgpt_server.boot_log import BootLog
from crowdgpt_server.lifespan import ServerLifespan
from crowdgpt_server.memory import MemoryMonitor, available_gb, drop_page_cache, mem_guard
from crowdgpt_server.geo import router as geo_router
from crowdgpt_server.geo.dependencies import LiveClients
from crowdgpt_server.geo.lookup import CountryLookup
from crowdgpt_server.geo.service import stamp_client_country
from crowdgpt_server.geo.store import CountryStore
from crowdgpt_server.leaderboards import router as leaderboards_router
from crowdgpt_server.model import router as model_router
from crowdgpt_server.model.average import WeightAverage
from crowdgpt_server.model.checkpoints import Checkpoints, ModelFiles
from crowdgpt_server.model.dependencies import Hub, ModelSpec
from crowdgpt_server.model.init import FreshWeights
from crowdgpt_server.model.layout import calculate_model_size
from crowdgpt_server.model.norm import WeightNorm
from crowdgpt_server.model.presets import MODEL_PRESETS, is_v17_config, normalize_model_version
from crowdgpt_server.model.publication import PublicationState
from crowdgpt_server.model.snapshots import WeightSnapshots
from crowdgpt_server.model.state import ModelState
from crowdgpt_server.model.streaming import WeightStreams
from crowdgpt_server.model.stats import RunStats
from crowdgpt_server.pools.activation import PoolActivator
from crowdgpt_server.pools.compat import Compatibility
from crowdgpt_server.pools.completion import PoolCompletion
from crowdgpt_server.pools.lag import PoolLag
from crowdgpt_server.pools.lifecycle import PoolLifecycle
from crowdgpt_server.pools.matchmaker import Matchmaker
from crowdgpt_server.pools.rescue import RescueSeats
from crowdgpt_server.pools.sizing import TaskSizer
from crowdgpt_server.pools.state import PoolState
from crowdgpt_server.pools.store import PoolStore
from crowdgpt_server.pools.times import PoolTimes
from crowdgpt_server.pools.waiting import WaitingClients
from crowdgpt_server.rounds import router as round_router
from crowdgpt_server.rounds.records import RoundLog
from crowdgpt_server.rounds.status import RoundStatus
from crowdgpt_server.rounds.store import RoundStore
from crowdgpt_server.rounds.watchdog import RoundWatchdog
from crowdgpt_server.status import router as status_router
from crowdgpt_server.status.files import StatusFiles
from crowdgpt_server.status.dependencies import ServerInfo
from crowdgpt_server.storage.cleanup import Cleanup
from crowdgpt_server.storage.usage import DiskUsage
from crowdgpt_server.tasks import router as task_router
from crowdgpt_server.tasks.dispatch import TaskDispatcher
from crowdgpt_server.tasks.payload import TaskPayload
from crowdgpt_server.tasks.requirements import CodecGate, DeltaCodecs
from crowdgpt_server.tasks.tickets import TaskTickets
from crowdgpt_server.traffic import ControlPlaneTraffic, Refusals
from crowdgpt_server.uploads import objects as object_router
from crowdgpt_server.uploads import router as upload_router
from crowdgpt_server.uploads.delta import DeltaReader
from crowdgpt_server.uploads.dependencies import ObjectUploads
from crowdgpt_server.uploads.finalize import UploadFinalizer
from crowdgpt_server.uploads.intake import UploadIntake, UploadLimits
from crowdgpt_server.uploads.lane import UploadLane
from crowdgpt_server.uploads.ledger import SubmissionLedger
from crowdgpt_server.uploads.processing import SubmissionProcessor
from crowdgpt_server.uploads.sessions import UploadSessions
from crowdgpt_server.proposals import router as proposals_router
from crowdgpt_server.evaluation import router as evaluation_router
from crowdgpt_server.evaluation.heldout import RoundEvaluator
from crowdgpt_server.evaluation.ratchet import MODES as LOSS_CHECK_MODES, LossRatchet
from crowdgpt_server.publishing.downloads import WeightDownloads
from crowdgpt_server.publishing.repository import HubRepository
from crowdgpt_server.publishing.uploader import WeightUploader
from crowdgpt_server.auth.service import AuthLimits, ResetMail
from crowdgpt_server.auth.store import UserStore
from crowdgpt_server.password_recovery import ResetMailer
from crowdgpt_server.orchestrator.adversarial import plausible_loss
from crowdgpt_server.orchestrator.nodes import NodeRegistry
from crowdgpt_server.orchestrator.opening import open_orchestrator
from crowdgpt_server.paths import StatePaths

# Single server-side architecture switch. Defaults to 'v1.6' so Crowd-v1.7 stays
# completely dormant until the operator flips CROWDGPT_MODEL_VERSION=v1.7.
MODEL_VERSION = normalize_model_version(os.getenv("CROWDGPT_MODEL_VERSION", "v1.6"))

# ============ CONFIGURATION ============
PORT = 5006
# Checkpoints, users.json, logs and the orchestrator files: CROWDGPT_HOME, else the working directory
# (crowdgpt_server.paths). Never beside this source file.
PATHS = StatePaths.from_env(MODEL_VERSION)
PATHS.create()
BASE_DIR, STATE_DIR, CHECKPOINT_DIR, DATA_DIR = PATHS.base, PATHS.state, PATHS.checkpoints, PATHS.data
DELTA_TEMP_DIR, UPLOAD_DIR, WORK_TMP = PATHS.deltas, PATHS.uploads, PATHS.work
if STATE_DIR.resolve() != BASE_DIR.resolve():
    PUB = PublicLog(STATE_DIR)
tempfile.tempdir = str(WORK_TMP)   # NamedTemporaryFile(...) now lands here: swept at startup and by the cleanup loop

# Password recovery mail. Fill these in on the deployed copy; leave them empty in git.
# A value written above wins; an empty value falls back to the environment (Docker/.env).
CROWDGPT_PUBLIC_URL = ""
CROWDGPT_SMTP_HOST = ""
CROWDGPT_SMTP_PORT = ""
CROWDGPT_SMTP_FROM = ""
CROWDGPT_SMTP_USERNAME = ""
CROWDGPT_SMTP_PASSWORD = ""
CROWDGPT_PUBLIC_URL = CROWDGPT_PUBLIC_URL or os.getenv("CROWDGPT_PUBLIC_URL", "")
CROWDGPT_SMTP_HOST = CROWDGPT_SMTP_HOST or os.getenv("CROWDGPT_SMTP_HOST", "")
CROWDGPT_SMTP_PORT = CROWDGPT_SMTP_PORT or os.getenv("CROWDGPT_SMTP_PORT", "587")
CROWDGPT_SMTP_FROM = CROWDGPT_SMTP_FROM or os.getenv("CROWDGPT_SMTP_FROM", "")
CROWDGPT_SMTP_USERNAME = CROWDGPT_SMTP_USERNAME or os.getenv("CROWDGPT_SMTP_USERNAME", "")
CROWDGPT_SMTP_PASSWORD = CROWDGPT_SMTP_PASSWORD or os.getenv("CROWDGPT_SMTP_PASSWORD", "")

ORCH, OBJECT_STORE, NODE_ID = open_orchestrator(PATHS, endpoint=CROWDGPT_PUBLIC_URL or "http://localhost:5006")

MAX_CHUNK_BYTES = 80 * 1024 * 1024
MAX_DIRECT_BODY_BYTES = 90 * 1024 * 1024
MAX_SUBMIT_HEADER_BYTES = 4 * 1024 * 1024   # a submit header is metadata JSON, never delta bytes
MAX_TOTAL_UPLOAD_BYTES = 3 * 1024 * 1024 * 1024
MAX_DECOMPRESSED_BYTES = 4 * 1024 * 1024 * 1024
MAX_CHUNKS = 512
UPLOAD_TTL_SECONDS = int(os.getenv("CROWDGPT_UPLOAD_TTL_S", "1800"))   # inactivity TTL

import socket
hostname = socket.gethostname()
try: local_ip = socket.gethostbyname(hostname)
except Exception: local_ip = "unknown"
print(f"🌐 Container hostname: {hostname}")
print(f"🌐 Container local IP: {local_ip}")
print(f"🌐 Listening on: 0.0.0.0:{PORT}")
print("=" * 60)

HF_TOKEN = ""
# A token written above wins. Left empty, HF_TOKEN from the environment is used
# (README, docker-compose.yml).
HF_TOKEN = HF_TOKEN or os.getenv("HF_TOKEN", "")
HF_REPO_ID = os.getenv("CROWDGPT_HF_REPO_ID") or (
    "CrowdGPT/Crowd-v1.7" if MODEL_VERSION == "v1.7" else "Vxtzq/Crowd-v1.6"
)
DATASET_REPO_ID = os.getenv("CROWDGPT_DATASET_REPO_ID") or (
    "CrowdGPT/CrowdGPT-v2-600B" if MODEL_VERSION == "v1.7" else "Vxtzq/CrowdGPT"
)
HF_UPLOAD_INTERVAL_HOURS = 2
HF_ENABLED = HF_AVAILABLE and bool(HF_TOKEN)
# The literal is the source of truth: an unset CROWDGPT_ADMIN_SECRET used to resolve this to
# "" through `os.getenv(...) or ADMIN_SECRET`, and every /admin call answered 403.
ADMIN_SECRET = ""
# So the environment is only read when the literal is empty: a secret written above always
# wins, and the Docker and systemd deploys (CROWDGPT_ADMIN_SECRET) still get a panel.
ADMIN_SECRET = ADMIN_SECRET or os.getenv("CROWDGPT_ADMIN_SECRET", "")
os.environ.setdefault("CROWDGPT_TRUSTED_PROXIES", "127.0.0.1/32,::1/128")

# ============ AGGREGATION MODE ============
# "round"  : one update per round, the N deltas of the round are token-averaged into it
#            (the historical behaviour).  With ~117 deltas x 500 optimizer steps per round
#            that collapses ~58 500 AdamW steps into a single update.
# "online" : one update per completed pool, so the same deltas become ~117 updates.  Each
#            pool is scaled by tokens_pool / TARGET_TOKENS_PER_ROUND, so SERVER_LR keeps the
#            same meaning in both modes and the per-round distance stays comparable.
CROWDGPT_AGG_MODE = "online"

# Outer momentum, as DiLoCo defines it (outer_step.streaming_scales).  The algebra is:
#     w += carry * v                       # once, at the start of every update
#     v *= decay                           # beta: preserves velocity EMA v_t = beta*v_{t-1} + g_t
#     per delta: w += weight * eff * d ; v += buffer * eff * d      # buffer = -1
# With carry = -lr*beta^2, decay = beta, weight = lr*(1+beta), that matches PyTorch
# SGD(lr, momentum=beta, nesterov=True) exactly.  Note: server.py and outer_step.py must be
# deployed together (an outdated outer_step.py without `decay` previously raised KeyError).
# 0.5 (~2.0x steady-state gain, lr_eff=1.40 at lr=0.7) delivers ~2x faster progress than 0.0
# while avoiding delayed-gradient valley-wall overshoot when online pools arrive with HF lag.
CROWDGPT_OUTER_MOMENTUM = 0.5
# Keep outer_momentum.f32 warm in Linux page cache (~1.56 GiB trunk) while available RAM stays
# above this threshold. Evicting + synchronously flushing 1.56 GiB on every single online step
# throttled VPS disk IOPS to ~15 MB/s (~199 s/step). Set higher (e.g. 99) to force eviction.

# Max queued online pools coalesced into a single AGGREGATION.run() call when busy.


# Decoupled outer momentum for the leading tied embedding table (`wte`, first vocabSize*dim
# params). With a 151k multilingual vocab, wte receives dense coherent softmax drift and ate
# 96.9% of update energy under beta=0.85 while the 24-layer trunk got 3.1%. Setting this to 0.0
# keeps Nesterov momentum on the trunk (0.7) while removing momentum overshoot on wte.
# Override via CROWDGPT_WTE_OUTER_MOMENTUM (float in [0, 0.99], or "inherit" to match trunk).
CROWDGPT_WTE_OUTER_MOMENTUM = 0.0

# Disk-backed exponential moving average (EMA) of weights + engram for clean evals/releases.
# Uses continuous-time fractional-step decay (`d_eff = decay ** step_fraction`), matching
# `outer_step.py`: at 0.95 per 50M-token outer step the half-life is ~13.5 outer steps (~675M
# tokens / ~4h), smoothing online single-pool & domain-shard valley-wall bouncing with 0 GB
# fixed RAM (streamed via chunked file I/O, no mmap). Set to 0 to disable.
CROWDGPT_WEIGHT_EMA_DECAY = 0.95
# Minimum accumulated effective step fraction before streaming an EMA disk pass in online
# mode (0.5 = ~25M tokens / ~10 pools, 27 samples per half-life; cuts disk I/O 10x vs updating
# on every ~0.05-step pool). Override via CROWDGPT_WEIGHT_EMA_MIN_DT (0 updates every step).
CROWDGPT_WEIGHT_EMA_MIN_DT = 0.5

# Fixed token budget representing ONE full DiLoCo outer step (dt = 1.0) in online mode
# (default 50M tokens = ~400 true DiLoCo outer steps per 20B tokens, using server-assigned
# pool token bounds). Set CROWDGPT_ONLINE_STEP_TOKENS=0 to fall back to the legacy adaptive
# round-EMA denominator (BUDGET.estimate) + ROUND_WEIGHT_BUDGET cap.
ONLINE_STEP_TOKENS = int(os.getenv("CROWDGPT_ONLINE_STEP_TOKENS", "50000000") or 0)

# Denominator for the legacy adaptive online per-pool scale (when ONLINE_STEP_TOKENS == 0).
TARGET_TOKENS_PER_ROUND = 200_000_000

# How far ONE round may move the model, in "rounds of work".  The round's estimate is the PREVIOUS
# round's token count, so a fleet that grows makes sum(pool_w) exceed 1.0 — measured at 2.634
# on 2026-12-02, i.e. the model moved 2.6x per round while SERVER_LR said 1x.  Two
# consequences: the LR stopped being a rate, and the momentum carry fired 2.6x too often.
# Above ~1.25 you must lower SERVER_LR by the same factor or you are back where you started.
ROUND_WEIGHT_BUDGET = 1.0
BUDGET = RoundBudget(CHECKPOINT_DIR / "round_tokens.json", target=TARGET_TOKENS_PER_ROUND, limit=ROUND_WEIGHT_BUDGET)
BUDGET.load()

# How many online updates a client's ticket may lag behind before it is refused.  Without
# this, advancing MODEL.step per update invalidates every in-flight ticket and the whole
# fleet gets 403 "base_weights_changed".
CROWDGPT_MAX_STALE_STEPS = 64

POOL_LAG = PoolLag(CROWDGPT_MAX_STALE_STEPS)

# In online mode CHECKPOINTS.save_step() would otherwise write 4 GB per update.
AGG_CHECKPOINT_EVERY = 10

# What an unmeasured round does with its deltas. "legacy" runs the geometric gate, which needs
# no model: a two-delta pool is compared member against member and a pair that agrees within
# 10% of the smaller norm is kept; anything that diverges more is discarded. That is the
# historical cross-check, and it stays in force when no replay evaluator is registered.
CROWDGPT_GATE_FALLBACK = "legacy"

# ---- what the clients should ship -------------------------------------------------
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
CLIENT_CODEC = "sparse"
try:
    _sf_env = float(os.getenv("CROWDGPT_SPARSE_FRAC", "0.0625"))
    CLIENT_SPARSE_FRAC = _sf_env if (math.isfinite(_sf_env) and 0.0 < _sf_env <= 1.0) else 0.0625
except Exception:
    CLIENT_SPARSE_FRAC = 0.0625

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
DENSE_DELTA_POLICY = (os.getenv("CROWDGPT_DENSE_DELTA_POLICY", "deprecated") or "deprecated").strip().lower()
if DENSE_DELTA_POLICY not in ("reject", "deprecated"): DENSE_DELTA_POLICY = "deprecated"

# Engram delta tail wire codec:
#   "q4"    4-bit per-128-block symmetric [-7, +7] with fp16 block scales (~792 B/row at d=1536,
#           3.88x smaller raw / ~2.2-3.8x smaller gzipped than bf16, cos ~0.994).
#   "bf16"  raw bfloat16 rows (3072 B/row, legacy format).
# Announced in `/fl/task` as `crossCheck.targetEngramCodec`. Clients <= 4.23 ignore it and keep
# sending bf16. With ENGRAM_CODEC_POLICY="prefer" (default) both q4 and bf16 are accepted so
# rolling upgrades never break; switch CROWDGPT_ENGRAM_CODEC_POLICY=reject once the fleet updates
# to refuse legacy bf16 engram senders with HTTP 426 (which triggers client auto-update).
CLIENT_ENGRAM_CODEC = (os.getenv("CROWDGPT_ENGRAM_CODEC", "q4") or "q4").strip().lower()
if CLIENT_ENGRAM_CODEC not in ("q4", "bf16"): CLIENT_ENGRAM_CODEC = "q4"
ENGRAM_CODEC_POLICY = (os.getenv("CROWDGPT_ENGRAM_CODEC_POLICY", "prefer") or "prefer").strip().lower()
if ENGRAM_CODEC_POLICY not in ("prefer", "reject"): ENGRAM_CODEC_POLICY = "prefer"

# ============ MODEL ============
MODEL_CONFIG = dict(MODEL_PRESETS[MODEL_VERSION])
LORA_CONFIG = {
    "FULL_RANK": MODEL_CONFIG["dim"],
    "RANK_TIERS": {"minimal": 32, "low": 64, "medium": 128, "high": 256,
                   "ultra": 512, "extreme": 1024, "max": 2048, "full": MODEL_CONFIG["dim"]},
    "DEFAULT_RANK": MODEL_CONFIG["dim"], "WEIGHT_BY_RANK": True, "LOG_EFFECTIVE_RANK": True,
}
_FALLBACK_CHUNKS_RAW = (os.getenv("CROWDGPT_FALLBACK_CHUNKS", "") or "").strip()
_DEFAULT_FALLBACK_CHUNKS = (
    int(_FALLBACK_CHUNKS_RAW) if _FALLBACK_CHUNKS_RAW.isdigit()
    else (0 if MODEL_VERSION == "v1.7" else 5659)
)
DATASET_CONFIG = {
    "repoId": DATASET_REPO_ID,
    # Offline fallback only when HF discovery, local chunks/, and cached DATASET.info.json are all
    # unavailable. For v1.7 (growing dataset), defaults to 0 so the server never fabricates guessed
    # chunk IDs unless CROWDGPT_FALLBACK_CHUNKS is explicitly configured; v1.6 keeps 5659 unchanged.
    "totalChunks": _DEFAULT_FALLBACK_CHUNKS,
    "subChunkMB": 10,
    "tokensPerSample": MODEL_CONFIG["maxSeqLen"] + 1,
    "tokenBytes": 2 if MODEL_VERSION == "v1.7" else 4,
}
# Periodic HF dataset refresh interval for growing datasets (default 30 min; 0 disables)
DATASET_REFRESH_INTERVAL_S = int(os.getenv("CROWDGPT_DATASET_REFRESH_S", "1800") or "1800")


MODEL_SIZE = calculate_model_size(MODEL_CONFIG)
log.info(f"🧮 {MODEL_CONFIG['architecture']} ({MODEL_VERSION}) size: {MODEL_SIZE:,} params (~{MODEL_SIZE*4/1024/1024:.2f} MB FP32)")
ENG_NUM_BUCKETS = int(MODEL_CONFIG.get("engramBuckets", 227865))
ENG_DIM = int(MODEL_CONFIG.get("engramDim", MODEL_CONFIG["dim"]))
ENG_PARAMS = ENG_NUM_BUCKETS * ENG_DIM
log.info(f"🧠 Engram size: {ENG_PARAMS:,} params ({ENG_NUM_BUCKETS:,} x {ENG_DIM}, ~{ENG_PARAMS*4/1024/1024:.2f} MB FP32)")

# Fresh-run initialisation (PLAN.md §4): N(0,0.02) for every weight matrix, LayerNorm
# weight 1 / bias 0.  "flat" keeps the pre-v2 behaviour of drawing N(0,0.02) for *all*
# base parameters, LayerNorm included — that is what v1 actually ran with, and its
# ln1.weight started at rms 0.02 instead of 1.  Kept selectable so the two runs stay
# comparable; the documented init is the default.
INIT_MODE = (os.getenv("CROWDGPT_INIT_MODE", "ln_identity") or "ln_identity").strip().lower()
if INIT_MODE not in ("ln_identity", "flat"): INIT_MODE = "ln_identity"

WEIGHT_NORM = WeightNorm()

# ============ GLOBAL STATE ============
db = {"tasks": {}, "pendingSubmissions": {}, "shardMeta": {}}
active_clients: Dict[str, float] = {}
client_hardware: Dict[str, dict] = {}

MODEL = ModelState()
FRESH_WEIGHTS = FreshWeights(MODEL, config=MODEL_CONFIG, engram_size=ENG_PARAMS, mode=INIT_MODE)
# Default 1 preserves minimal disk footprint; disk-backed snapshots use ~0 MB anonymous RAM
# even when many slow clients stream overlapping steps simultaneously.
SNAPSHOT_RING_MAX = max(1, int(os.getenv("CROWDGPT_SNAPSHOT_RING", "1")))
RUN_STATS = RunStats()

DATASET = DatasetState(info={
    "repoId": DATASET_CONFIG["repoId"], "totalChunks": 0, "validChunkIndices": [],
    "subChunkBytes": DATASET_CONFIG["subChunkMB"] * 1024 * 1024,
    "initialized": False, "lastChecked": None,
})

round_state = {"current_round": 1, "round_start_time": time.time(), "round_duration_hours": 4.0,
    "participating_clients": {}, "aggregations_this_round": 0,
    "last_aggregation_time": 0, "pending_deltas": [], "is_aggregating": False, "force_end_at": None}

POOL_STORE = PoolStore(ORCH.scheduling if ORCH is not None else None, round_state)

FL_CONFIG = {
    "CONSENSUS_REQUIRED": 1, "CHECKPOINT_INTERVAL": 1,
    "MAX_CHECKPOINTS": int(os.getenv("CROWDGPT_MAX_CHECKPOINTS", "1")),
    "DELTA_NORM_BASE": 500.0, "DELTA_NORM_ABSOLUTE_MAX": 5000.0,
    # DiLoCo's standard outer LR with true Nesterov momentum (beta=0.9) is 0.7 (arXiv 2311.08105).
    # Overridable via CROWDGPT_SERVER_LR.
    "SERVER_LR": 0.7, "WEIGHT_DECAY": 0.00,
    "MAX_WEIGHT_NORM": 10000000000.0,
    # A3: per-delta clip is a tripwire, not a routine nonlinearity (~10x the norm a normal
    # round produces).  When it fires it is logged; tune it from the sweep's measured ‖Δ‖.
    "MAX_DELTA_APPLY_NORM": 12000.0,
    "LR_DECAY_STEPS": 50_000, "MIN_LR_MULT": 0.05,
    "IP_TIMEOUT_S": 900, "SHARD_TIMEOUT_S": 1800, "CLEANUP_INTERVAL_S": 60,
    "SHUFFLE_CHUNKS": True,
}
ROUND_CONFIG = {
    "MAX_ROUND_HOURS": 3.0, "TARGET_SUBMISSION_HOURS": 1.0,
    "MIN_CLIENTS_TO_AGGREGATE": 1, "CLIENT_TIMEOUT_HOURS": 2.5,
    "AGGREGATION_COOLDOWN_SEC": 120, "ULTIMATUM_THRESHOLD": 0.90, "ULTIMATUM_TIMEOUT_MIN": 30,
}

# ============ HARDENING ============
ONLINE_AGG_MAX_BATCH = max(1, env_int("CROWDGPT_ONLINE_AGG_MAX_BATCH", 8))
OUTER_MEMMAP_EVICT_BELOW_GB = env_float("CROWDGPT_OUTER_EVICT_BELOW_GB", 3.5)
# Smooth async staleness damping for online pools: scale = 1 / (1 + lag_steps / half_steps).
# At 32, a fresh pool (lag 0..4) keeps 89-100% weight while a severely stale pool (lag 64..107)
# is damped to 23-33% so stale gradients cannot compound into runaway overshoot. Set 0 to disable.
STALE_DAMP_HALF_STEPS = env_float("CROWDGPT_STALE_DAMP_HALF_STEPS", 32.0)
# FL_CONFIG is built without the environment; apply the env overrides here.
FL_CONFIG["MAX_DELTA_APPLY_NORM"] = env_float("CROWDGPT_MAX_DELTA_APPLY_NORM",
                                               FL_CONFIG["MAX_DELTA_APPLY_NORM"])
FL_CONFIG["SERVER_LR"] = env_float("CROWDGPT_SERVER_LR", FL_CONFIG["SERVER_LR"])
HARDEN = {
    "MIN_TRAIN_TIME_S": env_int("CROWDGPT_MIN_TRAIN_TIME_S", 900),
    "MIN_SUBMIT_INTERVAL_S": env_int("CROWDGPT_MIN_SUBMIT_INTERVAL_S", 0),
    "MAX_SUBMISSIONS_PER_CLIENT_ROUND": env_int("CROWDGPT_MAX_SUBMISSIONS_PER_CLIENT_ROUND", 0),
    "MAX_SUBMISSIONS_PER_SUBNET_ROUND": env_int("CROWDGPT_MAX_SUBMISSIONS_PER_SUBNET_ROUND", 500),
    "MAX_LOCAL_STEPS": env_int("CROWDGPT_MAX_LOCAL_STEPS", 200_000),
    "MAX_TOKENS_PER_STEP": env_int("CROWDGPT_MAX_TOKENS_PER_STEP", int(128 * DATASET_CONFIG["tokensPerSample"] * 1.25)),
    "MAX_TOKENS_PER_SEC": env_float("CROWDGPT_MAX_TOKENS_PER_SEC", 1_000_000.0),
    "REQUIRE_TASK_TICKET": os.getenv("CROWDGPT_REQUIRE_TASK_TICKET", "0") == "1",
    "ENGRAM_ROW_NORM_MAX": env_float("CROWDGPT_ENGRAM_ROW_NORM_MAX", 8.0),
    "ENGRAM_FULL_TRUST_WEIGHT": env_float("CROWDGPT_ENGRAM_FULL_TRUST_WEIGHT", 0.2),
    "KRUM_F": env_int("CROWDGPT_KRUM_F", 1),
    # 1.5 GiB holds 2-3 sparse deltas at sparseFrac=0.0625 (~941 MB for a duo). A bigger cohort
    # is compared band by band, which is slower and never skipped.
    "KRUM_RAM_BYTES": env_int("CROWDGPT_KRUM_RAM_BYTES", 1536 * 1024 * 1024),
    "TOKEN_CAP_FACTOR": env_float("CROWDGPT_TOKEN_CAP_FACTOR", 3.0),
    "DUP_REL_DIST": env_float("CROWDGPT_DUP_REL_DIST", 0.02),
    "MIN_FREE_DISK_TASK_BYTES": env_int("CROWDGPT_MIN_FREE_DISK_TASK_BYTES", 10 * 1024**3),
    "MIN_FREE_DISK_UPLOAD_BYTES": env_int("CROWDGPT_MIN_FREE_DISK_UPLOAD_BYTES", 4 * 1024**3),
    "MAX_OPEN_UPLOADS": env_int("CROWDGPT_MAX_OPEN_UPLOADS", 0),   # 0 = no cap, everyone can upload
    # Direct (/fl/submit) uploads one sender may have in flight; its body is stored before the ticket
    # can be read. The client answers 429 by switching to the chunked path. 0 = no cap.
    "DIRECT_UPLOADS_PER_SENDER": env_int("CROWDGPT_DIRECT_UPLOADS_PER_SENDER", 2),
    "MAX_CONCURRENT_UPLOADS": env_int("CROWDGPT_MAX_CONCURRENT_UPLOADS", 6),
    "UPLOAD_SLOT_WAIT_S": env_int("CROWDGPT_UPLOAD_SLOT_WAIT_S", 60),
    # The async finalize runs on a background thread with no proxy in front of it, so it
    # waits for a slot instead of failing fast: the client polls /fl/submit/status until
    # its 900 s deadline (SUBMIT_TRANSIENT_BUDGET_S, client.py `_await_async_finalize`)
    # and treats a stored 503 as a lost round. That budget must also cover assembly
    # (which precedes the wait) and processing after the slot is acquired, so the wait
    # defaults to 480 s, leaving ~420 s of headroom.
    "UPLOAD_SLOT_WAIT_ASYNC_S": env_int("CROWDGPT_UPLOAD_SLOT_WAIT_ASYNC_S", 480),
    "MAX_PENDING_DELTAS": env_int("CROWDGPT_MAX_PENDING_DELTAS", 0),
    "LOSS_CHECK_MODE": os.getenv("CROWDGPT_LOSS_CHECK_MODE", "off").strip().lower(),
    "LOSS_CHECK_URL": os.getenv("CROWDGPT_LOSS_CHECK_URL", "").strip(),
    "LOSS_CHECK_TOKEN": os.getenv("CROWDGPT_LOSS_CHECK_TOKEN", "").strip(),
    "LOSS_TOLERANCE": env_float("CROWDGPT_LOSS_TOLERANCE", 0.0),
    "LOSS_FAIL_OPEN": os.getenv("CROWDGPT_LOSS_FAIL_OPEN", "1") == "1",
    "LOSS_TIMEOUT_S": env_int("CROWDGPT_LOSS_TIMEOUT_S", 1800),
    "PUBLIC_URL": (CROWDGPT_PUBLIC_URL or "https://server.crowdgpt.net").rstrip("/"),
}
if HARDEN["LOSS_CHECK_MODE"] not in LOSS_CHECK_MODES: HARDEN["LOSS_CHECK_MODE"] = "off"
# Deliberately NOT re-reading CROWDGPT_ADMIN_SECRET here: ADMIN_SECRET is resolved once,
# next to its literal, and a literal that is filled in is never replaced by the environment.

class _RedactQuerySecrets(logging.Filter):
    """uvicorn.access logs each path with its query string, and the deprecated `?secret=` and the
    candidate download's `?token=` are still accepted. Their values must not reach the log."""
    _PATTERN = re.compile(r"([?&](?:secret|token)=)[^&\s]*", re.I)

    def filter(self, record):
        args = record.args
        if isinstance(args, tuple) and len(args) >= 3 and isinstance(args[2], str) and "=" in args[2]:
            record.args = args[:2] + (self._PATTERN.sub(r"\1<redacted>", args[2]),) + args[3:]
        return True

# On the logger, not a handler: uvicorn.run() replaces the handlers but keeps logger filters.
logging.getLogger("uvicorn.access").addFilter(_RedactQuerySecrets())

# ============ CROSS-CHECK CONFIG ============
CROSS_CHECK = cross_check_settings()
COMPAT = Compatibility(client_hardware, bf16=pool_bf16(), model_version=MODEL_VERSION)


# ============ MATCHMAKING CONFIG ============
ROUND_END = round_end()
MATCHMAKING = matchmaking_settings()
POWER = power_settings()
SIZER = TaskSizer(client_hardware, round_state=round_state, cross_check=CROSS_CHECK, matchmaking=MATCHMAKING,
                  max_seq_len=MODEL_CONFIG["maxSeqLen"], round_end_margin_s=ROUND_END.margin_s)

WAITING = WaitingClients()
POOL_TIMES = PoolTimes(quiet_s=FL_CONFIG["IP_TIMEOUT_S"])



# ---- execution lanes ---------------------------------------------------------------
# Two very different requests share this process and must not share a thread pool.  A
# volunteer parsing a delta occupies a worker for minutes; a heartbeat is a dict read that
# must answer in milliseconds.  With one pool, ~20 concurrent uploads starve every control
# request, the fleet times out, and its retries starve the pool further — which is exactly
# how a 100-client deployment locks up while the CPU sits idle.
#
#   control plane  anyio's default pool (CROWDGPT_REQUEST_THREADS, default 24)
#                  /fl/task, /fl/heartbeat, /fl/round_status, /api/*    — milliseconds
#   upload lane    uploads/lane.py: own ThreadPoolExecutor, sized to the disk concurrency the coordinator
#                  allows.  Waiting for a slot now costs a queue entry, not a held thread.
#   bulk lane      model/streaming.py: own pool for weight-stream chunk encoding, so 100 downloads do not each
#                  pin a worker for the length of a 1.3 GB response.
UPLOAD_LANE = UploadLane(workers=max(2, int(HARDEN["MAX_CONCURRENT_UPLOADS"])))

shard_lock = threading.RLock()
# Separate lock for multi-second MODEL.weights/MODEL.engram_weights mutations during
# aggregation so /fl/task, pool activation (which holds pool_lock!), /fl/submit/finalize,
# and /fl/round_status never stall behind disk-backed outer momentum or aggregation passes.
# Lock hierarchy: pool_lock -> shard_lock -> weights_lock (never acquire shard_lock while
# holding weights_lock).
weights_lock = threading.RLock()
# In online mode AGGREGATION.run is called from the per-pool completion threads, so
# several can be in flight at once.  shard_lock only serialises individual writes: pre_norm and
# norm are taken in separate locked blocks, so two interleaved aggregations would compare the
# norm across each other's writes and trip the sanity gate at random.  One serialisation point.

pools: Dict[str, dict] = {}
client_pool_map: Dict[str, str] = {}
ready_pools: List[dict] = []
pool_lock = threading.RLock()
POOLS = PoolState(by_id=pools, by_client=client_pool_map, ready=ready_pools, lock=pool_lock)
MEMORY = MemoryMonitor(POOLS)
TICKETS = TaskTickets(ORCH, model=MODEL, round_state=round_state, pools=POOLS, lock=shard_lock, limits=HARDEN, cross_check=CROSS_CHECK,
                      matchmaking=MATCHMAKING, max_stale_steps=CROWDGPT_MAX_STALE_STEPS)

# ============ AUTH ============
USERS = UserStore(PATHS.users_file, sessions_per_account=env_int("CROWDGPT_SESSIONS_PER_ACCOUNT", 50))  # 0 = no cap
PUB.resolver = lambda uid: (USERS.db["users"].get(uid) or {}).get("username")
stats_lock = threading.Lock()

AUTH_LIMITS = AuthLimits()

_reset_env = {
    "CROWDGPT_PUBLIC_URL": CROWDGPT_PUBLIC_URL,
    "CROWDGPT_SMTP_HOST": CROWDGPT_SMTP_HOST,
    "CROWDGPT_SMTP_PORT": CROWDGPT_SMTP_PORT,
    "CROWDGPT_SMTP_FROM": CROWDGPT_SMTP_FROM,
    "CROWDGPT_SMTP_USERNAME": CROWDGPT_SMTP_USERNAME,
    "CROWDGPT_SMTP_PASSWORD": CROWDGPT_SMTP_PASSWORD,
}
try:
    RESET_MAIL = ResetMail(ResetMailer.from_env(_reset_env))
except ValueError:
    RESET_MAIL = None
    log.warning("Password recovery disabled: check CROWDGPT_PUBLIC_URL and CROWDGPT_SMTP_* settings")


# ============ CLIENT IDENTITY ============
COUNTRY_LOOKUP = CountryLookup(BASE_DIR / "GeoLite2-Country.mmdb")
COUNTRIES = CountryStore(DATA_DIR / "user_countries.json")

# ============ MINIMUM CLIENT VERSION ============
CLIENT_VERSIONS = ClientVersionGate(CHECKPOINT_DIR / "min_client_version.json",
                                    os.getenv("CROWDGPT_MIN_CLIENT_VERSION", "") or "",
                                    block_unversioned=os.getenv("CROWDGPT_BLOCK_UNVERSIONED", "1") == "1")
EMB_SHARED_AT = os.getenv("CROWDGPT_EMB_SHARED_AT", "2026-12-05T18:00:00Z")

CODEC_GATE = CodecGate(DeltaCodecs(base=CLIENT_CODEC, sparse_frac=CLIENT_SPARSE_FRAC, dense_policy=DENSE_DELTA_POLICY,
                                   engram=CLIENT_ENGRAM_CODEC, engram_policy=ENGRAM_CODEC_POLICY))

# ============ SUBNET HELPERS ============
def ban_subnet(ip: str, reason: str, hours: int = 24):
    bans.ban_subnet(PUB, ip, reason, hours)

# ============ DATASET ============
CHUNKS = ChunkSchedule(DATASET, lock=shard_lock, cache_file=PATHS.dataset_cache, config=FL_CONFIG,
                       fallback_total=max(0, int(DATASET_CONFIG.get("totalChunks", 0) or 0)),
                       find_hf=lambda: find_hf_chunks(HfApi(token=HF_TOKEN or None), DATASET_REPO_ID) if HF_AVAILABLE else None,
                       find_local=lambda: find_local_chunks(STATE_DIR / "chunks"))

LIVE_CLIENTS = LiveClients(active=active_clients, hardware=client_hardware, round_state=round_state, config=FL_CONFIG)

ROUNDS = RoundStore(ORCH, live=LIVE_CLIENTS, model=MODEL, pools=POOLS, tasks=db["tasks"], tickets=TICKETS, cross_check=CROSS_CHECK, lock=shard_lock)

# ============ MATCHMAKING (STRICT, FP32-FIRST, v2.3) ============
RESCUE = RescueSeats(POOLS, client_hardware, waiting=WAITING, model=MODEL, compat=COMPAT, sizer=SIZER, store=POOL_STORE,
                     publog=PUB, round_state=round_state, cross_check=CROSS_CHECK, matchmaking=MATCHMAKING,
                     max_seq_len=MODEL_CONFIG["maxSeqLen"], max_stale_steps=CROWDGPT_MAX_STALE_STEPS,
                     round_end_margin_s=ROUND_END.margin_s)

CHECKPOINTS = Checkpoints(ModelFiles(directory=CHECKPOINT_DIR, latest=PATHS.latest_checkpoint, engram_latest=PATHS.engram_checkpoint,
                                     size=MODEL_SIZE, engram_size=ENG_PARAMS),
                          model=MODEL, stats=RUN_STATS, config=MODEL_CONFIG, keep=FL_CONFIG["MAX_CHECKPOINTS"],
                          drop_cache=drop_page_cache, trim_heap=MEMORY.trim_heap)
# /fl/task used to serialise 8 MB chunks of the live fp32 tensor while aggregation mutated it
# in place with add_: a download spanning an update stitched two checkpoints into one client's
# base, so two members of a pool trained from different mosaics and their deltas were unrelated.
SNAPSHOTS = WeightSnapshots(CHECKPOINT_DIR / "snapshots", model=MODEL, lock=shard_lock, ring_max=SNAPSHOT_RING_MAX,
                            free_disk=lambda: _free_disk_bytes(), drop_cache=drop_page_cache, trim_heap=MEMORY.trim_heap)
STREAMS = WeightStreams(SNAPSHOTS, model=MODEL, model_size=MODEL_SIZE, engram_size=ENG_PARAMS, weights_lock=weights_lock, drop_cache=drop_page_cache)

ACTIVATOR = PoolActivator(
    client_hardware, round_state=round_state, tasks=db["tasks"], dataset=DATASET, chunks=CHUNKS, compat=COMPAT, sizer=SIZER,
    store=POOL_STORE, publog=PUB, model=MODEL, cross_check=CROSS_CHECK,
    keep_snapshot=SNAPSHOTS.for_step if SNAPSHOT_RING_MAX > 1 else None)
MATCHMAKER = Matchmaker(POOLS, LIVE_CLIENTS, waiting=WAITING, rescue=RESCUE, compat=COMPAT, store=POOL_STORE,
                        activate=ACTIVATOR.activate, tasks=db["tasks"], matchmaking=MATCHMAKING, power=POWER)

AVERAGE = WeightAverage(CHECKPOINT_DIR, model=MODEL, model_size=MODEL_SIZE, decay=CROWDGPT_WEIGHT_EMA_DECAY, min_dt=CROWDGPT_WEIGHT_EMA_MIN_DT,
                        online=CROWDGPT_AGG_MODE == "online", mem_guard=mem_guard, free_disk=lambda: _free_disk_bytes(),
                        disk_reserve=HARDEN["MIN_FREE_DISK_UPLOAD_BYTES"], drop_cache=drop_page_cache)
MOMENTUM = OuterMomentum(CHECKPOINT_DIR / "outer_momentum.f32", model_size=MODEL_SIZE, config=MODEL_CONFIG, default=CROWDGPT_OUTER_MOMENTUM,
                         wte_default=CROWDGPT_WTE_OUTER_MOMENTUM, cross_check=CROSS_CHECK, step_tokens=ONLINE_STEP_TOKENS, mem_guard=mem_guard,
                         free_disk=lambda: _free_disk_bytes(), disk_reserve=HARDEN["MIN_FREE_DISK_UPLOAD_BYTES"], drop_cache=drop_page_cache)
MERGER = DeltaMerger(DELTA_TEMP_DIR, model_size=MODEL_SIZE, engram_dim=ENG_DIM, engram_buckets=ENG_NUM_BUCKETS, drop_cache=drop_page_cache)
GATE = CrossCheckGate(
    GeometricCheck(tasks=db["tasks"], hardware=client_hardware, stream_steps=STREAMS.steps, limits=HARDEN, cross_check=CROSS_CHECK,
                   **two_delta_limits()._asdict()),
    publog=PUB, fallback=CROWDGPT_GATE_FALLBACK)
CROSS_CHECKS = PoolCrossCheck(GATE, flags=ByzantineFlags(USERS, publog=PUB, ban_threshold=CROSS_CHECK["BAN_THRESHOLD"]), users=USERS,
                              model_size=MODEL_SIZE, mem_guard=mem_guard)
VERDICTS = PoolVerdicts(ORCH, publog=PUB, round_state=round_state, model=MODEL)
ANCHOR = Anchor()
AGGREGATION = AggregationStep(
    model=MODEL, model_size=MODEL_SIZE, config=MODEL_CONFIG, engram_buckets=ENG_NUM_BUCKETS,
    fl_config=FL_CONFIG, cross_check=CROSS_CHECK, harden=HARDEN,
    momentum=MOMENTUM, budget=BUDGET, anchor=ANCHOR, lag=POOL_LAG, snapshots=SNAPSHOTS, checkpoints=CHECKPOINTS, average=AVERAGE, publog=PUB,
    shard_lock=shard_lock, weights_lock=weights_lock, stats_lock=stats_lock,
    online=CROWDGPT_AGG_MODE == "online", step_tokens=ONLINE_STEP_TOKENS, stale_half_steps=STALE_DAMP_HALF_STEPS,
    checkpoint_every=AGG_CHECKPOINT_EVERY, evict_below_gb=OUTER_MEMMAP_EVICT_BELOW_GB,
    mem_guard=mem_guard, available_gb=available_gb, trim_heap=MEMORY.trim_heap)
AGG_QUEUE = AggregationQueue(POOLS, scheduling=ORCH.scheduling if ORCH is not None else None, model=MODEL,
                             apply=AGGREGATION.run, wait_idle=STREAMS.wait_idle, max_batch=ONLINE_AGG_MAX_BATCH)
COMPLETION = PoolCompletion(POOLS, cross_checks=CROSS_CHECKS, verdicts=VERDICTS, merger=MERGER, queue=AGG_QUEUE, store=POOL_STORE,
                            times=POOL_TIMES, publog=PUB, online=CROWDGPT_AGG_MODE == "online", model_size=MODEL_SIZE,
                            cross_check=CROSS_CHECK, power=POWER)

# ============ PUBLIC LOG HELPERS ============
REFUSALS = Refusals(PUB)
TRAFFIC = ControlPlaneTraffic(round_state)
LEDGER = SubmissionLedger(ORCH, model=MODEL, round_state=round_state, pools=POOLS, tasks=db["tasks"], tickets=TICKETS, refusals=REFUSALS, limits=HARDEN)

LIFECYCLE = PoolLifecycle(POOLS, LIVE_CLIENTS, rescue=RESCUE, activate=ACTIVATOR.activate, store=POOL_STORE, times=POOL_TIMES,
                          publog=PUB, tasks=db["tasks"], matchmaking=MATCHMAKING, cross_check=CROSS_CHECK,
                          model_version=MODEL_VERSION, complete=COMPLETION.spawn)

# ============ MODEL WEIGHTS ============
# ============ HUGGINGFACE UPLOAD ============
PUBLISHED = PublicationState()

# Allow serving HF weights across multi-step online intervals (default 128 gives ample margin
# above 40-step HF uploads so clients never fall back to 2 GB coordinator streams during upload).
HF_STALE_STEPS = max(0, env_int("CROWDGPT_HF_STALE_STEPS", 128))
HUB_REPO = HubRepository(HF_REPO_ID, enabled=HF_ENABLED)
DOWNLOADS = WeightDownloads(HUB_REPO, published=PUBLISHED, model=MODEL, snapshots=SNAPSHOTS, max_lag=HF_STALE_STEPS)
# Routine HF uploads push only bf16 (2 GB, 3x faster & smaller); fp32 (4 GB) archives every 24h
# by default (0 = every upload, <0 = never).
HF_FP32_UPLOAD_HOURS = env_float("CROWDGPT_HF_FP32_UPLOAD_HOURS", 24.0)
WEIGHT_EMA_UPLOAD_HOURS = env_float("CROWDGPT_WEIGHT_EMA_UPLOAD_HOURS", 6.0)
# Periodic lightweight bf16 HF sync in online mode so clients never train 60-107 steps behind
# live weights between 3h round boundaries. Cooldown (default 25 min) caps commit rate.
HF_UPLOAD_MAX_STEPS = max(0, env_int("CROWDGPT_HF_UPLOAD_STEPS", 20))
HF_UPLOAD_MIN_INTERVAL_S = max(60.0, env_float("CROWDGPT_HF_UPLOAD_MIN_MINUTES", 25.0) * 60.0)
BLOCK_COORDINATOR_WEIGHT_STREAMS = os.getenv("CROWDGPT_BLOCK_COORDINATOR_WEIGHT_STREAMS", "0") == "1"
MODEL_SPEC = ModelSpec(version=MODEL_VERSION, config=MODEL_CONFIG, size=MODEL_SIZE, engram_size=ENG_PARAMS, engram_dim=ENG_DIM)
UPLOADER = WeightUploader(
    repo=HUB_REPO, downloads=DOWNLOADS, published=PUBLISHED, api=lambda: HfApi(token=HF_TOKEN),
    model=MODEL, spec=MODEL_SPEC, looped=is_v17_config(MODEL_CONFIG), engram_buckets=ENG_NUM_BUCKETS, average=AVERAGE,
    latest_checkpoint=PATHS.latest_checkpoint, work_dir=CHECKPOINT_DIR, data_dir=DATA_DIR,
    round_state=round_state, queue_lock=AGG_QUEUE.lock, publog=PUB,
    fp32_hours=HF_FP32_UPLOAD_HOURS, average_hours=WEIGHT_EMA_UPLOAD_HOURS,
    max_steps=HF_UPLOAD_MAX_STEPS, min_interval_s=HF_UPLOAD_MIN_INTERVAL_S, interval_hours=HF_UPLOAD_INTERVAL_HOURS,
    available_gb=available_gb, free_disk=lambda: _free_disk_bytes(), drop_cache=drop_page_cache, trim_heap=MEMORY.trim_heap)


# ============ STATUS ============
STATUS_FILES = StatusFiles(
    BASE_DIR, stats=RUN_STATS, users=USERS, live=LIVE_CLIENTS, pools=POOLS, round_state=round_state, model=MODEL,
    published=PUBLISHED, downloads=DOWNLOADS, flag_counts=byzantine_flag_counts, cross_check=CROSS_CHECK, matchmaking=MATCHMAKING,
    publog=PUB, repo=HUB_REPO, api=lambda: HfApi(token=HF_TOKEN), add_file=lambda **kw: CommitOperationAdd(**kw))

def _fetch_published(filename: str, revision: str) -> str:
    """Download one file of a published commit. Returns its path."""
    cache = CHECKPOINT_DIR / "hf_cache"
    cache.mkdir(parents=True, exist_ok=True)
    return hf_hub_download(repo_id=HF_REPO_ID, filename=filename, revision=revision, token=HF_TOKEN, cache_dir=str(cache))

RATCHET = LossRatchet(CHECKPOINTS.files, model=MODEL, checkpoints=CHECKPOINTS, config=HARDEN, round_state=round_state, publog=PUB,
                      shard_lock=shard_lock, stats_lock=stats_lock)
ROUND_LOG = RoundLog(ORCH, node_id=NODE_ID, publog=PUB, model=MODEL, ratchet=RATCHET, traffic=TRAFFIC, run_stats=RUN_STATS, published=PUBLISHED,
                     evaluator=RoundEvaluator(HARDEN, round_state=round_state, model=MODEL, checkpoint=PATHS.latest_checkpoint),
                     tasks=db["tasks"], repo_id=HF_REPO_ID, data_dir=DATA_DIR)

# ============ CHUNKED UPLOAD STATE ============
UPLOADS = UploadSessions(UPLOAD_DIR, ttl_s=UPLOAD_TTL_SECONDS, limits=HARDEN, free_bytes=lambda: _free_disk_bytes())
MEMORY.watch(uploads=UPLOADS, snapshots=SNAPSHOTS, streams=STREAMS)

DISK_USAGE = DiskUsage(BASE_DIR, checkpoints=CHECKPOINT_DIR, deltas=DELTA_TEMP_DIR, upload_dir=UPLOAD_DIR, work=WORK_TMP, uploads=UPLOADS, pools=POOLS,
                       limits=HARDEN, max_checkpoints=FL_CONFIG["MAX_CHECKPOINTS"])

TASK_PAYLOAD = TaskPayload(
    spec=MODEL_SPEC, codecs=CODEC_GATE.codecs, dataset=DATASET, dataset_config=DATASET_CONFIG, round_state=round_state, tasks=db["tasks"],
    model=MODEL, cross_check=CROSS_CHECK, sizer=SIZER, compat=COMPAT, store=POOL_STORE, snapshots=SNAPSHOTS, downloads=DOWNLOADS, tickets=TICKETS)
TASKS = TaskDispatcher(
    live=LIVE_CLIENTS, pools=POOLS, users=USERS, dataset=DATASET, chunks=CHUNKS, sizer=SIZER, lifecycle=LIFECYCLE, matchmaker=MATCHMAKER,
    times=POOL_TIMES, tickets=TICKETS, payload=TASK_PAYLOAD, limits=HARDEN, round_config=ROUND_CONFIG, matchmaking=MATCHMAKING,
    free_disk=lambda: _free_disk_bytes(), persist_round=ROUNDS.save, shard_lock=shard_lock,
    shortest_s=ROUND_END.min_train_s + ROUND_END.margin_s, hub_only=BLOCK_COORDINATOR_WEIGHT_STREAMS and HF_ENABLED)

ROUND_STATUS = RoundStatus(
    live=LIVE_CLIENTS, pools=POOLS, model=MODEL, spec=MODEL_SPEC, published=PUBLISHED, downloads=DOWNLOADS, codecs=CODEC_GATE,
    versions=CLIENT_VERSIONS, momentum=MOMENTUM, average=AVERAGE, queue=AGG_QUEUE, flow=TASKS.flow, gate=GATE, anchor=ANCHOR,
    refusals=REFUSALS, traffic=TRAFFIC, publog=PUB, round_config=ROUND_CONFIG, matchmaking=MATCHMAKING,
    persist_round=ROUNDS.save, shard_lock=shard_lock, stale_steps=HF_STALE_STEPS,
    upload_steps=HF_UPLOAD_MAX_STEPS, stale_damp_half_steps=STALE_DAMP_HALF_STEPS)

# ============ BACKGROUND THREADS ============
CLEANUP = Cleanup(
    deltas=DELTA_TEMP_DIR, work=WORK_TMP, usage=DISK_USAGE, free_disk=lambda: _free_disk_bytes(), pools=POOLS, queue=AGG_QUEUE, live=LIVE_CLIENTS,
    waiting=WAITING, uploads=UPLOADS, snapshots=SNAPSHOTS, streams=STREAMS, lifecycle=LIFECYCLE, auth_limits=AUTH_LIMITS,
    db=db, tickets=TICKETS.by_client, tickets_by_task=TICKETS.by_task, round_state=round_state,
    last_seen=[LEDGER.last_submit, CODEC_GATE.dense.seen], per_round=[LEDGER.per_client, LEDGER.per_subnet],
    config=FL_CONFIG, trim_heap=MEMORY.trim_heap)
WATCHDOG = RoundWatchdog(
    live=LIVE_CLIENTS, pools=POOLS, times=POOL_TIMES, completion=COMPLETION, queue=AGG_QUEUE, aggregation=AGGREGATION, ratchet=RATCHET,
    checkpoints=CHECKPOINTS, model=MODEL, budget=BUDGET, dataset=DATASET, chunks=CHUNKS, rounds=ROUNDS, round_log=ROUND_LOG,
    status_files=STATUS_FILES, uploader=UPLOADER, published=PUBLISHED, config=HARDEN, round_config=ROUND_CONFIG, lock=shard_lock,
    mem_guard=mem_guard, online=CROWDGPT_AGG_MODE == "online", step_tokens=ONLINE_STEP_TOKENS, hf_enabled=HF_ENABLED)

threading.Thread(target=CLEANUP.run_forever, daemon=True).start()
threading.Thread(target=WATCHDOG.run_forever, daemon=True).start()
threading.Thread(target=STATUS_FILES.push_forever, daemon=True).start()
threading.Thread(target=STATUS_FILES.write_forever, daemon=True).start()
if MODEL_VERSION == "v1.7" and DATASET_REFRESH_INTERVAL_S > 0:
    threading.Thread(target=CHUNKS.refresh_forever, args=(DATASET_REFRESH_INTERVAL_S,), daemon=True).start()

# ============ HARDENING HELPERS ============
def _free_disk_bytes() -> int:
    try: return shutil.disk_usage(str(CHECKPOINT_DIR)).free
    except Exception: return 1 << 60

# ============ SUBMISSION PROCESSING ============
DELTA_READER = DeltaReader(CODEC_GATE, model_size=MODEL_SIZE, engram_dim=ENG_DIM, engram_buckets=ENG_NUM_BUCKETS, limits=HARDEN, publog=PUB, work=WORK_TMP,
                           mem_guard=mem_guard)
PROCESSOR = SubmissionProcessor(
    ledger=LEDGER, reader=DELTA_READER, tickets=TICKETS, tasks=db["tasks"], pools=POOLS, round_state=round_state, model=MODEL, hardware=client_hardware,
    cross_checks=CROSS_CHECKS, lifecycle=LIFECYCLE, completion=COMPLETION, users=USERS, stats=RUN_STATS, stats_lock=stats_lock, checkpoints=CHECKPOINTS,
    status_files=STATUS_FILES, publog=PUB, deltas=DELTA_TEMP_DIR, work=WORK_TMP, limits=HARDEN, norms=FL_CONFIG, full_rank=LORA_CONFIG["FULL_RANK"],
    cross_check=CROSS_CHECK, round_config=ROUND_CONFIG, max_header_bytes=MAX_SUBMIT_HEADER_BYTES, max_unpacked_bytes=MAX_DECOMPRESSED_BYTES,
    projected_since=EMB_SHARED_AT, plausible_loss=plausible_loss)
INTAKE = UploadIntake(
    UPLOADS, tasks=db["tasks"], pools=POOLS, users=USERS, round_state=round_state,
    submissions=ORCH.submission if ORCH is not None else None, objects=OBJECT_STORE,
    sizes=UploadLimits(direct_bytes=MAX_DIRECT_BODY_BYTES, total_bytes=MAX_TOTAL_UPLOAD_BYTES, chunk_bytes=MAX_CHUNK_BYTES,
                       chunks=MAX_CHUNKS, engram_rows=ENG_NUM_BUCKETS,
                       require_q4_engram=CLIENT_ENGRAM_CODEC == "q4" and ENGRAM_CODEC_POLICY == "reject"))
FINALIZER = UploadFinalizer(
    UPLOADS, users=USERS, submissions=ORCH.submission if ORCH is not None else None, objects=OBJECT_STORE,
    process=PROCESSOR.submit, already_submitted=LEDGER.already_submitted, duplicate_response=LEDGER.duplicate, limits=HARDEN)

# ============ FASTAPI + /fl/* ENDPOINTS ============
LIFESPAN = ServerLifespan(
    chunks=CHUNKS, users=USERS, checkpoints=CHECKPOINTS, ratchet=RATCHET, model=MODEL, initialize_model=FRESH_WEIGHTS.fill, snapshots=SNAPSHOTS,
    momentum=MOMENTUM, countries=COUNTRIES, rounds=ROUNDS, live=LIVE_CLIENTS, pools=POOLS, queue=AGG_QUEUE, average=AVERAGE, uploader=UPLOADER,
    status_files=STATUS_FILES, publog=PUB, round_config=ROUND_CONFIG, deltas=DELTA_TEMP_DIR, upload_dir=UPLOAD_DIR, work=WORK_TMP,
    boot_log=BootLog(port=PORT, live=LIVE_CLIENTS, dataset=DATASET, codecs=CODEC_GATE.codecs, versions=CLIENT_VERSIONS, model_size=MODEL_SIZE,
                     matchmaking=MATCHMAKING, cross_check=CROSS_CHECK, config=HARDEN))
limiter = Limiter(key_func=get_remote_address)
app = FastAPI(title="CrowdGPT Continuous FL Coordinator", version=SERVER_VERSION, lifespan=LIFESPAN.lifespan)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
# Services the routers reach with Depends (see auth/dependencies.py).
app.state.admin_secret = ADMIN_SECRET
app.state.users = USERS
app.state.reset_mail = RESET_MAIL
app.state.auth_limits = AUTH_LIMITS
app.include_router(auth_router.router)
app.state.orch = ORCH
app.state.nodes = NodeRegistry(ORCH.store) if ORCH is not None else None
app.state.public_log = PUB
app.state.model = MODEL
app.state.published = PUBLISHED
app.state.dataset = DATASET
app.state.run_stats = RUN_STATS
app.include_router(records_router.router)
app.state.leaderboard_file = BASE_DIR / "leaderboard.json"
app.include_router(leaderboards_router.router)
app.include_router(proposals_router.router)
app.state.countries = COUNTRIES
app.state.country_lookup = COUNTRY_LOOKUP
app.state.live_clients = LIVE_CLIENTS
app.include_router(geo_router.router)
app.state.coordinator = Coordinator(round_state=round_state, round_lock=shard_lock,
                                    persist_round_state=ROUNDS.save, purge_user_work=WorkPurge(POOLS, round_state, store=POOL_STORE, lock=shard_lock).purge,
                                    persist_pool_removed=POOL_STORE.removed,
                                    refresh_status=lambda: STATUS_FILES.write(push_hf=False), power_config=POWER)
app.state.public_url = HARDEN["PUBLIC_URL"]
app.include_router(moderation_router.router)
app.include_router(account_admin_router.router)
app.include_router(geo_admin_router.router)
app.state.client_versions = CLIENT_VERSIONS
app.include_router(round_admin_router.router)
app.state.pools = POOLS
app.state.settings = Settings(cross_check=CROSS_CHECK, matchmaking=MATCHMAKING)
app.include_router(pool_admin_router.router)
app.state.uploader = UPLOADER
app.state.status_files = STATUS_FILES
app.state.weight_admin = WeightAdmin(
    model=MODEL, checkpoints=CHECKPOINTS, momentum=MOMENTUM, average=AVERAGE, snapshots=SNAPSHOTS, ratchet=RATCHET, budget=BUDGET,
    weight_norm=WEIGHT_NORM, stats=RUN_STATS, round_state=round_state, dataset=DATASET, chunks=CHUNKS, pools=POOLS, tickets=TICKETS.by_client,
    init_weights=FRESH_WEIGHTS.base_weights, fetch=_fetch_published, persist_round=ROUNDS.save,
    queue_lock=AGG_QUEUE.lock, shard_lock=shard_lock, weights_lock=weights_lock, stats_lock=stats_lock,
    drop_cache=drop_page_cache, trim_heap=MEMORY.trim_heap)
app.include_router(model_admin_router.router)
app.state.disk_usage = DISK_USAGE
app.include_router(disk_admin_router.router)
app.state.model_files = CHECKPOINTS.files
app.state.loss_ratchet = RATCHET
app.include_router(evaluation_router.router)
app.include_router(model_router.router)
app.state.server_info = ServerInfo(version=SERVER_VERSION, started_at=time.time())
app.state.model_spec = MODEL_SPEC
app.state.hub = Hub(repo_id=HF_REPO_ID, enabled=HF_ENABLED, upload_interval_hours=HF_UPLOAD_INTERVAL_HOURS,
                    direct_downloads=lambda: bool(DOWNLOADS.metadata()))
app.state.weight_norm = WEIGHT_NORM
app.state.pool_lag = POOL_LAG
app.state.pool_times = POOL_TIMES
app.include_router(status_router.router)
app.state.object_uploads = ObjectUploads(store=OBJECT_STORE, tmp_dir=WORK_TMP, max_bytes=MAX_TOTAL_UPLOAD_BYTES)
app.include_router(object_router.router)
app.state.upload_sessions = UPLOADS
app.state.upload_intake = INTAKE
app.state.upload_finalizer = FINALIZER
app.state.upload_lane = UPLOAD_LANE
app.include_router(upload_router.router)
app.state.tasks = TASKS
app.state.codec_gate = CODEC_GATE
app.state.pool_lifecycle = LIFECYCLE
app.state.pool_completion = COMPLETION
app.state.weight_streams = STREAMS
app.include_router(task_router.router)
app.state.round_status = ROUND_STATUS
app.include_router(round_router.router)
app.middleware("http")(TRAFFIC.middleware)
app.middleware("http")(REFUSALS.middleware)

@app.middleware("http")
async def _stamp_country_middleware(request: Request, call_next):
    stamp_client_country(request, COUNTRY_LOOKUP, COUNTRIES, client_hardware)
    response = await call_next(request)
    stamp_client_country(request, COUNTRY_LOOKUP, COUNTRIES, client_hardware)
    return response

# Auth is a Bearer header, never a cookie, so cross-origin requests never need credentials. With
# allow_credentials=True Starlette echoed each site's origin back with Allow-Credentials: true.
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_credentials=False,
    allow_methods=["*"], allow_headers=["*"],
    expose_headers=["X-Task-Id", "X-Shard-Id", "X-Chunk-Idx", "X-Global-Step",
                    "X-Model-Size", "X-Quantized", "X-Round", "X-Status",
                    "X-Pool-Id", "X-Pool-Fill"],
)

# ============ COMMAND ============
def wire_anchor_from_env() -> dict | None:
    """Register the deployment's anchor step if one was configured.

    See ``anchor_runtime``: ``CROWDGPT_ANCHOR_FACTORY=module:callable`` supplies a
    step, ``CROWDGPT_ANCHOR_EVERY`` supplies the cadence. Both unset (the default)
    leaves the server exactly as it was. A broken factory is logged and ignored —
    anchoring is an optimisation, not a correctness requirement of a round.
    """
    try:
        from crowdgpt_server import anchor_runtime
        state = anchor_runtime.wire_from_env(ANCHOR.register)
    except Exception as exc:                              # noqa: BLE001 - env wiring
        log.error("❌ Anchor factory wiring failed: %s", exc)
        return None
    if state is not None:
        log.info("⚓ Anchor factory wired: every %s round(s)", state.get("every"))
    return state

def main():
    """Run the coordinator (the `crowdgpt-server` command)."""
    import uvicorn
    log.info(f"📁 State directory: {BASE_DIR}")
    wire_anchor_from_env()
    from logging.handlers import RotatingFileHandler
    log_file = BASE_DIR / "server.log"
    file_handler = RotatingFileHandler(log_file, maxBytes=50 * 1024 * 1024, backupCount=5)
    file_handler.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S'))
    logging.getLogger().addHandler(file_handler)
    logging.getLogger().setLevel(logging.INFO)

    import threading as _th
    try: import resource; _np = resource.getrlimit(resource.RLIMIT_NPROC)[0]
    except Exception: _np = '?'
    log.info(f"🔧 Threads: cpu={os.cpu_count()} torch={torch.get_num_threads()} active={_th.active_count()} "
             f"nproc_soft={_np}")
    uvicorn.run(app, host="0.0.0.0", port=PORT, log_level="info",
                access_log=os.environ.get("CROWDGPT_ACCESS_LOG", "1") == "1")


if __name__ == "__main__":
    main()
