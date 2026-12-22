"""Settings for aggregation: how the deltas of finished pools become a change to the weights."""
import os

from .env import env_float, env_int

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

# Denominator for the legacy adaptive online per-pool scale (when ONLINE_STEP_TOKENS == 0).
TARGET_TOKENS_PER_ROUND = 200_000_000

# How far ONE round may move the model, in "rounds of work".  The round's estimate is the PREVIOUS
# round's token count, so a fleet that grows makes sum(pool_w) exceed 1.0 — measured at 2.634
# on 2026-12-02, i.e. the model moved 2.6x per round while SERVER_LR said 1x.  Two
# consequences: the LR stopped being a rate, and the momentum carry fired 2.6x too often.
# Above ~1.25 you must lower SERVER_LR by the same factor or you are back where you started.
ROUND_WEIGHT_BUDGET = 1.0

# How many online updates a client's ticket may lag behind before it is refused.  Without
# this, advancing MODEL.step per update invalidates every in-flight ticket and the whole
# fleet gets 403 "base_weights_changed".
CROWDGPT_MAX_STALE_STEPS = 64

# In online mode CHECKPOINTS.save_step() would otherwise write 4 GB per update.
AGG_CHECKPOINT_EVERY = 10

# What an unmeasured round does with its deltas. "legacy" runs the geometric gate, which needs
# no model: a two-delta pool is compared member against member and a pair that agrees within
# 10% of the smaller norm is kept; anything that diverges more is discarded. That is the
# historical cross-check, and it stays in force when no replay evaluator is registered.
CROWDGPT_GATE_FALLBACK = "legacy"


# Fixed token budget representing ONE full DiLoCo outer step (dt = 1.0) in online mode
# (default 50M tokens = ~400 true DiLoCo outer steps per 20B tokens, using server-assigned
# pool token bounds). Set CROWDGPT_ONLINE_STEP_TOKENS=0 to fall back to the legacy adaptive
# round-EMA denominator (BUDGET.estimate) + ROUND_WEIGHT_BUDGET cap.
def online_step_tokens() -> int:
    return int(os.getenv("CROWDGPT_ONLINE_STEP_TOKENS", "50000000") or 0)


# Max queued online pools coalesced into a single AGGREGATION.run() call when busy.
def online_max_batch() -> int:
    return max(1, env_int("CROWDGPT_ONLINE_AGG_MAX_BATCH", 8))


# Keep outer_momentum.f32 warm in Linux page cache (~1.56 GiB trunk) while available RAM stays
# above this threshold. Evicting + synchronously flushing 1.56 GiB on every single online step
# throttled VPS disk IOPS to ~15 MB/s (~199 s/step). Set higher (e.g. 99) to force eviction.
def evict_below_gb() -> float:
    return env_float("CROWDGPT_OUTER_EVICT_BELOW_GB", 3.5)


# Smooth async staleness damping for online pools: scale = 1 / (1 + lag_steps / half_steps).
# At 32, a fresh pool (lag 0..4) keeps 89-100% weight while a severely stale pool (lag 64..107)
# is damped to 23-33% so stale gradients cannot compound into runaway overshoot. Set 0 to disable.
def stale_damp_half_steps() -> float:
    return env_float("CROWDGPT_STALE_DAMP_HALF_STEPS", 32.0)
