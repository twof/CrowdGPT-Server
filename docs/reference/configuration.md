# Configuration

Every environment variable the server reads, as of version 3.4, with its default. Values are read
once at import time, except the few marked *per call*.

Three rules apply throughout:

- **Literal before environment.** `ADMIN_SECRET`, `HF_TOKEN`, `CROWDGPT_PUBLIC_URL` and the SMTP
  settings have a literal near the top of `server.py`. A non-empty literal wins over the
  environment. Keep them empty (a test enforces this).
- **Clamping.** Most numeric values are clamped to a safe range. Out-of-range values are corrected,
  not rejected.
- **Constants.** Some settings are not configurable at all and need an edit of `server.py`
  ([see below](#constants)).

## State and paths

| Variable | Default | Effect |
|---|---|---|
| `CROWDGPT_HOME` | working directory | `BASE_DIR`: accounts, logs, keys, and v1.6 state. See [State and files](state-and-files.md). |
| `CROWDGPT_MODEL_VERSION` | `v1.6` | `v1.6` or `v1.7`. Any other value aborts the start. v1.7 keeps its state under `runs/v1.7`. |
| `CROWDGPT_STATE_DIR` | – | Overrides `STATE_DIR` (checkpoints, data, uploads). |
| `CROWDGPT_DATA_ROOT` | – (Docker: `/data`) | v1.6: the database and the object store go here. Other versions: `STATE_DIR` = `<root>/runs/<version>`. |
| `CROWDGPT_ORCHESTRATOR_DB` | see State and files | SQLite path. |
| `CROWDGPT_OBJECT_DIR` | see State and files | Local object store directory. |
| `CROWDGPT_OBJECT_URL_BASE` | `/fl/object` | URL prefix of presigned uploads. |
| `CROWDGPT_AUDIT_MIRROR` | – | Also copy `public_rounds.jsonl` to this path after each round. |

## Process

| Variable | Default | Effect |
|---|---|---|
| `CROWDGPT_TORCH_THREADS` | `4` | torch threads, and the default for `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `NUMEXPR_NUM_THREADS` |
| `CROWDGPT_MALLOC_TUNE` | `1` | `0` disables the glibc malloc tuning |
| `CROWDGPT_MALLOC_ARENAS` | `2` | glibc `M_ARENA_MAX` |
| `CROWDGPT_MEM_LIMIT_GB` | `0` | Extra memory ceiling for the memory guards |
| `CROWDGPT_REQUEST_THREADS` | `24` | Thread pool for synchronous routes |
| `CROWDGPT_ACCESS_LOG` | `1` | `0` turns off the uvicorn access log |

## Model and dataset

| Variable | Default | Effect |
|---|---|---|
| `CROWDGPT_INIT_MODE` | `ln_identity` | Initialisation of a fresh model: `ln_identity` or `flat` |
| `CROWDGPT_EMB_SHARED` | `0.1` | v1.7 `embShared` |
| `CROWDGPT_DATASET_REPO_ID` | `Vxtzq/CrowdGPT` (v1.6), `CrowdGPT/CrowdGPT-v2-600B` (v1.7) | Hugging Face dataset with `chunk_*.bin` |
| `CROWDGPT_FALLBACK_CHUNKS` | `5659` (v1.6), `0` (v1.7) | Chunk count used when discovery fails |
| `CROWDGPT_DATASET_REFRESH_S` | `1800` (≥ 60, `0` off) | v1.7: how often new chunks are picked up |
| `CROWDGPT_SNAPSHOT_RING` | `1` | bf16 weight snapshots kept for streaming |
| `CROWDGPT_MAX_CHECKPOINTS` | `1` | `model_step_N.bin` files kept |

## Client admission and codecs

| Variable | Default | Effect |
|---|---|---|
| `CROWDGPT_MIN_CLIENT_VERSION` | – | Minimum client version. The higher of this and `checkpoints/min_client_version.json` applies. |
| `CROWDGPT_BLOCK_UNVERSIONED` | `1` | A missing version header counts as version 0 |
| `CROWDGPT_SPARSE_FRAC` | `0.0625` | Share of entries a sparse delta keeps |
| `CROWDGPT_DENSE_DELTA_POLICY` | `deprecated` | `reject` refuses dense deltas with 426; `deprecated` accepts them and cuts them down |
| `CROWDGPT_ENGRAM_CODEC` | `q4` | Engram codec asked of clients |
| `CROWDGPT_ENGRAM_CODEC_POLICY` | `prefer` | `reject` refuses bf16 engram tails with 426 |
| `CROWDGPT_EMB_SHARED_AT` | `2026-12-05T18:00:00Z` | After this time, deltas must use the `embproj1` schema |
| `CROWDGPT_BLOCK_COORDINATOR_WEIGHT_STREAMS` | `0` | `1`: never stream weights; clients must use Hugging Face |
| `CROWDGPT_HF_STALE_STEPS` | `128` | How far behind a Hugging Face revision may be to be handed out |

## Matchmaking, pools and rounds

| Variable | Default | Effect |
|---|---|---|
| `CROWDGPT_POOL_SIZE` | `2` (≥ 2) | Members per pool |
| `CROWDGPT_POOL_OVERFLOW_MAX` | `0` (≤ 8) | Extra seats for clients that have waited too long |
| `CROWDGPT_STARVED_ADMIT_S` | `600` | Wait before such a seat is offered |
| `CROWDGPT_POOL_BF16` | `arch` | bf16 pooling: `off` (all fp32), `arch` (same GPU generation), `strict` (same card), `on` |
| `CROWDGPT_MATCH_FALLBACK_S` | `90` (`0` off) | Wait before looser matching |
| `CROWDGPT_FORMING_TIMEOUT_S` | `1800` | A forming pool with 2+ members is activated after this |
| `CROWDGPT_BF16_SOLO_DISSOLVE_S` | `1800` (≥ 60) | A solo bf16 forming pool dissolves after this |
| `CROWDGPT_FP32_SOLO_DISSOLVE_S` | `3600` (≥ 60) | A solo fp32 forming pool dissolves after this |
| `CROWDGPT_POOL_COMPLETE_S` | `4500` | A training pool must complete within this |
| `CROWDGPT_POOL_TIMEOUT_S` | `14400` | Ticket lifetime |
| `CROWDGPT_STEP_BUDGET_FRACTION` | `0.6` | Share of `POOL_COMPLETE_S` the slowest member may train |
| `CROWDGPT_UNMEASURED_TOK_S` / `_CPU_TOK_S` | `450` / `150` | Throughput assumed when a client reports none |
| `CROWDGPT_ROUND_END_MARGIN_S` | `300` | Time kept free at the end of a round for uploads |
| `CROWDGPT_ROUND_END_MIN_TRAIN_S` | `600` | Minimum training time worth a task |
| `CROWDGPT_POOL_RESCUE` | `1` | `0` disables rescue seats |
| `CROWDGPT_RESCUE_MIN_LEFT_S` | `900` | Round time needed to open a rescue seat |
| `CROWDGPT_RESCUE_DL_MARGIN_S` | `300` | Download time allowed to a rescuer |
| `CROWDGPT_POWER_SOLO_ENABLED` | `1` | Power users may train alone |
| `CROWDGPT_POWER_SOLO_WEIGHT` | `1.0` (0.05–1) | Weight of a power user's solo delta |
| `CROWDGPT_POWER_JOIN_ANY_POOL` | `0` | `1`: power users join any compatible forming pool |
| `CROWDGPT_HW_BS_TOLERANCE` | `1.0` | Reported only; no effect |

## Task targets

| Variable | Default | Effect |
|---|---|---|
| `CROWDGPT_TARGET_LOCAL_STEPS` | `500` | Base step count, scaled by VRAM |
| `CROWDGPT_TARGET_BATCH_SIZE` | `2` | Batch size per member (`0` = the client's own) |
| `CROWDGPT_TARGET_ACCUM_STEPS` | `8` | Gradient accumulation |
| `CROWDGPT_TARGET_AUTOCAST` | `any` | Fallback precision |
| `CROWDGPT_TARGET_OPTIMIZER` | `any` | Fallback optimizer |
| `CROWDGPT_TARGET_LR` | `1e-4` (≤ 1e-2) | Learning rate, when every member supports a server-set one |
| `CROWDGPT_TARGET_WARMUP_STEPS` | `10` (≤ 32) | Warmup, when every member supports it |

## Verification

| Variable | Default | Effect |
|---|---|---|
| `CROWDGPT_N2_MAX_NORM_RATIO` | `4.0` | Duo: maximum step-normalised norm ratio |
| `CROWDGPT_N2_MIN_COS` | `0.5` | Duo: minimum cosine similarity |
| `CROWDGPT_CROSS_CHECK_THRESHOLD` | `5.0` (≥ 1.01) | Pools of 3+: outlier distance relative to the core pair |
| `CROWDGPT_BYZANTINE_BAN_THRESHOLD` | `3` | Flags on a /24 before a 24 h ban |
| `CROWDGPT_CROSS_CHECK` | `objective` | *Per call.* Gate preference. Without an evaluator the geometric gate runs anyway. |
| `CROWDGPT_CROSS_CHECK_ENABLED` | `1` | Status flag and minimum-time exemption only; does not disable the gate |
| `CROWDGPT_KRUM_RAM_BYTES` | 1.5 GiB | Memory for sparse distance computation before it works in bands |
| `CROWDGPT_ENGRAM_ROW_NORM_MAX` | `8.0` | L2 clip of an engram row |
| `CROWDGPT_ENGRAM_FULL_TRUST_WEIGHT` | `0.2` | Weight below which an engram update is scaled down |
| `CROWDGPT_COHORT_SIZE`, `CROWDGPT_COHORT_MAX_OVERFLOW` | `3`, `1` | Reported only |
| `CROWDGPT_KRUM_F`, `CROWDGPT_DUP_REL_DIST`, `CROWDGPT_TOKEN_CAP_FACTOR` | `1`, `0.02`, `3.0` | Read but unused |

## Submissions and uploads

| Variable | Default | Effect |
|---|---|---|
| `CROWDGPT_REQUIRE_TASK_TICKET` | `0` | `1`: refuse submissions without a ticket |
| `CROWDGPT_MIN_TRAIN_TIME_S` | `900` | Minimum time between ticket and submit |
| `CROWDGPT_MIN_SUBMIT_INTERVAL_S` | `0` | Minimum spacing between submits of one client |
| `CROWDGPT_MAX_SUBMISSIONS_PER_CLIENT_ROUND` | `0` (off) | Quota per client per round |
| `CROWDGPT_MAX_SUBMISSIONS_PER_SUBNET_ROUND` | `500` | Quota per /24 per round |
| `CROWDGPT_MAX_LOCAL_STEPS` | `200000` | Clamp on claimed steps |
| `CROWDGPT_MAX_TOKENS_PER_STEP` | 128 × (seq + 1) × 1.25 | Clamp on claimed tokens per step |
| `CROWDGPT_MAX_TOKENS_PER_SEC` | `1e6` | Clamp on claimed throughput |
| `CROWDGPT_MAX_CONCURRENT_UPLOADS` | `6` | Uploads processed at once (also the async finalize slots) |
| `CROWDGPT_UPLOAD_SLOT_WAIT_S` / `_ASYNC_S` | `60` / `480` | Wait for a slot before 503 |
| `CROWDGPT_DIRECT_UPLOADS_PER_SENDER` | `2` | Concurrent `/fl/submit` per sender |
| `CROWDGPT_MAX_OPEN_UPLOADS` | `0` (off) | Open chunked uploads |
| `CROWDGPT_UPLOAD_TTL_S` | `1800` | Idle chunked uploads expire after this |
| `CROWDGPT_MIN_FREE_DISK_TASK_BYTES` | 10 GiB | Below this, `/fl/task` waits |
| `CROWDGPT_MIN_FREE_DISK_UPLOAD_BYTES` | 4 GiB | Below this, uploads get 503 |
| `CROWDGPT_MAX_PENDING_DELTAS` | `0` | Read but unused |

## Aggregation

| Variable | Default | Effect |
|---|---|---|
| `CROWDGPT_SERVER_LR` | `0.7` | Outer learning rate (cosine-decayed to 5 % over 50 000 steps) |
| `CROWDGPT_OUTER_MOMENTUM` | `0.5` | *Per call.* Nesterov momentum on the trunk |
| `CROWDGPT_WTE_OUTER_MOMENTUM` | `0.0` | *Per call.* Momentum on the token embeddings, or `inherit` |
| `CROWDGPT_ONLINE_STEP_TOKENS` | `50000000` | Tokens that make one full outer step |
| `CROWDGPT_ONLINE_AGG_MAX_BATCH` | `8` | Pools applied together |
| `CROWDGPT_STALE_DAMP_HALF_STEPS` | `32` (`0` off) | Staleness damping |
| `CROWDGPT_MAX_DELTA_APPLY_NORM` | `12000` | Clip on a delta at apply time |
| `CROWDGPT_OUTER_EVICT_BELOW_GB` | `3.5` | Drop the momentum memory map below this free RAM |
| `CROWDGPT_WEIGHT_EMA_DECAY` | `0.95` (`0` off) | *Per call.* Weight EMA decay |
| `CROWDGPT_WEIGHT_EMA_MIN_DT` | `0.5` | *Per call.* Minimum accumulated step before an EMA update |
| `CROWDGPT_ANCHOR_FACTORY` | – | `module:callable` that returns a server-side training step |
| `CROWDGPT_ANCHOR_EVERY` | `0` (off) | Take that step every N steps |

## Loss check and evaluation

| Variable | Default | Effect |
|---|---|---|
| `CROWDGPT_LOSS_CHECK_MODE` | `off` | `log` or `enforce`. In online mode it never runs and also stops periodic checkpoints. See [Known gaps](../explanations/known-gaps.md). |
| `CROWDGPT_LOSS_CHECK_URL`, `_TOKEN` | – | Loss-check service and its bearer token |
| `CROWDGPT_LOSS_TOLERANCE` | `0.0` | Allowed loss increase |
| `CROWDGPT_LOSS_FAIL_OPEN` | `1` | Accept when the service is unreachable |
| `CROWDGPT_LOSS_TIMEOUT_S` | `1800` | Service timeout |
| `CROWDGPT_EVAL_URL` | – | Held-out evaluator (`POST <url>/eval`, see `tools/eval_service.py`) for round records |
| `CROWDGPT_EVAL_TIMEOUT_S` | `1800` | Evaluator timeout |

## Hugging Face

| Variable | Default | Effect |
|---|---|---|
| `HF_TOKEN` | – | Write token. Without it nothing is published. |
| `CROWDGPT_HF_REPO_ID` | `Vxtzq/Crowd-v1.6` (v1.6), `CrowdGPT/Crowd-v1.7` (v1.7) | Model repository |
| `CROWDGPT_HF_UPLOAD_STEPS` | `20` | Publish when this many steps behind |
| `CROWDGPT_HF_UPLOAD_MIN_MINUTES` | `25` | …but not more often than this |
| `CROWDGPT_HF_FP32_UPLOAD_HOURS` | `24` (`0` every time, < 0 never) | fp32 copy cadence |
| `CROWDGPT_WEIGHT_EMA_UPLOAD_HOURS` | `6` | EMA copy cadence |

## Accounts, security and mail

| Variable | Default | Effect |
|---|---|---|
| `CROWDGPT_ADMIN_SECRET` | – | Admin secret. Empty: every admin route returns 403. |
| `CROWDGPT_TRUSTED_PROXIES` | `127.0.0.1/32,::1/128` | CIDRs whose forwarding headers are believed |
| `CROWDGPT_PUBLIC_URL` | – (`https://server.crowdgpt.net` for links; `http://localhost:5006` in the node record) | Public base URL |
| `CROWDGPT_SESSIONS_PER_ACCOUNT` | `50` (`0` no cap) | Sessions kept per account |
| `CROWDGPT_PUBLIC_LOG_USERNAMES` | `1` | `0`: pseudonyms in the public log |
| `CROWDGPT_SMTP_HOST` | – | Mail relay. Empty: password recovery off. |
| `CROWDGPT_SMTP_PORT` | `587` | `465` for implicit TLS, otherwise STARTTLS |
| `CROWDGPT_SMTP_FROM` | – | Sender, required with a host |
| `CROWDGPT_SMTP_USERNAME`, `CROWDGPT_SMTP_PASSWORD` | – | Both or neither |

## Constants

Not configurable through the environment. Change them by editing `src/crowdgpt_server/server.py`.

| Name | Value | Meaning |
|---|---|---|
| `PORT`, host | `5006`, `0.0.0.0` | Listen address (IPv4 only) |
| `CROWDGPT_AGG_MODE` | `online` | One model update per pool, not per round |
| `ROUND_CONFIG["MAX_ROUND_HOURS"]` | `3.0` | Round length |
| `AGGREGATION_COOLDOWN_SEC` | `120` | Pause after a round end |
| `IP_TIMEOUT_S` | `900` | A client is gone after this much silence |
| `CLEANUP_INTERVAL_S` | `60` | Cleanup tick |
| `AGG_CHECKPOINT_EVERY` | `10` | Checkpoint every N steps |
| `CROWDGPT_MAX_STALE_STEPS` | `64` | Maximum ticket staleness |
| `CROWDGPT_GATE_FALLBACK` | `legacy` | Gate used when no evaluator is registered |
| `CLIENT_CODEC` | `sparse` | Codec asked of clients |
| `HF_UPLOAD_INTERVAL_HOURS` | `2` | Publish at least this often when behind |
| Upload limits | 90 MiB direct, 80 MiB per chunk, 512 chunks, 3 GiB total, 4 GiB decompressed | |
