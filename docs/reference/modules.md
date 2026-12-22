# Modules

The modules of the `crowdgpt_server` package and the helper scripts, as of version 3.4. Paths are
relative to `src/crowdgpt_server/`.

## Package

| Module | Responsibility | Imports torch / FastAPI |
|---|---|---|
| `__init__.py` | Empty on purpose: importing a submodule must not load `server`. | no / no |
| `server.py` | The FastAPI app and almost all behaviour: identity, admission, matchmaking, tasks, uploads, validation, cross-check, aggregation, rounds, checkpoints, Hugging Face, status, admin routes. About 11 700 lines; see the section list below. | yes / yes |
| `paths.py` | `home()`: `CROWDGPT_HOME` or the working directory. | no / no |
| `public_log.py` | `PublicLog`: sanitised public events, loss history, static export, Hugging Face file operations. Module singleton `PUB`. | no / no |
| `password_recovery.py` | `ResetMailer` (SMTP, STARTTLS or implicit TLS), the recovery page, `RESET_PATH`. | no / yes (`HTMLResponse`) |
| `password_recovery.html` | The recovery page served at `/auth/reset-password`. | – |
| `pool_policy.py` | Pool size arithmetic: hard cap, `admits`, `activation_target`. | no / no |
| `krum_stream.py` | Delta file reader (dense, SPK1, SPK2 sparse), band readers, streaming pairwise distances, streaming add of a delta into the weights. A reference implementation that a deployment may replace. | yes / no |
| `outer_step.py` | The Nesterov outer step, expressed as streaming scales. | no / no |
| `solo_check.py` | Objective acceptance (held-out loss margin), MOSAIC module-scope checks, advisory round checks. Not the power-user check. | no / no |
| `anchor_step.py` | When to take an anchor step (`should_anchor`, `anchor_state`). | no / no |
| `anchor_runtime.py` | Loads `CROWDGPT_ANCHOR_FACTORY`; reference `make_anchor_step`. torch is imported inside functions. | lazy / no |

### Sections of `server.py`

`server.py` is divided by `# ============ NAME ============` banners. In order:

| Section | Contents |
|---|---|
| (header) | Thread caps, malloc tuning, the VOCAB-DIAG startup report |
| CONFIGURATION | Paths, state directories, opening the orchestrator, upload limits, Hugging Face and admin settings |
| AGGREGATION MODE | Online mode, outer momentum, EMA, token budgets, codec policy |
| MODEL | Model presets for v1.6 and v1.7, dataset config, engram size |
| MEMORY GUARDS | RSS, heap trimming, page cache, available memory |
| QUANTIZATION | Sparse codecs, dense-to-sparse, q4 engram decoding, engram apply |
| DISK-BASED DELTA STORAGE | Unused helpers |
| GLOBAL STATE | The in-memory dicts and tensors |
| DURABLE STATE ADAPTER | `_persist_*` mirror to SQLite; restore at startup; tickets and receipts |
| HARDENING | `FL_CONFIG`, `ROUND_CONFIG`, `HARDEN` limits, admin-secret check, log redaction |
| CROSS-CHECK CONFIG, MATCHMAKING CONFIG | Gate and pool settings |
| AUTH | `users.json`, passwords, sessions, bans, trust score, hardware headers |
| CLIENT IDENTITY, MULTI-DEVICE | Client IP, country, client keys |
| MINIMUM CLIENT VERSION, DELTA CODEC GATE, ENGRAM CODEC GATE | Admission gates |
| SUBNET HELPERS | /24 bans and byzantine flags |
| DATASET STATE, HF CHUNK DISCOVERY, CHUNK SCHEDULER | Dataset listing, permutation, pointer |
| GPU CLASSIFICATION | Architecture and card classes, forced fp32 |
| MATCHMAKING | Hardware signature, compatibility, `_matchmake`, `_activate_pool`, task payload, weight streaming, release, rescue seats, cross-check dispatch, pool completion, cleanup tick |
| POWER USERS | Solo training |
| PUBLIC LOG HELPERS | Pool results, round records, nutrition |
| MODEL WEIGHTS | Initialisation, load and save, checkpoints |
| HUGGINGFACE UPLOAD | Revisions, upload, sync at startup |
| STATUS | `status.json`, `leaderboard.json`, status push, `emergency_save` |
| LOSS RATCHET | External loss check |
| CHUNKED UPLOAD STATE | Upload bookkeeping and expiry |
| BACKGROUND THREADS | Cleanup, round watchdog, and their start |
| SUBMISSION PROCESSING | `process_decompressed_payload` |
| HARDENING HELPERS | Quotas, upload admission, token bounds, upload slots |
| CROSS-CHECK COHORT | Anchor wiring, outer momentum, EMA, objective and geometric gates |
| AGGREGATION | `apply_round_aggregation` |
| FASTAPI + /fl/* ENDPOINTS | App, middlewares, training routes |
| AUTH ROUTES, ADMIN ROUTES, PUBLIC STATS, PUBLIC LOG ENDPOINTS | The other routes |
| STARTUP | `startup`, `shutdown`, `main` |

## `orchestrator/`

HTTP-free services over one SQLite database, wired together by `service.Orchestrator`. The package
needs `numpy` (through `validation` → `fingerprints`) and `cryptography`. If importing it fails, the
server runs without persistence.

| Module | Responsibility | Used by the server |
|---|---|---|
| `service.py` | `Orchestrator` facade: one store, one identity, every service | yes |
| `state.py` | `StateStore`: connection, schema, transactions, events | yes |
| `domain.py` | Dataclasses: `RoundView`, `PoolView`, `TicketView`, `SubmissionView`, `VerificationView` | indirectly |
| `identity.py` | Ed25519 node key: create, load, sign, verify | yes |
| `admission.py` | Tickets: issue, get, consume | yes (`purge_expired`, `verify` unused) |
| `scheduling.py` | Rounds, pools, members, aggregation queue | yes |
| `submission.py` | Uploads and idempotent submissions | yes (`purge_expired_uploads`, `finalize_upload` unused) |
| `verification.py` | One verdict per submission | yes |
| `publication.py` | Append-only round records with a JSONL mirror | yes |
| `records.py` | Canonical JSON, digests, Merkle trees, round records, signatures | yes |
| `audit.py` | Read views: records, checkpoint, inclusion proof, chain check | yes (`/api/audit/*`) |
| `nodes.py` | Node registry | yes (`rotate` unused) |
| `receipts.py` | Client public keys and signed step receipts | yes |
| `objects.py` | Presigned uploads; `LocalObjectStore` | yes |
| `leaderboard.py` | Ledger leaderboard and vote weights | yes |
| `proposals.py` | Proposals and weighted votes | yes |
| `adversarial.py` | `plausible_loss` | yes (`same_origin` unused) |
| `validation.py`, `fingerprints.py` | Sampled replay and activation fingerprints | no |
| `compression.py` | 1-bit sign codec (`NGD1` / `NGD2`) | no (an `ngd1` upload gets a 400) |

## Scripts and tools

| Path | Purpose |
|---|---|
| `scripts/check.py` | Runs the CI checks locally: compile, secret literals, YAML, shellcheck, and in the full tier pip-audit, compose config, hadolint, trivy. Used by `Makefile` and `check.cmd`. |
| `tools/eval_service.py` | Evaluation sidecar on `127.0.0.1:7400`, the target of `CROWDGPT_EVAL_URL`. |
| `tools/eval_local.py` | Evaluates a checkpoint on a pinned manifest. Checkpoint mode needs the client repository next to this one. |
| `tools/sparse_budget.py` | Benchmark of sparse against dense uploads at scale. Imports the whole server. |
| `deploy/crowdgpt-orchestrator.service` | systemd unit |
| `Dockerfile`, `docker-compose.yml` | Container image and compose file |
