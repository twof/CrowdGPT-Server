# Server package partition proposal (SD-001)

- **Status:** `proposed` (review contribution and follow-up roadmap for PR #108, `refactor/src-package`)
- **Grounding:** `stated` (motives stated by the author; technical analysis derived from `server.py` v3.4, `orchestrator/`, PR #108 commits `101088c..1e235c5`, and the client repository's refactoring rules `CD-007`–`CD-026`)
- **Related pages:**
  - [What the server is responsible for](server-responsibilities.md)
  - [Modules](../reference/modules.md)
  - [Orchestrator core](orchestrator-core.md)
  - [Known gaps](known-gaps.md)

## Motives

PR #108 makes `crowdgpt_server` an installable `src/` package and separates state from source
(`CROWDGPT_HOME`), but leaves `server.py` (11,684 lines, 73.1% of the package) intact. This
proposal is driven by six author-stated motives:

1. **A self-documenting, searchable, single-responsibility codebase.**
   - Self-documenting layout that reflects the architecture of the higher-level documentation.
   - Easy to search using **scope** (`training`, `auth`, `leaderboard`, …), **verbs** (`update`,
     `receive`, `validate`, `publish`, …), and landmark keywords.
   - Gives human contributors a clear mental and visual map of the main systems and responsibilities, so they
     can diagnose breakages and locate errors quickly.
   - Bounded by **one single responsibility per module file**.
2. **Stateless processes and sub-processes wherever possible.**
   - Enable future automated **blue-green deployments** as the update mechanism.
   - Enable future **horizontal scaling** by spawning processes according to load.
   - Limit **loss of ongoing work** on crashes.
   - Limit **undefined behavior** on crashes.
3. **Prevent split-brain issues from future human contributors and coding agents.**
   - Eliminate duplicate sources of truth (currently in-memory dicts + JSON files mirrored
     imperfectly into `orchestrator/` SQLite) and keep one canonical home per symbol and
     responsibility so neither humans nor agents edit or extend the wrong copy.
4. **Clarify how and where to split unmaintainable god-functions.**
   - Break functions that couple independent systems together (such as `process_decompressed_payload`,
     `apply_round_aggregation`, `_matchmake`, `_activate_pool`, `get_task`, and `round_watchdog`)
     into smaller, ideally **stateless, unit-testable, single-responsibility functions**.
5. **Anchor user and agent documentation to verbatim source-code lines.**
   - Higher-level explanations must be able to link directly to stable, verbatim code lines in
     small modules so coding agents can efficiently verify whether docs are still up to date.
   - Ground conceptual docs in the real messiness of implementation where needed.
   - Let contributors and curious readers understand what is at stake, how problems are solved, and
     *why* one approach was chosen over another—up to diagnosing failures and troubleshooting
     autonomously.
6. **Reliability that respects volunteers' and contributors' time (no broken releases).**
   - Everything must be **testable end-to-end** (`tests/test_e2e/`).
   - **Every step of the training pipeline must be monitorable with health metrics** — not just
     process liveness/readiness, but structured telemetry for task-distribution efficiency,
     per-task and per-hardware failure rates, lateness/lag metrics, refusal/drop reasons, and
     weight-level training-health metrics (delta norms, safeguard trips, staleness, EMA/momentum
     drift, loss anomalies).
   - **Separate independent processes into distinct servers** when their concerns are genuinely
     independent (for example **training vs. auth**, since clients can train anonymously).
   - Keep **reproducible tutorials** with runnable code / CLI commands (`docs/tutorials/`) and
     **written how-to guides** for higher-level operator procedures (`docs/how-to/`).

## Intents

This proposal is a **review and follow-up design contribution to PR #108**, not a competing rewrite.
In service of the motives above, its intents are:

1. **Preserve PR #108's tight scope.** Let PR #108 merge as Phase 0 (packaging + `CROWDGPT_HOME`)
   and stage the monolith split as 6 small follow-up PRs, avoiding a 500-file mega-PR like client
   PR #256.
2. **Adopt the client's refactoring rules where they fit.** Reuse `CD-007`–`CD-026` (one-job
   modules, qualified `module.name` imports, AST-verified acyclic imports, mirrored `tests/`,
   `tests/support/`, and `research/` isolation) while skipping client-only self-update constraints.
3. **Make the package safely importable and testable end-to-end.** Replace module-level
   initialization with `app/factory.py` and explicit startup/shutdown hooks so tests and tools can
   import modules directly, `tests/server_source.py` can be retired, and full E2E scenarios run
   against isolated state.
4. **Align module boundaries with real lock domains and future process splits.** Separate domains
   along the four lock clusters (`users_lock`, `shard_lock`, `pool_lock`,
   `weights_lock`/`_apply_lock`), enforce a firewall between signed audit records and mutable
   telemetry, and decouple independent concerns (`access/auth/` vs. `training/`, `transfer/uploads/`)
   so they can later run as separate servers.
5. **Define a clean unification path with `orchestrator/`.** Keep `orchestrator/`'s 17 active
   SQLite services intact during Phase 1 and assign each a 1-to-1 sub-domain owner for Phase 2 so
   split-brain is eliminated rather than duplicated.

## How PR #108 and SD-001 differ

### Proposed rollout phases (defined by this proposal)

*Note: `Phase 0`–`Phase 3` are not an existing upstream roadmap—they are a proposed staging sequence
introduced by this document to keep each step small, reviewable, and reversible:*

| Phase | Scope | Status |
|---|---|---|
| **Phase 0** | Packaging & state decoupling (`src/crowdgpt_server/`, `pyproject.toml`, `CROWDGPT_HOME`) | **PR #108 (in review)** |
| **Phase 1** | In-process monolith split into 2-level domains, URL-mirrored `app/endpoints/`, stateless helpers, pipeline health/telemetry, mirrored tests (6 staged PRs; `orchestrator/` kept intact) | **Proposed by SD-001** |
| **Phase 2** | Absorb `orchestrator/`'s 17 SQLite services 1-to-1 into owning sub-domains, retire `core/durable_adapter.py`, eliminate split-brain, anchor docs to verbatim source lines | **Proposed follow-up** |
| **Phase 3** | Extract genuinely independent processes (`auth`, `uploads`) into standalone servers, enabling automated blue-green deployments and horizontal scaling | **Long-term target** |

### Evolution from `main` through independent services

```mermaid
flowchart LR
    M["main<br/>Root scripts"]
    P0["Phase 0 · PR #108<br/>src/ package"]
    P1["Phase 1 · SD-001<br/>8 bounded areas"]
    P2["Phase 2<br/>Unify orchestrator/"]
    P3["Phase 3<br/>Standalone servers"]

    M -->|"packaging"| P0 -->|"6 split PRs"| P1 -->|"end split-brain"| P2 -->|"auth / uploads"| P3
```

### Spatial contrast: PR #108 → SD-001

![Spatial codebase footprint contrast: PR #108 flat monolith to SD-001 bounded areas](assets/pr108-vs-sd001-spatial.svg)

*Proportional to actual lines of code (15,985 L). Left: PR #108's flat layout with `server.py`'s
44 scattered blocks and 4 overlapping lock spans (`users_lock`, `shard_lock`, `pool_lock`,
`weights_lock`). Center: solid ribbons show splits out of `server.py`; dashed ribbons show `git mv`
relocations. Right: SD-001's 8 bounded areas plus `orchestrator/` (17 active) and `research/` (3
unwired).*

<details>
<summary>Mermaid fallback</summary>

```mermaid
flowchart LR
    subgraph BEFORE["PR #108 (Flat · 73% in one file)"]
        direction TB
        SV["server.py<br/>11,684 L (73%)"]
        LOOSE["11 loose files<br/>1,986 L (12%)"]
        ORCH1["orchestrator/<br/>20 files (15%)"]
        T1["tests/<br/>flat + AST hack"]
    end

    subgraph AFTER["SD-001 (8 bounded areas + orchestrator/ + research/)"]
        direction TB
        APP["app/ + endpoints/<br/>64 URL-mirrored files"]
        ACC["access/<br/>auth · admission · leaderboard"]
        DS["dataset/<br/>discovery · lifecycle · scheduler"]
        TX["transfer/<br/>codecs · uploads"]
        TR["training/<br/>pools · tasks · validation · coord"]
        MOD["model/<br/>spec · store · aggregation"]
        OBS["observability/<br/>audit · telemetry (health, metrics)"]
        CORE["core/<br/>8 flat foundations"]
        ORCH2["orchestrator/<br/>17 active"]
        RES["research/<br/>3 unwired"]
        T2["tests/<br/>mirrored + E2E + DAG check"]
    end

    SV --> APP
    SV --> ACC
    SV --> DS
    SV --> TX
    SV --> TR
    SV --> MOD
    SV --> OBS
    SV --> CORE

    LOOSE -. "git mv" .-> CORE
    LOOSE -. "git mv" .-> ACC
    LOOSE -. "git mv" .-> TX
    LOOSE -. "git mv" .-> TR
    LOOSE -. "git mv" .-> MOD
    LOOSE -. "git mv" .-> OBS

    ORCH1 --> ORCH2
    ORCH1 -. "3 unwired" .-> RES
    T1 ==> T2
```

</details>

### Side-by-side summary

| Dimension | PR #108 (`refactor/src-package`) | Proposal SD-001 |
|---|---|---|
| **Role in roadmap** | **Phase 0:** installable package & state root (`CROWDGPT_HOME`) | **Phases 1–2:** monolith decomposition, stateless helpers, split-brain removal (enabling Phase 3 independent servers & blue-green deploys) |
| **Package layout** | Flat inside `src/crowdgpt_server/`: `server.py` + 11 loose files + `orchestrator/` | 2-level tree across 8 searchable areas (`core`, `access`, `dataset`, `model`, `transfer`, `training`, `observability`, `app`) + `orchestrator/` + `research/` |
| **`server.py` & god-functions** | 11,684 lines (73.1% of package); multi-hundred-line functions coupling I/O, state, and logic | Thin entry shim; god-functions decomposed into stateless unit-testable functions + thin stateful coordinators |
| **Import-time behavior** | Opens SQLite, creates dirs/keys, starts daemon threads on import | Zero side effects on import; explicit `app/factory.py` + `app/lifecycle.py` |
| **Lock & process boundaries** | `users_lock` (27 fns), `shard_lock` (26), `pool_lock` (26), `weights`/`_apply` (6) all live inside `server.py` | Each lock maps to a sub-domain; `access/auth/` decoupled from `training/` (anonymous training stays independent) |
| **HTTP API & pipeline health** | All 68 routes inline in `server.py`; bare `/health` + ad-hoc global stat dicts (`_POOL_TIMES`, `_REFUSED`, `global_stats`) | URL-mirrored `app/endpoints/` (64 files) + structured pipeline telemetry & training-health probes in `observability/telemetry/{health,metrics}.py` |
| **`orchestrator/`** | Moved intact with 3 unwired modules mixed in | 17 active modules kept intact in Phase 1 (mapped 1-to-1 for Phase 2); 3 unwired modules moved to `research/` |
| **Test suite & docs** | Flat `tests/test_*.py` + `tests/server_source.py` AST reader; docs cannot link to stable line numbers | Mirrored `tests/test_server/<area>/<subarea>/`, `tests/support/`, `tests/test_e2e/`, `tests/test_package.py`, and stable verbatim code links in `docs/` |
| **Packaging metadata** | `pyproject.toml` points version, CLI script, and HTML package-data at flat `crowdgpt_server` | Updates 3 `pyproject.toml` pointers to `core.config`, `app.cli`, and `access.auth` |

## Decision

Partition `src/crowdgpt_server/` into a **two-level package hierarchy**
(`crowdgpt_server/<area>/<subarea>/<module>.py`, flat inside `core/`) enforcing six structural
rules:

1. **Eight runtime areas named with clear landmark scopes** under `src/crowdgpt_server/`: `core/`,
   `access/`, `dataset/`, `model/`, `transfer/`, `training/`, `observability/`, and `app/`.
2. **One sub-domain level in domain areas (`<area>/<subarea>/<module>.py`), and strict URL-path
   mirroring inside `app/endpoints/`.** Domain areas use at most 2 levels
   (`access/{auth,admission,leaderboard}`, `transfer/{codecs,uploads}`,
   `training/{pools,tasks,validation,coordinator}`, `model/{store,aggregation}`,
   `observability/{audit,telemetry}`; `core/` and `dataset/` stay flat until they need sub-areas).
   Do **not** add a third level globally in domain areas; deepen a single domain folder only if it
   crosses ~10–12 modules or grows an open-ended plugin family of 3+ interchangeable
   implementations. Inside `app/endpoints/`, directory depth follows the HTTP URL path 1-to-1
   (see [URL-mirrored HTTP endpoints layout](#url-mirrored-http-endpoints-layout-appendpoints)).
3. **Stateless-first functions with verb-clear names.** Separate pure decision/transform functions
   (`receive_*`, `validate_*`, `select_*`, `compute_*`, `update_*`, `publish_*`) from thin stateful
   wrappers that acquire locks or write to disk/SQLite, minimizing in-process state and crash
   blast radius.
4. **Keep `orchestrator/` intact in Phase 1** as the HTTP-free SQLite subpackage, then absorb its
   active services 1-to-1 into their matching sub-domains in Phase 2 to end split-brain permanently.
5. **Isolate tested-but-unwired modules in `research/`** (`compression.py`, `validation.py`,
   `fingerprints.py`), matching the client's `CD-017` convention.
6. **Enforce five invariants in `tests/test_package.py`:**
   - Every folder under `src/crowdgpt_server/` has an `__init__.py`; `crowdgpt_server/__init__.py`
     stays empty and `SERVER_VERSION` lives in one place (`core/config.py`).
   - Top-level internal imports form a DAG — verified by an `ast` topological sort (`CD-023`).
   - Callers write `module.name` rather than `from module import name` at top level (`CD-007`), so
     monkeypatching reaches every caller.
   - Importing package modules (including `app.factory`) has **zero side effects**.
   - Every registered FastAPI route's URL path matches its defining module path under
     `app/endpoints/` 1-to-1 (preventing route/file drift).

## Target layout

### Package tree (`src/crowdgpt_server/`)

```text
src/crowdgpt_server/
├── __init__.py                        # empty (no eager server import)
├── server.py                          # thin entry shim (optional legacy target)
│
├── core/                              # Shared foundations (flat)
│   ├── paths.py                       # CROWDGPT_HOME / STATE_DIR
│   ├── envvars.py                     # _env_int, _env_float, clamped readers
│   ├── config.py                      # SERVER_VERSION, FL/ROUND/HARDEN/AGG settings
│   ├── logging.py                     # redacted logger + server.log setup (attached in cli)
│   ├── memory.py                      # RSS, malloc_trim, page cache, disk floor guards
│   ├── locks.py                       # lock declarations & documented lock hierarchy
│   ├── state.py                       # runtime containers (db, pools, round_state, stats)
│   └── durable_adapter.py             # _open_orchestrator, _persist_*, _restore_*
│
├── access/                            # Concerns currently fused under users_lock
│   ├── auth/                          # Independent seam: candidate for separate auth server
│   │   ├── client_ip.py               # trusted proxies, get_client_ip, /24 subnet helpers
│   │   ├── client_key.py              # get_client_key, multi-device identity (anonymous ok)
│   │   ├── users.py                   # users.json identity slice, PBKDF2
│   │   ├── sessions.py                # Bearer sessions, login/logout, auth rate limits
│   │   ├── password_recovery.py       # SMTP mailer + recovery page
│   │   └── password_recovery.html
│   ├── admission/
│   │   ├── bans.py                    # user/key/subnet bans, byzantine flags, auto-ban
│   │   ├── gates.py                   # min client version, sparse/engram codec gates
│   │   └── quotas.py                  # submission quotas, token bounds, admission checks
│   └── leaderboard/
│       ├── credits.py                 # daily counters, token/step credit, trust score, rank
│       └── rankings.py                # reported vs verified leaderboards, proposal vote weights
│
├── dataset/                           # First-class dataset resource & epoch lifecycle (own lock)
│   ├── discovery.py                   # stateless HF / local / fallback chunk index discovery
│   ├── lifecycle.py                   # init, dataset_info.json save/load, growing-dataset splicing, refresh, crash recovery, reset
│   └── scheduler.py                   # shuffled per-epoch permutation & chunk pointer advancement
│
├── transfer/                          # Everything crossing the wire (codecs & delta uploads)
│   ├── codecs/                        # Pure stateless math — zero locks
│   │   ├── dense.py                   # bf16 / fp16 / fp8 chunk encode & decode
│   │   ├── sparse.py                  # SPK1 container, _dense_delta_to_spk1
│   │   ├── engram.py                  # q4 engram decode & apply
│   │   └── krum_stream.py             # band readers, streaming distances & scatter-add
│   └── uploads/                       # Independent seam: candidate for S3/R2 offload
│       ├── state.py                   # pending_uploads, slots, per-sender caps, expiry
│       ├── receive.py                 # _init_upload, chunk writes, presigned /fl/object PUT
│       └── finalize.py                # ownership checks, sync & async finalize worker
│
├── training/                          # Pool -> Task -> Validate -> Coordinate pipeline
│   ├── pools/                         # Shares pool_lock
│   │   ├── gpu_class.py               # GPU tiers, architectures, forced fp32 rules
│   │   ├── policy.py                  # moved from pool_policy.py
│   │   ├── power_users.py             # solo eligibility, solo start, delta merge helpers
│   │   ├── matchmaking.py             # _hw_signature, _pools_compatible, _matchmake
│   │   └── lifecycle.py               # heartbeats, release, rescue seats, _pool_cleanup_tick
│   ├── tasks/                         # Canonical task definition, contract sizing, tickets, payload & E2E trace
│   │   ├── schema.py                  # typed Task (UUID-ready), WorkUnit (data lineage), ExecutionContract, TaskTrace
│   │   ├── contract.py                # stateless step-cap, precision, optimizer, LR & warmup sizing
│   │   ├── tickets.py                 # signed admission tickets (_issue_ticket, _ticket_info)
│   │   ├── payload.py                 # _build_task_payload wire JSON assembly for /fl/task
│   │   └── trace.py                   # end-to-end task lifecycle trace (create -> dispatch -> arrival/lateness -> cross-check -> merge)
│   ├── validation/
│   │   ├── submission.py              # Stage 1: per-delta validation (decomposed pure checks)
│   │   ├── cross_check.py             # Stage 2: _run_pool_cross_check, gate dispatch
│   │   └── solo_check.py              # moved from solo_check.py (objective margin, MOSAIC)
│   └── coordinator/                   # Event-driven step & 3h round orchestration
│       ├── agg_queue.py               # _complete_pool_sync/async, _drain_online_agg_queue
│       └── round_watchdog.py          # 3h round boundary, force_round_end, periodic triggers
│
├── model/                             # Spec, versioned storage, and live updates
│   ├── spec.py                        # MODEL_PRESETS (v1.6/v1.7), _v17_param_layout, LORA_CONFIG
│   ├── store/
│   │   ├── weights.py                 # init, load/save checkpoints, emergency_save weights
│   │   ├── snapshots.py               # disk-backed bf16 snapshot ring & task weight streaming
│   │   └── hf_sync.py                 # HF weight upload, revision ring, startup sync, restore
│   └── aggregation/
│       ├── outer_step.py              # moved from outer_step.py + outer grad buffer & banded apply
│       ├── ema.py                     # disk-backed weight EMA streaming & promotion
│       ├── update.py                  # apply_round_aggregation & anti-halving norm safeguard
│       ├── anchor_step.py             # moved from anchor_step.py
│       ├── anchor_runtime.py          # moved from anchor_runtime.py
│       └── loss_ratchet.py            # candidate staging, evaluator query, rollback
│
├── observability/                     # Hard boundary between signed audit & mutable telemetry
│   ├── audit/
│   │   ├── round_records.py           # _model_digest, _round_roots, signed round records
│   │   └── nutrition.py               # nutrition.json & eval summary export
│   └── telemetry/
│       ├── health.py                  # Monitorable liveness, subsystem readiness & weight/training-health probes
│       ├── metrics.py                 # Per-stage pipeline metrics (task distribution, per-task/HW failures, lateness, norms)
│       ├── public_log.py              # moved from public_log.py
│       ├── status.py                  # status.json, leaderboard.json, HF status push
│       └── geo.py                     # GeoIP backend, user_countries persistence, /api/geo
│
├── app/                               # FastAPI adapters & process lifecycle
│   ├── factory.py                     # create_app() — eliminates import-time side effects
│   ├── middleware.py                  # CORS, control-plane bytes, refusal ledger, geo stamp
│   ├── admin_auth.py                  # admin secret extraction & constant-time check
│   ├── background.py                  # cleanup_loop, status/HF/dataset daemon threads
│   ├── lifecycle.py                   # startup(), shutdown(), emergency_save orchestration
│   ├── cli.py                         # main() (`crowdgpt-server` console script)
│   └── endpoints/                     # 1-to-1 URL-mirrored endpoints (64 files for 68 routes)
│       ├── registry.py                # registers all endpoint routers (or sub-trees like auth/)
│       ├── health.py                  # GET /health
│       ├── audit.py                   # GET /audit (HTML page; fetches /api/audit/*)
│       ├── fl/                        # /fl/* Federated Learning protocol (10 routes -> 10 files)
│       │   ├── heartbeat.py           # GET /fl/heartbeat
│       │   ├── round_status.py        # GET /fl/round_status
│       │   ├── object.py              # PUT /fl/object/{key:path}
│       │   ├── task/                  # slug has children -> directory
│       │   │   ├── task.py            # GET /fl/task
│       │   │   └── release.py         # POST /fl/task/release
│       │   └── submit/                # slug has children -> directory
│       │       ├── submit.py          # POST /fl/submit
│       │       ├── init.py            # POST /fl/submit/init
│       │       ├── chunk.py           # POST /fl/submit/chunk
│       │       ├── finalize.py        # POST /fl/submit/finalize
│       │       └── status.py          # GET /fl/submit/status
│       ├── auth/                      # /auth/* (7 routes -> 6 files; standalone ASGI seam)
│       │   ├── register.py            # POST /auth/register
│       │   ├── login.py               # POST /auth/login
│       │   ├── me.py                  # GET /auth/me
│       │   ├── logout.py              # POST /auth/logout
│       │   ├── forgot_password.py     # POST /auth/forgot-password
│       │   └── reset_password.py      # GET, POST /auth/reset-password
│       └── api/                       # /api/* (49 routes -> 46 files, exact URL mirror)
│           ├── stats.py               # GET /api/stats
│           ├── geo.py                 # GET /api/geo
│           ├── public_log.py          # GET /api/public_log
│           ├── loss_history.py        # GET /api/loss_history
│           ├── model_info.py          # GET /api/model_info
│           ├── checkpoint.py          # GET /api/checkpoint
│           ├── checkpoints.py         # GET /api/checkpoints (admin-gated)
│           ├── chunk_state.py         # GET /api/chunk_state (admin-gated)
│           ├── engram_checkpoint.py   # GET /api/engram_checkpoint
│           ├── node.py                # GET /api/node
│           ├── nodes.py               # GET /api/nodes
│           ├── audit/                 # GET /api/audit/{rounds,checkpoint,proof,chain}
│           │   ├── rounds.py
│           │   ├── checkpoint.py
│           │   ├── proof.py
│           │   └── chain.py
│           ├── leaderboard/           # /api/leaderboard/* (slug has children -> directory)
│           │   ├── leaderboard.py     # GET /api/leaderboard
│           │   ├── verified.py        # GET /api/leaderboard/verified
│           │   ├── reported.py        # GET /api/leaderboard/reported
│           │   └── daily.py           # GET /api/leaderboard/daily
│           ├── proposals/             # /api/proposals/* (slug has children -> directory)
│           │   ├── proposals.py       # GET, POST /api/proposals
│           │   └── vote.py            # POST /api/proposals/{proposal_id}/vote
│           └── admin/                 # /api/admin/* (27 routes -> 25 files, one per endpoint)
│               ├── ban_ip.py          # POST /api/admin/ban_ip
│               ├── ban_user.py        # POST /api/admin/ban_user
│               ├── bans.py            # GET /api/admin/bans
│               ├── candidate.py       # GET /api/admin/candidate/{part}
│               ├── clear_byzantine_flags.py
│               ├── clear_subnet_bans.py
│               ├── clients.py
│               ├── disk.py
│               ├── dissolve_pool.py
│               ├── force_round_end.py # POST, DELETE /api/admin/force_round_end
│               ├── force_update.py    # GET, POST /api/admin/force_update
│               ├── geo_debug.py
│               ├── loss_ratchet.py    # GET, POST /api/admin/loss_ratchet
│               ├── password_reset.py  # GET, POST /api/admin/password_reset
│               ├── power_user.py
│               ├── power_users.py
│               ├── promote_ema.py
│               ├── push_hf.py
│               ├── reload.py
│               ├── reset.py
│               ├── reset_run.py
│               ├── restore_from_hf.py
│               ├── set_user_stats.py
│               ├── test_country.py
│               └── unban_user.py
│
├── orchestrator/                      # Kept intact in Phase 1 (HTTP-free SQLite ledger/services)
│   └── ... (17 active modules)
│
└── research/                          # Tested, unwired modules (mirrors client CD-017)
    ├── compression.py                 # NGD1/NGD2 1-bit codec (from orchestrator/)
    ├── validation.py                  # sampled replay (from orchestrator/)
    └── fingerprints.py                # activation fingerprints (from orchestrator/)
```

### URL-mirrored HTTP endpoints layout (`app/endpoints/`)

Every HTTP endpoint maps deterministically from its URL path to a single thin module file under
`src/crowdgpt_server/app/endpoints/` (avoiding any `api/api/` stutter for `/api/*` routes while
covering JSON APIs, binary `/fl/*` Federated Learning streams, HTML pages like `/audit`, and
`/health`):

1. **Leaf path:** `/<a/b/c>` → `app/endpoints/a/b/c.py` (hyphens normalized to underscores:
   `/auth/forgot-password` → `app/endpoints/auth/forgot_password.py`).
2. **Slug with sub-paths:** when a path also has children, that slug becomes a directory and the
   parent endpoint lives at `<slug>/<slug>.py` — e.g. `/fl/task` → `app/endpoints/fl/task/task.py`
   beside `/fl/task/release` → `app/endpoints/fl/task/release.py` (same for
   `fl/submit/submit.py`, `api/leaderboard/leaderboard.py`, and `api/proposals/proposals.py`).
3. **Path parameters:** dynamic segments like `{key:path}`, `{part}`, or `{proposal_id}` do not
   create folders; the endpoint lives at its static segment (`fl/object.py`, `api/admin/candidate.py`,
   `api/proposals/vote.py`).
4. **Multiple HTTP verbs on the same URL:** share that URL's single file (e.g. `GET` and `POST` on
   `/auth/reset-password` both live in `app/endpoints/auth/reset_password.py`).
5. **Thin adapters only:** each endpoint module exports a FastAPI `router` (registered via
   `app/endpoints/registry.py`), parses HTTP inputs/auth, delegates to the domain package, and maps
   outcomes to HTTP responses—no locks or business logic inside `app/endpoints/`.

### End-to-end task traceability (`training/tasks/`)

Because a task is the single unit of training work, `training/tasks/` owns its full traceable
lifecycle—designed to carry a dedicated **task UUID** (replacing the current composite
`round_<r>_<pool_id>` string once client/protocol compatibility allows, while preserving wire
compatibility in Phase 1):

1. **Creation:** task UUID, creation timestamp, round number, and base model step / weight digest.
2. **Data lineage:** dataset repository/version, epoch, chunk index, sub-chunk position, and seed.
3. **Dispatch:** pool ID, dispatched clients (including evictions, releases, and rescue seats),
   execution contract (steps, precision, optimizer, LR, warmup, deadline), and signed tickets.
4. **Computation & arrival:** per-client submissions (checksum, tokens, steps, hardware tier) and
   **lateness metrics** (arrival time relative to activation and deadline).
5. **Validation & cross-check:** Stage 1 per-delta check results and Stage 2 cross-check verdicts
   (pairwise distances/cosines or objective loss regression, survivors vs. rejected).
6. **Merge outcome:** final validation status and whether (and at which `global_step`) the task's
   deltas were merged into the global model, reverted by a safeguard, or dropped at round end.

`training/tasks/trace.py` records these transitions cleanly and emits structured events to
`observability/telemetry/metrics.py` (for failure-rate, efficiency, and lateness analysis) and
`observability/audit/round_records.py`.

### Splitting god-functions into stateless, unit-testable units

Move each function cleanly into its owning module first (keeping PRs reviewable), then split the
six largest god-functions along their pure-computation vs. state-mutation seams:

| Current god-function (`server.py`) | Coupled concerns today | Stateless unit-testable functions | Thin stateful coordinator |
|---|---|---|---|
| `process_decompressed_payload` (~530 L) | Header parse, ticket/receipt check, quota, dense→sparse codec, NaN/norm/loss/timing checks, disk write, user credit, pool commit | `parse_delta_header`, `check_delta_bounds` (norm, NaN, loss, min time, claim clamp), `convert_dense_to_sparse` | `training/validation/submission.py`: orchestrate checks → store delta → call `access/leaderboard/credits.py` + `training/pools/lifecycle.py` |
| `apply_round_aggregation` (~385 L) | Pool weighting, staleness damping, delta re-check, banded Nesterov step, engram SGD, norm-ratio rollback, EMA, snapshot republish, stats update | `compute_pool_weights` (staleness + token weighting), `evaluate_norm_safeguard` (accept vs revert decision) | `model/aggregation/update.py`: acquire `_apply_lock`/`weights_lock` → apply deltas → update EMA → republish snapshot |
| `_matchmake` (~195 L) | Hardware signature, compatibility matching, same-actor/subnet rule, rescue-seat check, pool creation, power-user solo, persistence | `build_hw_signature`, `pools_compatible`, `select_matching_pool`, `rescue_seat_fits` | `training/pools/matchmaking.py`: mutate `pools`/`client_pool_map` under `pool_lock` and mirror to store |
| `_activate_pool` (~85 L) | Step-cap calculation (VRAM, throughput, round time remaining), precision/optimizer/LR selection, chunk pop, task creation, ticket issuance | `training/tasks/contract.py` (`compute_execution_contract`: steps, precision, optimizer, LR, warmup, deadline) + `training/tasks/schema.py` | `training/pools/lifecycle.py`: pop chunk from `dataset/scheduler.py`, build `Task`, issue ticket via `training/tasks/tickets.py`, persist activation |
| `get_task` (~140 L) | Auth/IP resolution, ban/version/codec/disk gates, matchmaking, task payload assembly, weight streaming | `check_task_admission` (pure verdict from gates + quotas), `format_task_headers` | `app/endpoints/fl/task/task.py`: HTTP parse → admission → matchmaking → stream snapshot |
| `round_watchdog` (~155 L) | Round-end condition, pool closure/drain, checkpoint/loss-ratchet trigger, HF upload trigger, round record signing, cooldown | `should_close_round`, `should_periodic_hf_upload` | `training/coordinator/round_watchdog.py`: coordinate round transition, `observability/audit/round_records.py`, and `model/store/hf_sync.py` |

### Phase 2 alignment with `orchestrator/`

Once the structural split is merged and stable, `core/durable_adapter.py` is retired by unifying
each active `orchestrator/` service directly with its owning sub-domain—eliminating in-memory vs.
SQLite split-brain and making crash recovery deterministic:

| Existing `orchestrator/` module(s) | Phase 2 sub-domain owner |
|---|---|
| `state.py`, `domain.py`, `service.py` | `core/` |
| `leaderboard.py`, `proposals.py` | `access/leaderboard/` |
| `submission.py`, `objects.py` | `transfer/uploads/` |
| `scheduling.py` | `training/pools/` |
| `admission.py` | `training/tasks/` |
| `verification.py`, `receipts.py`, `adversarial.py` | `training/validation/` |
| `identity.py`, `records.py`, `publication.py`, `audit.py`, `nodes.py` | `observability/audit/` |

### Mirrored `tests/` tree

Following the client's `CD-024`–`CD-026` rules (tests mirror the package; tests never import other
tests; shared helpers live in `tests/support/`) plus full E2E coverage:

```text
tests/
├── support/                           # shared loaders, temp state dirs, fakes (replaces tests/server_source.py)
├── test_package.py                    # AST cycle check, __init__.py check, single version, no-import-side-effects
├── test_server/
│   ├── core/
│   ├── access/{auth,admission,leaderboard}/
│   ├── dataset/
│   ├── transfer/{codecs,uploads}/
│   ├── training/{pools,tasks,validation,coordinator}/
│   ├── model/{store,aggregation}/
│   ├── observability/{audit,telemetry}/
│   └── app/endpoints/                 # mirrors app/endpoints/<url-path> for endpoint contract tests
├── test_orchestrator/
├── test_research/
└── test_e2e/                          # full flows: auth, anonymous training, pool -> upload -> cross-check -> agg -> crash/restart, healthchecks
```

## Associated changes

### Recommended inside PR #108 (before merge)

None of the SD-001 split needs to block PR #108. Only two small deployment safeguards from reviewing
PR #108 belong in #108 itself:

- Set `CROWDGPT_HOME=/app` in `Dockerfile` and `CROWDGPT_HOME=/opt/crowdgpt` in
  `deploy/crowdgpt-orchestrator.service` so launching from another working directory cannot silently
  start a fresh identity and model.
- Optionally keep a 3-line root `server.py` calling `crowdgpt_server.server.main()` so hosts
  upgraded via `rsync` without replacing the systemd unit cannot silently run stale code (and note
  `--no-build-isolation` for offline `pip install`).

### Follow-up changes across SD-001 (PRs 1–6 on top of #108)

Each PR puts pure file relocations in a dedicated `git mv` commit (matching PR #108's `8cde479`) so
`git log --follow` survives across the split.

| PR | Codebase changes (`src/crowdgpt_server/`) | Packaging, locks, healthchecks & tests |
|---|---|---|
| **PR 1 · Guardrails, factory & health** | `git mv paths.py core/paths.py`; extract `core/{envvars,config,logging,memory,locks,state,durable_adapter}.py`, `model/spec.py`, `observability/telemetry/{health,metrics}.py`, `app/{factory,lifecycle,cli}.py`, `app/endpoints/health.py`. Move import-time DB open, dir creation, and thread starts into explicit startup. | Add `tests/test_package.py` (AST cycle check + `__init__.py` + no-import-side-effects + URL-to-file route check) and `tests/support/`. Establish monitorable pipeline health & metrics hooks in `observability/telemetry/{health,metrics}.py`. Update `pyproject.toml`: `version.attr` → `crowdgpt_server.core.config.SERVER_VERSION`, script → `crowdgpt_server.app.cli:main`. |
| **PR 2 · Zero-lock codecs & dataset** | `git mv krum_stream.py transfer/codecs/krum_stream.py`; extract `transfer/codecs/{dense,sparse,engram}.py` from `QUANTIZATION`; extract `dataset/{discovery,lifecycle,scheduler}.py`. | Give `dataset_info` / `data_position` their own lock (first cut out of `shard_lock`). Add unit tests under `tests/test_server/transfer/codecs/` and `tests/test_server/dataset/`. |
| **PR 3 · Access (`auth`, `admission`, `leaderboard`) & observability** | `git mv password_recovery.{py,html} access/auth/`; `git mv public_log.py observability/telemetry/`; extract `access/{auth,admission,leaderboard}/` and `observability/{audit,telemetry}/`. | Update `pyproject.toml` `package-data` for `password_recovery.html` (`crowdgpt_server.access.auth` or `**/*.html`). Split `users_db` concerns under `users_lock` so `auth` has zero dependency on `training/`. Separate signed `audit/` from mutable `telemetry/`. |
| **PR 4 · Training pipeline & uploads** | `git mv pool_policy.py training/pools/policy.py`; `git mv solo_check.py training/validation/solo_check.py`; extract `training/{pools,tasks,validation,coordinator}/` and `transfer/uploads/{state,receive,finalize}.py`. Introduce typed `training/tasks/schema.py` and decompose pure steps out of `process_decompressed_payload`, `_matchmake`, and `_activate_pool`. | Wire `lifecycle.py` → `agg_queue.py` via callback (or one documented function-local import) so `test_package.py` stays acyclic. Mirror unit tests under `tests/test_server/training/` and `transfer/uploads/`. |
| **PR 5 · Model store, aggregation & URL-mirrored HTTP endpoints** | `git mv outer_step.py anchor_step.py anchor_runtime.py model/aggregation/`; extract `model/store/{weights,snapshots,hf_sync}.py`, `model/aggregation/{ema,update,loss_ratchet}.py`, `app/{middleware,admin_auth,background}.py`, and all 64 endpoint modules under `app/endpoints/` + `app/endpoints/registry.py`. Decompose pure weighting/safeguard steps out of `apply_round_aggregation`. | Decouple `snapshots.py` from `shard_lock`. Enforce 1-to-1 URL-to-file mapping in `tests/test_package.py`. Keep `app/endpoints/auth/` mountable as an independent ASGI sub-tree. |
| **PR 6 · Cleanup, E2E, unwired isolation & doc links** | `git mv orchestrator/{compression,validation,fingerprints}.py research/`; remove temporary `server.<name>` forwarding re-exports (`CD-014`). | Delete `tests/server_source.py`. Finish mirroring tests into `tests/test_server/`, `tests/test_orchestrator/`, `tests/test_research/`, and expand `tests/test_e2e/`. Update `docs/explanations/*` and `docs/reference/*` to link verbatim to stable module line ranges; keep `docs/tutorials/` and `docs/how-to/` runnable end-to-end. |

### Existing files relocated from PR #108

| PR #108 path (`src/crowdgpt_server/`) | SD-001 path (`src/crowdgpt_server/`) |
|---|---|
| `paths.py` | `core/paths.py` |
| `password_recovery.py`, `password_recovery.html` | `access/auth/password_recovery.{py,html}` |
| `krum_stream.py` | `transfer/codecs/krum_stream.py` |
| `pool_policy.py` | `training/pools/policy.py` |
| `solo_check.py` | `training/validation/solo_check.py` |
| `outer_step.py`, `anchor_step.py`, `anchor_runtime.py` | `model/aggregation/{outer_step,anchor_step,anchor_runtime}.py` |
| `public_log.py` | `observability/telemetry/public_log.py` |
| `orchestrator/{compression,validation,fingerprints}.py` | `research/{compression,validation,fingerprints}.py` |

## Why

- **Matches the mental map and search landmarks.** Scopes (`training`, `auth`, `leaderboard`,
  `uploads`, `dataset`, `audit`, `telemetry`) and verbs (`receive`, `finalize`, `update`,
  `validate`, `publish`) map directly onto folders, files, and the Diátaxis documentation.
- **Matches lock boundaries instead of fighting them.** `users_lock` maps to `access/`, `pool_lock`
  to `training/pools/`, `weights_lock`/`_apply_lock` to `model/`, and `shard_lock` decomposes cleanly
  once `dataset/`, `model/store/snapshots.py`, and `training/coordinator/` own separate locks.
- **Builds the real runway for independent servers and blue-green deploys.** Decoupling
  `access/auth/` + `app/endpoints/auth/` from `training/` (since clients can train anonymously) and
  `transfer/uploads/` + `app/endpoints/fl/submit/` from validation prepares the exact seams needed
  to run them as independent, horizontally scalable processes without rewriting the training loop
  first.
- **Right-sized folders for verbatim documentation links.** Every folder holds 2–9 focused,
  single-responsibility modules, making file+line citations in `docs/` durable and easy for both
  humans and coding agents to verify.

## Alternatives considered

- **One-level hierarchy (`<area>/<module>.py`):** Keeps paths shorter, but crowds `model/` (10+
  modules), `training/` (11+ modules), and `app/` (13+ modules), and forces unrelated concerns like
  signed audit records and mutable GeoIP stats into one folder.
- **Three-level hierarchy (`<domain>/<area>/<subarea>/<module>.py`):** Rejected globally. At ~60
  modules it produces 1–2 file folders, lengthens `module.name` imports (`CD-007`), and adds
  `__init__.py` and test-path noise without new decoupling. Deepen a single folder only if it grows
  past ~10–12 modules or becomes an open-ended plugin family (e.g., `model/architectures/`,
  `training/validation/gates/`, `transfer/uploads/stores/`), or if a second packaged runtime (such
  as a standalone auth server or evaluation sidecar) lives in the repository.
- **Folding the split into PR #108 itself:** Rejected. Mixing packaging with an 11.7k-line code
  split repeats client PR #256's review burden (527 files, 108 commits) when the server has no
  volunteer self-updater forcing an all-at-once cutover.
- **Splitting into separate networked servers immediately (skipping in-process boundaries):**
  Deferred to Phase 3 rather than rejected. Today live fp32 weights are mutated in-process under
  `weights_lock`/`_apply_lock`, pools and upload commits share `pool_lock`, and SQLite is
  single-writer with in-memory bans. Establishing clean, stateless-first in-process boundaries and
  unifying durable state (Phases 1–2) is the safest path to running `auth`, `uploads`, and
  `training` as independent servers with blue-green deploys and horizontal scaling.
- **Rewriting `orchestrator/` persistence during the initial split:** Deferred to Phase 2. Changing
  persistence semantics while moving ~11.7k lines makes regressions hard to isolate.

## Consequences

- **One deliberate back-edge to manage cleanly:** `training/pools/lifecycle.py` (`_pool_cleanup_tick`)
  triggers pool completion in `training/coordinator/agg_queue.py`, while `agg_queue.py` updates pool
  state. Resolve this with an injected callback (preferred) or a single documented function-local
  import so `tests/test_package.py` stays strictly acyclic.
- **One double-touch on imports for the 11 loose modules:** PR #108 updated tests to import
  `crowdgpt_server.<module>`; SD-001 moves those 11 modules into sub-domains. Keeping temporary
  re-exports in `server.py` through PRs 1–5 and deleting them in PR 6 (`CD-014`) keeps every
  intermediate PR green.
- **Documentation maintenance rule shifts after PR 6:** Today `docs/README.md` advises citing
  functions rather than line numbers while `server.py` is being split. Once modules settle into
  small single-responsibility files, docs can switch to verbatim `file#L...` citations that agents
  and contributors can verify directly.
- **Deploy entry point unchanged:** `crowdgpt-server` continues to invoke `main()`, and
  `pyproject.toml` keeps `requirements.txt` as the single dependency source.

## Open questions

1. **Legacy root `server.py` shim:** Should the repository root keep a 3-line `server.py` calling
   `crowdgpt_server.server.main` (later `app.cli.main`) so operators upgrading via `rsync` without
   replacing systemd units never silently run stale code?
2. **Phase 2 source of truth:** After PR 6 lands, should `orchestrator/`'s SQLite services (or a
   shared external store to support multi-process blue-green / horizontal scaling) replace the
   in-memory dicts (`pools`, `users.json`, bans) as the single source of truth?
3. **First independent server extraction (Phase 3):** Should `access/auth/` (independent of
   anonymous training) or `transfer/uploads/` (bulk delta bytes) be extracted into its own server
   process first, and should `tools/eval_service.py` be packaged alongside it?
