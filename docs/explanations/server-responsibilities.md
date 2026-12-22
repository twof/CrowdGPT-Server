# What the server is responsible for

This page explains what the CrowdGPT coordinator does, how one process carries all of it, and how
the pieces connect from a volunteer's first request to a new model on Hugging Face. It describes
server version 3.4 (`SERVER_VERSION` in `src/crowdgpt_server/server.py`).

Related pages:

- To run a server and watch a pool form, follow the tutorial
  [Run a local server](../tutorials/run-a-local-server.md).
- For every route, variable and file, see [reference](../reference/).
- Each part of the process is explained in more depth in
  [Matchmaking and pools](matchmaking-and-pools.md),
  [Verification and aggregation](verification-and-aggregation.md),
  [Durability and the audit trail](durability-and-audit.md) and
  [Security model](security-model.md).
- Places where the code does not do what its names, comments or older docs say are listed in
  [Known gaps](known-gaps.md).

Code is cited by function name rather than line number, because `server.py` is about to be split.

## The job in one paragraph

Volunteers run the CrowdGPT client on their own GPUs. None of them can train the whole model alone,
and none of them is trusted. The server turns this into training:

- It pairs volunteers with compatible hardware into **pools**.
- It gives every member of a pool the **same task**: the same data chunk, seed, step count,
  precision, optimizer and learning rate.
- It collects the **weight deltas** they upload.
- It keeps a pool's deltas only when the members **agree with each other**.
- It applies the agreed deltas to the global model with an **outer optimizer step**.
- It publishes the new weights, a signed record of each round and public statistics.

Clients download those weights for their next task, and the loop continues.

## Responsibilities

| Responsibility | What it means here | Where it lives |
|---|---|---|
| Identity and accounts | Accounts, sessions and password recovery. It also derives a *client key* for every caller, logged in or anonymous. | `server.py` (AUTH, CLIENT IDENTITY), `password_recovery.py` |
| Admission | It decides who may get work: bans, minimum client version, codec gates, free disk, round timing. | `get_task` and the gates it calls |
| Matchmaking | It groups clients into pools whose hardware produces comparable deltas. | `_matchmake`, `_pools_compatible`, `pool_policy.py` |
| Task assignment | It turns a full pool into one task: data chunk, step count, precision, optimizer, signed ticket and weights. | `_activate_pool`, `_build_task_payload` |
| Dataset scheduling | It walks the training data in a shuffled order and gives one chunk to each pool. | DATASET STATE / CHUNK SCHEDULER sections |
| Upload intake | It receives deltas directly or in chunks, keeps upload slots bounded and can finish an upload asynchronously. | `/fl/submit*` routes, `_guarded_process` |
| Validation | It checks each delta on its own: ticket, quotas, format, NaN/Inf, norm, loss plausibility, training time. | `process_decompressed_payload` |
| Verification | It compares the members of a pool and keeps their deltas only when they agree. | `_run_pool_cross_check`, `_legacy_cross_check_cohort` |
| Aggregation | It applies verified pools to the global weights with a Nesterov outer step, with safeguards. | `apply_round_aggregation`, `outer_step.py`, `krum_stream.py` |
| Rounds | It closes a round on a 3-hour wall clock, advances the round number and runs round-end publication. | `round_watchdog` |
| Persistence | It writes checkpoints and accounts to files, and mirrors rounds, pools, tickets and submissions into SQLite so a restart resumes. | DURABLE STATE ADAPTER, `orchestrator/` |
| Publication | It uploads weights and statistics to Hugging Face, keeps a public event log, and signs a round record for the audit chain. | `upload_to_huggingface`, `public_log.py`, `_publish_round_record` |
| Operations | It provides admin routes to inspect, ban, reload, reset, force a round end and set a minimum client version. | ADMIN ROUTES |

The whole server is one Python process: one FastAPI application plus a few background threads. It
keeps the model in memory as two flat fp32 tensors. For the default model (v1.6) they hold about
658 M parameters and a 350 M-parameter engram table. An idle server uses about 4.5 GB of RSS.

## The process, from start to stop

There is one entrypoint, the `crowdgpt-server` command, which calls `main()` in `server.py`. Docker
and the systemd unit both run that command. Most of the work happens before `main()` runs,
because **importing `crowdgpt_server.server` already starts the server's machinery**:

```mermaid
flowchart TD
    A["crowdgpt-server<br/>(console script)"] --> B["import crowdgpt_server.server"]
    subgraph IMPORT["Import time: module-level code"]
        B --> B1["cap torch/BLAS threads, tune malloc"]
        B1 --> B2["resolve BASE_DIR (CROWDGPT_HOME or cwd)<br/>and STATE_DIR; create checkpoints/, data/, ..."]
        B2 --> B3["open SQLite, node key, object secret<br/>(_open_orchestrator)"]
        B3 --> B4["read config from env and literals"]
        B4 --> B5["start background threads:<br/>cleanup_loop, round_watchdog,<br/>hf_status_loop, status_writer_loop"]
        B5 --> B6["build FastAPI app, middlewares, routes"]
    end
    B6 --> C["main(): anchor wiring, server.log handler"]
    C --> D["uvicorn.run on 0.0.0.0:5006"]
    subgraph STARTUP["FastAPI startup hook"]
        D --> E1["load users.json, global_state.json,<br/>dataset state"]
        E1 --> E2["load model_latest.bin / engram_latest.bin<br/>(refuse to start if step > 0 and a load fails)"]
        E2 --> E3["restore open round, pools, tickets<br/>and the aggregation queue from SQLite"]
        E3 --> E4["wipe pending_uploads/, work_tmp/, snapshots/"]
        E4 --> E5["sync with Hugging Face<br/>(may upload before serving)"]
    end
    E5 --> F["serve requests"]
    F --> G["SIGTERM: shutdown hook<br/>emergency_save writes weights, users, state"]
```

Consequences of this layout:

- **Importing the module has side effects.** A test, a tool or a REPL that runs
  `from crowdgpt_server import server` opens the real SQLite database in the state directory,
  creates key files, and starts the background threads. This is the main obstacle to splitting
  `server.py`.
- **Logs written during import go to stdout only.** `server.log` is attached in `main()`.
- **Where state goes depends on the working directory** unless `CROWDGPT_HOME` is set. A server
  started in an empty directory starts a fresh model, a new node identity and an empty account
  list, and does not complain. See [State and files](../reference/state-and-files.md).
- **Startup can take a while.** If Hugging Face is behind the local step, `sync_huggingface_state`
  uploads the weights *before* the server answers its first request.
- **Shutdown writes about 3.9 GB** (fp32 weights and engram). It took about 5 s on an SSD in
  testing. The systemd unit and the compose file allow 30 s.

### Background threads

| Thread | Period | What it does |
|---|---|---|
| `cleanup_loop` | 60 s | Pool upkeep (dissolves stale forming pools, evicts silent members, completes overdue pools). Also expires uploads, bans, tickets and old delta files, warns on low disk, and trims memory. |
| `round_watchdog` | 30 s | Ends the round when 3 hours have passed or an admin asked. Also triggers periodic Hugging Face uploads. |
| `status_writer_loop` | 1 s check, 2 s minimum gap | Writes `status.json` and `leaderboard.json` when something changed. |
| `hf_status_loop` | 300 s, only with `HF_TOKEN` | Pushes status, leaderboard and public log files to Hugging Face. |
| `dataset_refresh_loop` | 1800 s, v1.7 only | Adds newly uploaded dataset chunks to the schedule. |
| one-shot threads | per event | Pool completion (cross-check and aggregation), async upload finalize, background Hugging Face upload, and replay of the aggregation queue after a restart. |

## End to end: one pool, from first poll to new weights

This is the normal path with the default configuration: pools of two, online aggregation, and
Hugging Face publishing enabled.

```mermaid
sequenceDiagram
    autonumber
    participant A as Client A
    participant B as Client B
    participant S as Server
    participant DB as SQLite + files
    participant HF as Hugging Face

    A->>S: GET /fl/task (hardware headers)
    S->>S: admission gates, then _matchmake
    S->>DB: create forming pool P
    S-->>A: 200 wait "Matching pool (1/2)"
    B->>S: GET /fl/task
    S->>S: B is compatible with P, P is full
    S->>S: _activate_pool: chunk, steps, precision, task
    S->>DB: pool P training, ticket for B
    S-->>B: task + ticket + weights (HF pointer or bf16 stream)
    A->>S: GET /fl/task (next poll)
    S-->>A: same task, slot 0
    A->>HF: download weights (if HF revision is recent enough)
    loop while training
        A->>S: GET /fl/heartbeat?taskId=...
        B->>S: GET /fl/heartbeat?taskId=...
    end
    A->>S: POST /fl/submit/init, /chunk x N, /finalize
    S->>S: validate delta (ticket, NaN, norm, loss, time)
    S->>DB: delta file + submission row
    B->>S: upload, same steps
    S->>S: all deltas in: pool completing
    S->>S: cross-check A vs B (norm ratio, cosine)
    S->>DB: verdicts, agg_queue row
    S->>S: apply_round_aggregation: outer Nesterov step
    S->>DB: global_step + 1 (checkpoint every 10 steps)
    Note over S,HF: periodic push when HF is 20+ steps behind,<br/>and at every round end
    S->>HF: model_bf16.safetensors, status, logs
    A->>S: GET /fl/task (new work, new pool)
```

Step by step:

1. **Admission.** `GET /fl/task` refuses with 403 for banned callers and 426 for clients below the
   minimum version or without a required codec. It answers 200 `wait` while a round is closing,
   when disk is low, during the 120 s cooldown after a round end, when too little of the round is
   left for a task, and when the dataset is not ready.
2. **Matchmaking.** The client's headers become a *hardware signature*: backend, precision,
   optimizer, GPU generation and so on. `_matchmake` re-issues the task to a member of a training
   pool, offers an open rescue seat, joins the best compatible forming pool, or creates a new one.
   See [Matchmaking and pools](matchmaking-and-pools.md).
3. **Activation.** When a pool reaches `CROWDGPT_POOL_SIZE` members (2), `_activate_pool` fixes
   one data chunk, the step count (capped by the slowest member and by the time left in the round),
   the precision, the optimizer and the learning rate. Every member gets the same values. This is
   what makes their deltas comparable.
4. **Task delivery.** Each member gets a signed ticket and the task metadata. It gets the weights
   either as a pointer to a Hugging Face revision within 128 steps of the pool's base, or as a bf16
   stream from the server.
5. **Training.** This happens on the client. The server only sees heartbeats. A member that is
   silent for 15 minutes is evicted, and a member that gives up calls `/fl/task/release`. Either
   can open a *rescue seat* for another client.
6. **Upload and validation.** Deltas arrive sparse (top 6.25 % of entries by default) plus an
   engram tail. `process_decompressed_payload` validates them in a fixed order and writes each one
   to `checkpoints/pending_deltas/`. Tokens are credited to the user **at this point**, before
   verification.
7. **Verification.** When every member has delivered, or after 75 minutes with at least one delta,
   the pool completes. A pool with a single delta is discarded. A duo is kept only if the
   step-normalised norms are within a factor 4 and the cosine similarity is at least 0.5.
   Otherwise both deltas are dropped, without blaming either member.
8. **Aggregation.** Surviving pools go into a queue (persisted in SQLite). Each one is applied as
   an outer step: weighted by verified tokens (50 M tokens = one full step), damped for staleness,
   and applied with Nesterov momentum. The step is reverted if the weight norm moves outside
   [0.7, 1.5]. `global_step` increases by one per applied batch.
9. **Saving and publishing.** A checkpoint is written every 10 steps. The bf16 weights go to
   Hugging Face when they are 20 or more steps behind (at most every 25 minutes) and at each round
   end. Each round end also produces a signed round record.
10. **Next task.** The client's pool membership ends when its delta is stored, so its next
    `/fl/task` starts matchmaking again.

## The round, and why it matters less than it sounds

A round is a 3-hour wall-clock window (`MAX_ROUND_HOURS`, a constant). Aggregation mode is
*online*, also a constant: each completed pool updates the model when it completes, not at the end
of the round. The round boundary is therefore mostly bookkeeping:

- it closes or drops unfinished pools,
- it advances the round number and the dataset position,
- it signs and publishes the round record,
- it triggers a Hugging Face upload,
- it imposes a 120 s pause before new tasks.

```mermaid
flowchart LR
    O["round N open"] -->|"every 30 s: elapsed >= 3 h<br/>or admin force_round_end"| C["is_aggregating = true<br/>(tasks and uploads wait)"]
    C --> P1["training pools with >= 1 delta:<br/>complete now"]
    C --> P2["forming pools and empty training pools:<br/>dropped, deltas deleted"]
    P1 --> R["round N closed in SQLite<br/>signed round record, nutrition.json"]
    P2 --> R
    R --> N["round N+1 opens<br/>120 s cooldown before new tasks"]
    R --> H["background HF upload"]
```

## Where the data lives

- **In memory, authoritative while running:** weights, pools, tasks, tickets, active clients,
  bans and the upload contexts in progress.
- **SQLite (`orchestrator_state.sqlite3`):** a durable mirror of the open round, its pools and
  tickets and the aggregation queue, used only to resume after a restart. It is also the only
  store for submissions, verdicts, receipts, proposals and signed round records.
- **Files:** weights and optimizer state under `checkpoints/`, and accounts in `users.json`. Public
  logs, status and leaderboard are JSON files.
- **Hugging Face:** published weights, status and logs. The server reads from it only through the
  admin restore route.

[Durability and the audit trail](durability-and-audit.md) explains what survives a restart.
[State and files](../reference/state-and-files.md) lists every path.

## Who talks to the server

```mermaid
flowchart LR
    V["Volunteer clients"] -->|"/fl/* tasks, heartbeats, uploads<br/>/auth/* accounts"| S(("CrowdGPT<br/>server"))
    W["Website and dashboards"] -->|"/api/stats, /api/leaderboard*,<br/>/api/public_log, /api/geo, /audit"| S
    O["Operator"] -->|"/api/admin/* with admin secret"| S
    S -->|"weights, status, logs"| HF[("Hugging Face<br/>model repo")]
    HF -->|"dataset chunk list"| S
    V -->|"weights download"| HF
    S -->|"reset mails"| M["SMTP relay"]
    S -.->|"optional: POST /eval,<br/>loss check"| E["Evaluation service<br/>(tools/eval_service.py)"]
```

## Splitting `server.py`: what the structure suggests

The responsibilities above map onto modules that do not exist yet. Most of them are already
separated by the `# ===== SECTION =====` banners in `server.py`. The coupling that makes the split
hard is:

- **Import-time side effects.** The SQLite open, the directory creation and the thread starts
  should move into an explicit start function called from the startup hook. Then modules can be
  imported in tests without starting the server.
- **Shared mutable globals.** Examples are `pools`, `client_pool_map`, `db["tasks"]`,
  `round_state`, `global_weights` and the bans. Almost every section reads and writes them under a
  handful of locks (`pool_lock`, `weights_lock`, `_apply_lock`, `shard_lock`).
- **Configuration spread across literals and environment reads.** Some values can only be changed
  by editing the file (`CROWDGPT_AGG_MODE`, `MAX_ROUND_HOURS`, the port).

The `orchestrator/` package shows the intended direction: HTTP-free services over one SQLite
store. Today it records decisions that `server.py` makes. It does not make them.
