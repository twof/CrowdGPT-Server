# Durability and the audit trail

This page explains which part of the server's state lives where, what survives a restart, and what
the signed audit trail proves (and what it does not). The exact list of files and tables is in
[State and files](../reference/state-and-files.md).

## Three kinds of state

The server keeps its state in three places, each with a different role.

**Memory is the working copy.** Pools, tasks, the round, active clients, upload contexts, bans and
the model weights are Python objects and two fp32 tensors. Every decision is made against them,
under a few locks. Nothing reads them back from disk while the server runs.

**Files hold what must never be lost:**

| File | Contents |
|---|---|
| `checkpoints/model_latest.bin`, `engram_latest.bin` | the weights |
| `checkpoints/global_state.json` | the step counter and totals |
| `checkpoints/outer_momentum.f32`, `ema_weights.f32` | optimizer and EMA state |
| `users.json` | accounts, written atomically |
| `data/dataset_info.json` | the dataset position |

**SQLite (`orchestrator_state.sqlite3`) has two jobs:**

1. **A mirror for restarts.** Each mutation that matters calls a `_persist_*` function in
   `server.py`'s DURABLE STATE ADAPTER: round opened or closed, pool created, joined, left,
   activated, completing or removed, ticket issued or consumed, pool queued for aggregation. These
   functions log a warning and carry on if the database fails. A database problem never stops
   training, so the mirror can silently fall behind.
2. **The only record** of submissions, verdicts, client keys and receipts, proposals and votes,
   node records and signed round records.

If the `orchestrator` package cannot be imported, the server runs memory-only. It logs one warning
and does not resume after restarts.

## What a restart keeps

At startup the server loads the weights, then calls `_restore_orchestrator_state`. If the last
round in SQLite is still `open` and its step is not ahead of the weights on disk, the server
rebuilds:

- the round,
- its forming and training pools and their members,
- the tasks, the unconsumed tickets, and the deltas already received (if their files still exist).

Members are marked alive, so clients in training keep their tasks.

| Survives a restart | Lost on restart |
|---|---|
| weights, momentum, EMA, step | uploads in progress (`pending_uploads/` is wiped at startup) |
| accounts and sessions (`users.json`) | bans of users, client keys and subnets (memory only) |
| open round, forming and training pools, tickets | pools that were `completing` |
| queued aggregation entries | the aggregation batch that was being applied (dropped on purpose) |
| submissions, verdicts, round records, proposals | rescue seats, silent-member evictions not yet mirrored |
| public log (last 2000 events reloaded) | updates applied since the last 10-step checkpoint, if the process is killed rather than stopped |

A clean stop (SIGTERM) runs `emergency_save`, which writes the weights, users, global state and
dataset position. A kill skips it. The atomic temp-file-and-rename writes keep the previous
checkpoint intact, but up to 9 applied updates are lost.

The round duration is not restored. It is always reset to `MAX_ROUND_HOURS` (3 h). If the saved
round cannot be resumed, the server opens a new round with a number higher than any used before.

## The audit trail

The server signs what it did, so outsiders can check that the published history was not rewritten
later.

**Node identity.** On first start the server creates an Ed25519 key, `orchestrator_node_key.pem`,
in `BASE_DIR`. Its node id is `node-` plus the first 16 hex digits of the public key. The same key
signs the tickets handed to clients and the round records. Losing the file changes the node id and
breaks verification of older tickets. In Docker the file sits in `/app`, outside the persistent
volume, so it is lost when the container is recreated unless you mount it
(see [Deploy](../how-to/deploy.md)).

**Tickets** (`ng-ticket-1`) are issued with each task. A ticket states the round, task, pool, step
budget, token budget, expiry and base weights, and is signed by the node key. The server checks
submissions against its own database row; it does not re-verify the signature.

**Round records** (`ng-1`) are built at every round end by `_publish_round_record`. Each record
contains:

- the round's open and close times;
- Merkle roots over the round's tickets, submissions and deltas;
- the evaluation result, if an evaluator is configured;
- control-plane bytes in and out;
- the hash of the previous record, which forms a chain.

It is signed by the node key and stored in SQLite (`publications`, first record per round wins). It
is also appended to `data/public_rounds.jsonl` with an fsync, and copied to `rounds.jsonl` on
Hugging Face. A short summary goes to `data/nutrition.json`.

**Public routes.** `/audit` (an HTML page), `/api/audit/rounds`, `/api/audit/checkpoint`,
`/api/audit/proof?round=N` (Merkle inclusion proof) and `/api/audit/chain` (checks the hash links).

What the trail does **not** prove today:

- `base_weights` and `aggregate_weights` both hash the weights at the end of the round, so a record
  does not show the model the round started from.
- The submissions root covers every stored submission, including deltas the cross-check later
  rejected. `submissions.status` is always `accepted`; the verdict is in a separate table.
- There are no witnesses. Each record carries one signature, the leader's.
- `code_versions` and the node's `software_version` are hard-coded to `3.2`.

These are listed with the other discrepancies in [Known gaps](known-gaps.md).

## The public log

`public_log.py` keeps a separate, human-readable event stream:

- events: server start, pool start, pool passed or discarded, aggregation, round end, refusals,
  flags;
- per-round loss history.

Before anything is written, fields whose names suggest private data (ip, key, token, email,
client, subnet) are removed, and IP addresses are scrubbed from text. Users appear by username, or
as salted pseudonyms with `CROWDGPT_PUBLIC_LOG_USERNAMES=0`. The log is served at
`/api/public_log` and `/api/loss_history` and pushed to Hugging Face. The SQLite `events` table is
unrelated: an internal trail with three event kinds that nothing reads.
