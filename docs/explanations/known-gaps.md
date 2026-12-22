# Known gaps (server 3.4)

This page lists places where the code behaves differently from what its names, comments,
configuration or other documents suggest. They come from reading the code while writing this
documentation set (December 2026). Each entry says how sure it is:

- **verified**: confirmed by grep or by running the server;
- **from code reading**: follows from the call paths but was not reproduced.

Treat the list as input for issues, not as a specification. Remove an entry when it is fixed.

## Behaviour that differs from what the configuration suggests

| # | Gap | Effect | Confidence |
|---|---|---|---|
| 1 | The objective gate (`CROWDGPT_CROSS_CHECK=objective`, `solo_check.py`) needs an evaluator registered with `set_replay_evaluator`, and nothing calls it. | Every pool uses the geometric gate. | verified |
| 2 | `CROWDGPT_CROSS_CHECK_ENABLED=0` does not disable the pool cross-check. | It only changes the minimum-training-time exemption and the status flag. | from code reading |
| 3 | `CROWDGPT_AGG_MODE`, `MAX_ROUND_HOURS`, the port and the bind host are constants, not environment variables. | Changing them means editing `server.py`. | verified |
| 4 | With `CROWDGPT_LOSS_CHECK_MODE=log` or `enforce` in online mode, the loss ratchet never runs, because it is called only on the round-mode path. Periodic checkpoints also stop, because they run only when the mode is `off`. | Turning on the safety check removes checkpoints. | from code reading |
| 5 | `CROWDGPT_KRUM_F`, `CROWDGPT_TOKEN_CAP_FACTOR`, `CROWDGPT_DUP_REL_DIST`, `CROWDGPT_MAX_PENDING_DELTAS` and `CROWDGPT_HW_BS_TOLERANCE` are read and reported but change nothing. `CROWDGPT_COHORT_SIZE` and `CROWDGPT_COHORT_MAX_OVERFLOW` are only reported by `/api/model_info` and `/api/stats`. | They look like settings but have no effect. | from code reading |
| 6 | The slowapi limiter is created, but no route declares a limit. | Only the four auth routes are rate-limited (by hand). | verified |
| 7 | `_bind_host()` (IPv6 dual stack) is never called. | The server listens on IPv4 `0.0.0.0` only. | from code reading |

## Correctness

| # | Gap | Effect | Confidence |
|---|---|---|---|
| 8 | Every SQLite submission keeps `status='accepted'`, the column default; nothing updates it after the cross-check. | `/api/leaderboard/verified`, proposal vote weights and `nutrition.json` count rejected deltas. | verified (no `UPDATE submissions` in the code) |
| 9 | The submission content key is `sha256(ticketId:checksum)`. | The same bytes sent under two tickets count twice. | from code reading |
| 10 | The byzantine-flag exemption for clients that report out-of-memory downscaling reads `oomDownscales` from the stored delta header, but the field is never copied there. | The exemption never applies. | from code reading |
| 11 | Users are credited with tokens when their delta is stored, before the cross-check. | Leaderboards and `status.json` show reported work. | verified |
| 12 | Anonymous voters are keyed `ip:<addr>` by the proposal route but `client:ip:<addr>` by the ledger. | An anonymous vote always has weight 0 and gets a 403. | from code reading |
| 13 | Round records hash the end-of-round weights for both `base_weights` and `aggregate_weights`. | A record does not attest the weights the round started from. | from code reading |
| 14 | With `CROWDGPT_SNAPSHOT_RING=1`, a pool member that streams weights from the server after the model moved gets the current snapshot, not the pool's base step. | The two members of a duo can train from different weights. | from code reading |
| 15 | The ticket's `baseWeights` is the global step when the ticket is issued, not the pool's base step. | For a member that polls late, the two can differ. | from code reading |

## Persistence and operations

| # | Gap | Effect | Confidence |
|---|---|---|---|
| 16 | State defaults to the working directory when `CROWDGPT_HOME` is unset. | A server started from the wrong directory runs with a fresh model, a new node key and no accounts, without complaint. | verified (started in an empty directory: round 1, fresh weights) |
| 17 | In Docker, `orchestrator_node_key.pem` and `orchestrator_object_secret` are written to `/app`, not the `/data` volume. | Recreating the container changes the node identity. | from code reading |
| 18 | Bans (users, client keys, subnets) are memory-only. | A restart lifts them; a banned user can log in again. | verified |
| 19 | Silent-member evictions, same-actor dissolves, round-end drops and rescue seats are not mirrored to SQLite. | After a restart, pools can come back with members that had left. | from code reading |
| 20 | Nothing purges the `tickets`, `uploads`, `submissions`, `receipts` and `events` tables. | The database grows without limit. | from code reading |
| 21 | Importing `crowdgpt_server.server` opens the database, creates key files and starts background threads. | Tests and tools touch the real state directory. | verified |
| 22 | `startup()` may upload the full weights to Hugging Face synchronously before serving. | A long start can fail the Docker health check (20 s start period). | from code reading |
| 23 | `status.json` and `leaderboard.json` are written in place, not atomically. | A crash during a write can leave a truncated file. | from code reading |

## Privacy

| # | Gap | Effect | Confidence |
|---|---|---|---|
| 24 | `byzantineFlagCounts` in `/api/stats`, `status.json` and the Hugging Face push is keyed by /24 subnet. | It contradicts the public log's promise not to publish subnets. | from code reading |
| 25 | Anonymous proposal authors are stored and published as `ip:<address>`. `POST /api/proposals` has no authentication and no rate limit. | IP addresses become public. | from code reading |
| 26 | `/api/admin/password_reset` and `/api/admin/loss_ratchet` change state on GET as well as POST. | State-changing calls can come from a plain link. | from code reading |

## Stale text

| # | Where | Says | Code does |
|---|---|---|---|
| 27 | Node record and round records | `software_version` / `code_versions` = `3.2` | `SERVER_VERSION` is `3.4` |
| 28 | `outer_momentum()` docstring | default 0.7 | constant 0.5 |
| 29 | POWER section comments | solo weight 0.5; join-any-pool on by default | 1.0; off (`0`) |
| 30 | `CROWDGPT_GATE_FALLBACK` comment, `solo_check.py` docstring | a duo is kept "within 10 %" | ratio ≤ 4 and cosine ≥ 0.5 |
| 31 | `_pools_compatible` docstring | "arch is intentionally ignored" | arch is checked for bf16 pools |
| 32 | Startup banner and log lines | "v2.3"; "fp32/8bit AdamW can mix"; "merge only at round end" | 3.4; they mix only under fallback; online mode |
| 33 | `public_log.py` docstring | files go next to `server.py` | files go to the state directory |
| 34 | Dockerfile comment | there is no health route | `/health` exists |
| 35 | `/audit` page | column labelled "record hash" | shows the signature |
| 36 | [Sparse deltas](sparse-deltas.md) | density 1/32; dense deltas refused with 426; open items on HF staleness and engram quantisation | density 1/16; dense accepted and cut down; both items implemented differently |
| 37 | [Pool overflow proposal](pool-overflow-proposal.md) | "not implemented", default 1 seat, `CROWDGPT_OVERFLOW_GRACE_S` | implemented differently, default 0, replaced by rescue seats; that variable does not exist |
| 38 | [Orchestrator core](orchestrator-core.md) | 7 modules, 10 tables; an `ngd1` decode branch; any older ticket rejected | 20 modules, 17 tables; `ngd1` gets a 400; only tickets more than 64 steps stale |
