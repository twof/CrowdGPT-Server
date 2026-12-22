# State and files

Where the server keeps each piece of state, and the schema of its SQLite database. Why the state is
split this way is explained in
[Durability and the audit trail](../explanations/durability-and-audit.md).

## Directories

| Name | Resolved as |
|---|---|
| `BASE_DIR` | `CROWDGPT_HOME`, else the working directory. Logged at startup as `📁 State directory`. |
| `STATE_DIR` | `CROWDGPT_STATE_DIR`, else `BASE_DIR` for v1.6, else `<CROWDGPT_DATA_ROOT or BASE_DIR>/runs/<version>` |
| `DATA_DIR` | `STATE_DIR/data` |
| Database | `CROWDGPT_ORCHESTRATOR_DB`, else `<CROWDGPT_DATA_ROOT>/orchestrator_state.sqlite3` for v1.6, else `STATE_DIR/orchestrator_state.sqlite3` |
| Object store | `CROWDGPT_OBJECT_DIR`, else `<CROWDGPT_DATA_ROOT>/objects` for v1.6, else `DATA_DIR/objects` |

With the defaults and no environment variables, everything below is created in the directory the
server is started from. In the Docker image that is `/app`, with `CROWDGPT_DATA_ROOT=/data`.

## Files in `BASE_DIR`

These stay in `BASE_DIR` whatever `CROWDGPT_STATE_DIR` says.

| Path | Contents | Back up |
|---|---|---|
| `users.json` | Accounts, session hashes, stats, flags, power status, reset-token digests. Written atomically. An unreadable file stops the start. | yes |
| `orchestrator_node_key.pem` | Ed25519 node key (0600). Losing it changes the node id. | yes |
| `orchestrator_object_secret` | HMAC key for presigned uploads (0600) | yes |
| `public_log_salt.txt` | Salt for public-log pseudonyms (0600) | yes |
| `server.log`, `server.log.1`–`.5` | Log, rotated at 50 MB. Only lines written after `main()` starts. | no |
| `status.json`, `leaderboard.json` | Public status and leaderboard, rewritten at most every 2 s | no |
| `GeoLite2-Country.mmdb` | Optional, read only: GeoIP database | – |
| `hf_status_*/` | Temporary, during status uploads | no |

## Files in `STATE_DIR`

| Path | Contents | Back up |
|---|---|---|
| `checkpoints/model_latest.bin`, `engram_latest.bin` | fp32 weights, raw little-endian. Hard links to the newest step files. | yes |
| `checkpoints/model_step_<N>.bin`, `.json`, `engram_step_<N>.bin` | Step checkpoints (`CROWDGPT_MAX_CHECKPOINTS`, default 1) | yes |
| `checkpoints/global_state.json` | `global_step` and totals | yes |
| `checkpoints/outer_momentum.f32` (+ `.meta.json`) | Outer optimizer velocity (memory-mapped) | yes |
| `checkpoints/ema_weights.f32`, `ema_engram.f32` (+ `.meta.json`) | Weight EMA | yes |
| `checkpoints/round_tokens.json` | Token estimate per round | yes |
| `checkpoints/loss_ratchet.json` | Loss-check state | yes |
| `checkpoints/min_client_version.json` | Minimum client version set by an admin | yes |
| `checkpoints/candidate_*_bf16.bin` | Candidate for the external loss check | no |
| `checkpoints/pending_deltas/` | Accepted deltas waiting for their pool (`delta_*.bin`), merged files, temporary files | no |
| `checkpoints/snapshots/` | bf16 snapshots for streaming weights. Wiped at startup. | no |
| `checkpoints/hf_cache/`, `hf_upload_*/` | Hugging Face downloads and uploads | no |
| `data/dataset_info.json` | Chunk list, permutation, position | yes |
| `data/public_rounds.jsonl` | Signed round records (mirror of the `publications` table) | yes |
| `data/nutrition.json` | Summary of the last round | no |
| `data/user_countries.json` | Country per user, for `/api/geo` | optional |
| `data/objects/` | Local object store (default location) | no |
| `pending_uploads/` | Chunks of uploads in progress. Wiped at startup. | no |
| `work_tmp/` | Python's temp directory for the whole process. Wiped at startup. | no |
| `chunks/` | Optional, read only: local dataset chunks | – |
| `public_events.jsonl`, `public_log.json`, `loss_history.json` | Public log. These are in `BASE_DIR` when `STATE_DIR` is `BASE_DIR`. | optional |
| `orchestrator_state.sqlite3` (+ `-wal`, `-shm`) | The database, unless moved | yes |

Sizes for v1.6:

- `model_latest.bin` is 2.6 GB and `engram_latest.bin` 1.4 GB. The step files are hard links to
  them, so they take no extra space.
- `outer_momentum.f32` is 2.6 GB.
- The two EMA files take another 4 GB.

Expect about 11 GB under `checkpoints/`, plus room for deltas and Hugging Face uploads. The server refuses tasks below 10 GiB free and uploads below 4 GiB free.

## SQLite schema

Schema version 1. WAL journal, `synchronous=NORMAL`, 5 s busy timeout, one connection shared
behind a lock. New columns are added in place at startup. JSON columns hold compact canonical JSON.
`PRAGMA foreign_keys=ON` is set, but no foreign keys are declared.

| Table | Key | Main columns | Written by |
|---|---|---|---|
| `schema_meta` | `key` | `schema_version` | store |
| `rounds` | `round` | `state` (`open` / `closed`), `started_at`, `duration_hours`, `last_aggregation_at`, `force_end_at`, `global_step`, `participating` | scheduling |
| `pools` | `pool_id` | `round`, `status`, `hardware_sig`, `created_at`, `last_activity`, `activated_at`, `chunk_idx`, `task_id`, `target_*`, `base_step`, `weight_step`, `power` | scheduling |
| `pool_members` | (`pool_id`, `client_key`) | `position`, `joined_at` | scheduling |
| `agg_queue` | `queue_id` | `state` (`queued` / `applying`), `entry`, `created_at`. Rows are deleted once applied. | scheduling |
| `tickets` | `client_key` (one live ticket per client); `ticket_id` unique | `pool_id`, `task_id`, `round`, `created_at`, `expires_at`, `step_budget`, `token_budget`, `nonce`, `base_weights`, `signature`, `public_key`, `consumed_at` | admission |
| `submissions` | `submission_id`; `content_sha256` unique | `ticket_id`, `client_key`, `user_uuid`, `round`, `pool_id`, `delta_path`, `tokens`, `steps`, `loss_reported`, `status` (always `accepted`), `created_at`, `finalized_at` | submission |
| `uploads` | `upload_id` | `ticket_id`, `client_key`, `expected_bytes`, `chunk_size`, `chunks`, `content_sha256`, `state`, `received_chunks`, `result` (the stored finalize answer), `expires_at` | submission |
| `verifications` | `submission_id` | `verdict` (`accepted` / `rejected` / …), `reason`, `evidence` | verification |
| `publications` | `round` | `record` (signed `ng-1` round record), `published_at`. Insert-only. | publication |
| `client_keys` | `client_key` | `pubkey`, `updated_at` | receipts |
| `receipts` | `receipt_id` | `client_key`, `round`, `payload`, `signature`, `pubkey`, `verdict`, `created_at` | receipts |
| `nodes` | (`node_id`, `pubkey`) | `record`, `valid_from`, `valid_until`, `status` | nodes |
| `proposals` | `proposal_id` | `title`, `body`, `author`, `status`, `created_at` | proposals |
| `votes` | (`proposal_id`, `actor`) | `weight`, `created_at` | proposals |
| `events` | `id` | `ts`, `kind` (`ticket_issued`, `verification`, `round_published`), `payload` | services; nothing reads it |

No table is ever purged.
