# HTTP API

Every route the server serves, as of version 3.4. All routes are defined in
`src/crowdgpt_server/server.py`; nothing is added through routers or mounts. FastAPI's own `/docs`,
`/redoc` and `/openapi.json` are also served.

Parameters are query parameters unless marked *JSON body*.

**Auth** column:

- **none**: anyone may call. A `Authorization: Bearer <session>` header, if present, turns the
  caller's client key into `user:<uuid>`.
- **ban-checked**: anonymous calls are allowed, but banned client keys, suspended accounts and
  blacklisted /24 subnets are refused.
- **session**: a valid session token is required.
- **admin**: the admin secret is required, in `X-Admin-Secret`, `Authorization: Bearer`, or the
  deprecated `?secret=`. A wrong or missing secret gets 403 `Invalid secret`.
- **signed URL**: a grant or token that the server issued, carried in the query string.

## Training protocol (`/fl/*`)

Used by the CrowdGPT client. Headers, payloads and refusal codes are in
[Client protocol](client-protocol.md).

| Method | Path | Auth | Parameters | Purpose |
|---|---|---|---|---|
| GET | `/fl/task` | ban-checked, plus version and codec gates | `format` (`bf16`), `skip_weights` (bool) | Join matchmaking. Returns a wait answer or a task (with weights unless `skip_weights`). |
| GET | `/fl/heartbeat` | ban-checked (a banned caller gets 200 `{"status":"blocked"}`) | `taskId` (optional) | Keep-alive. With `taskId`: `{"task":"active"\|"gone"}`. |
| POST | `/fl/task/release` | ban-checked (same `blocked` reply) | `taskId` | Give a task back. 409 if the delta was already submitted. |
| GET | `/fl/round_status` | ban-checked (403) | – | Round timing, pool counts, codec policy, refusal ledger. Registers the caller as a participant. |
| POST | `/fl/submit` | ban-checked | raw body (≤ 90 MiB) | Upload a delta in one request. 413 or 429 means: use the chunked path. |
| POST | `/fl/submit/init` | ban-checked; caller must be in the task's training pool | *JSON body*: `taskId`, `totalBytes`, `chunkSize`, `chunks`, `checksum`, `weightFormat`, `hasEngram`, `engramSparseCount`, … | Start a chunked upload. Returns `uploadId` and, if enabled, a presigned `object` grant. |
| POST | `/fl/submit/chunk` | upload owner | `uploadId`, `index`; raw body; optional `X-Chunk-Sha256` | Store one chunk. |
| POST | `/fl/submit/finalize` | upload owner | *JSON body*: `uploadId`, optional `async: true`, `objectKey` | Assemble and process the upload. Async returns 202 `finalizing`. |
| GET | `/fl/submit/status` | upload owner (others get 404) | `uploadId`, `taskId` | Result of an async finalize. |
| PUT | `/fl/object/{key}` | signed URL (`exp`, `sha256`, `sig`) | raw body (≤ 3 GiB) | Local backend for presigned object uploads. |

## Accounts (`/auth/*`)

| Method | Path | Auth | Parameters | Purpose |
|---|---|---|---|---|
| POST | `/auth/register` | none; 3/hour per IP | *JSON body*: `username` (3–20, letters, digits, `_`, `-`), `email`, `password` (≥ 8) | Create an account. Returns `{token, uuid, username}`. |
| POST | `/auth/login` | none; 20/10 min per IP | *JSON body*: `username`, `password` | Returns `{token, uuid, username}`. 401 on bad credentials; 403 if suspended. |
| GET | `/auth/me` | session | – | `{uuid, username, email, stats, trustScore, globalRank}` |
| POST | `/auth/logout` | session | *JSON body* (may be `{}`); `{"others": true}` ends every other session | `{"status":"ok","ended":n}` |
| POST | `/auth/forgot-password` | none; 5/hour per IP; 503 without SMTP | *JSON body*: `email` | Always 202. Sends a reset link if the address is registered. |
| GET | `/auth/reset-password` | none | token in the URL fragment | Recovery page. |
| POST | `/auth/reset-password` | none; 10/15 min per IP | *JSON body*: `token`, `password` (8–128) | Set a new password; revokes all sessions. |

## Public read API

| Method | Path | Parameters | Returns |
|---|---|---|---|
| GET | `/health` | – | `{status, version, round, aggregating, uptimeSeconds, modelSize}`. No locks, no disk. |
| GET | `/api/stats` | – | Totals, loss, dataset position, cross-check and matchmaking settings, pools, flag counts, Hugging Face state. With a session also `yourContribution`. |
| GET | `/api/model_info` | – | Model version, architecture, matchmaking and cross-check settings, Hugging Face revision. |
| GET | `/api/checkpoint` | `format` (`bf16`) | Streams the latest model weights. Headers `X-Global-Step`, `X-Model-Size`. |
| GET | `/api/engram_checkpoint` | `format` (`bf16`) | Streams the engram table. Header `X-Engram-Size`. |
| GET | `/api/leaderboard` | – | `leaderboard.json`, or a list computed from accounts. |
| GET | `/api/leaderboard/verified` | `limit` (100) | Totals from the SQLite submission ledger. |
| GET | `/api/leaderboard/reported` | – | Totals reported by clients, from `users.json`. |
| GET | `/api/leaderboard/daily` | `date` (UTC, today), `days` (1–30), `limit` (1–1000) | Tokens, steps and submissions per user per UTC day. |
| GET | `/api/public_log` | `limit` (1–2000, 200), `type`, `since` | Sanitised public events. |
| GET | `/api/loss_history` | `rounds` (2000), `pools` (2000) | Reported loss per round and per pool. |
| GET | `/api/geo` | `mode` = `active` \| `round` \| `registered` \| `all_time` | Client counts per country. |
| GET | `/api/proposals` | `limit` (100) | Governance proposals with tallies. |
| POST | `/api/proposals` | *JSON body*: `title` (1–200), `body` (≤ 4000) | Create a proposal. The author is the session's uuid, or `ip:<address>`. |
| POST | `/api/proposals/{id}/vote` | – | Vote, weighted by the voter's ledger tokens. 403 if the weight is 0. |
| GET | `/audit` | – | HTML page over the audit routes. |
| GET | `/api/audit/rounds` | – | All signed round records. |
| GET | `/api/audit/checkpoint` | `upto` (optional) | Merkle root over round record hashes. |
| GET | `/api/audit/proof` | `round` | Inclusion proof for one round record. |
| GET | `/api/audit/chain` | – | `{ok, rounds, broken}`: the hash links between records. |
| GET | `/api/node`, `/api/nodes` | – | The node records (public key, roles, endpoint). |

## Operator API

All routes here need the admin secret, except `/api/admin/candidate/{part}`. Note that
`/api/checkpoints` and `/api/chunk_state` also need it, despite their paths.

### Inspect

| Method | Path | Parameters | Returns |
|---|---|---|---|
| GET | `/api/admin/clients` | – | Clients seen in the last 15 min, with hardware, power flag and pool. |
| GET | `/api/chunk_state` | – | Dataset position, pools, current shard, hardware of assigned clients. |
| GET | `/api/checkpoints` | – | `model_step_*.bin` files and the current step. |
| GET | `/api/admin/disk` | – | Disk usage by area. |
| GET | `/api/admin/bans` | – | Active user, client-key and subnet bans. |
| GET | `/api/admin/power_users` | – | Power users and the power settings. |
| GET | `/api/admin/force_update` | – | `{minClientVersion, blockUnversioned}` |
| GET | `/api/admin/geo_debug` | – | GeoIP backend, proxy evaluation, a sample of resolved clients. |

### Rounds and pools

| Method | Path | Parameters | Effect |
|---|---|---|---|
| POST | `/api/admin/force_round_end` | `minutes` (0–1440) | End the current round after `minutes`. |
| DELETE | `/api/admin/force_round_end` | – | Cancel a scheduled round end. |
| POST | `/api/admin/dissolve_pool` | `pool_id` | Remove a pool, free its members, delete its deltas. |
| POST | `/api/admin/force_update` | `min_version`, `end_round` (true) | Set the minimum client version (saved to `checkpoints/min_client_version.json`). Empty clears it. |

### Model

| Method | Path | Parameters | Effect |
|---|---|---|---|
| POST | `/api/admin/reload` | `step` (−1 = latest) | Reload weights from a local checkpoint; reset momentum, EMA and ratchet. 409 while aggregating. |
| POST | `/api/admin/restore_from_hf` | `revision` (required), `step` (−1) | Download weights at a Hugging Face revision and make them live. |
| POST | `/api/admin/push_hf` | – | Upload weights and status to Hugging Face now. |
| POST | `/api/admin/promote_ema` | `push` (1) | Replace live weights with the EMA. |
| POST | `/api/admin/reset` | `push` (1) | Weights back to initialisation, counters to 0. Accounts unchanged. |
| POST | `/api/admin/reset_run` | `dataset` (1), `pools_and_round` (1), `push` (0) | Like `reset`, and optionally the dataset position, pools, tickets and round. |
| GET, POST | `/api/admin/loss_ratchet` | `mode` = `off` \| `log` \| `enforce` (optional) | Show or set the loss-check mode (in memory only). |
| GET | `/api/admin/candidate/{part}` | signed URL: `token`; `part` = `model` \| `engram` | Download the staged candidate for the external loss checker. |

### Users and abuse

| Method | Path | Parameters | Effect |
|---|---|---|---|
| POST | `/api/admin/power_user` | `user_id` or `username`, `enabled` (true), `note` | Grant or revoke power-user status. |
| POST | `/api/admin/ban_user` | `user_id`, `reason`, `hours` (0 = permanent), `ban_ip` (false), `purge_pending` (true) | Suspend an account and end its sessions. Optionally ban its last /24 and purge its pending deltas. |
| POST | `/api/admin/unban_user` | `user_id` | Lift an account ban. |
| POST | `/api/admin/ban_ip` | `ip`, `reason`, `hours` (24) | Ban the address's /24 (an IPv6 address is banned as is). |
| POST | `/api/admin/clear_subnet_bans` | `subnet` (optional) | Clear one or all subnet bans and their flag counters. |
| POST | `/api/admin/clear_byzantine_flags` | `client_key` (optional, `user:…`) | Reset one user's flags, or everyone's. |
| POST | `/api/admin/set_user_stats` | `user_id`, `contributions`, `byzantine_flags`, `total_tokens`, `total_steps` | Overwrite a user's statistics. |
| GET, POST | `/api/admin/password_reset` | `username` or `email` | Create a reset link to deliver by hand. |
| POST | `/api/admin/test_country` | `client_key`, `country` | Inject a fake client with a country (for map testing). |

## Middleware applied to every request

| Middleware | Effect |
|---|---|
| `_measure_control_plane` | Counts requests and bytes on `/fl/*`, except `/fl/object`; the counts go into the round records. |
| `_count_refusals` | Counts every `/fl/*` response ≥ 400 by reason; published in `/fl/round_status` and the public log. |
| `_stamp_country_middleware` | Resolves the caller's country, for `/api/geo`. |
| CORS | Any origin, no credentials. |
