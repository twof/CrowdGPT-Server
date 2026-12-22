# Security model

This page explains whom the server trusts, how it tells callers apart, and which defences exist
against bad volunteers and bad requests. Route-by-route authentication is in
[HTTP API](../reference/http-api.md).

## Trust assumptions

- **Volunteers are untrusted.** Anyone can train, logged in or not, and any delta may be wrong or
  malicious. The defences are redundancy (pools), per-delta validation and bans. See
  [Verification and aggregation](verification-and-aggregation.md).
- **The operator is trusted** and holds one shared admin secret.
- **The network path is trusted only as configured.** Forwarding headers are believed only from
  `CROWDGPT_TRUSTED_PROXIES`.
- **The public can read** statistics, leaderboards, the public log, the audit trail and the current
  weights. That is by design.

## Identities

| Who | How they are recognised | Where it is stored |
|---|---|---|
| Account | Username and password, PBKDF2-SHA256 with 600 000 iterations. Older 100 000-iteration hashes are upgraded at login. | `users.json` |
| Session | Bearer token, 32 random bytes, sent in the `Authorization` header only, never as a cookie. No expiry. At most 50 per account (`CROWDGPT_SESSIONS_PER_ACCOUNT`); the oldest is evicted. | only its SHA-256, in `users.json` |
| Training client | Client key `user:<uuid>[:dev:<device>]` with a session, `ip:<address>` without | in memory |
| Operator | `CROWDGPT_ADMIN_SECRET`, read from `X-Admin-Secret`, then `Authorization: Bearer`, then the deprecated `?secret=`. Compared in constant time. Empty means every admin call is refused. | environment, or a literal in `server.py` |
| The server itself | Ed25519 node key | `orchestrator_node_key.pem` |
| A presigned upload | HMAC over key, expiry and SHA-256 | `orchestrator_object_secret` |

A value written directly into `ADMIN_SECRET`, `HF_TOKEN` or `CROWDGPT_SMTP_PASSWORD` in `server.py`
takes precedence over the environment. A CI test and the pre-commit hook fail when one of them is
set, so secrets cannot be committed by accident.

## Getting the client IP right

Per-IP limits, subnet bans and the same-actor rule all depend on the client's real address:

- The server uses the TCP peer's address by default.
- It believes `CF-Connecting-IP`, the right-most untrusted `X-Forwarded-For` hop and `CF-IPCountry`
  only when the peer is in `CROWDGPT_TRUSTED_PROXIES` (default `127.0.0.1/32,::1/128`).

Behind a reverse proxy or a tunnel, set it to the proxy's range. Otherwise every client looks like
the proxy, and one ban blocks everyone. Uvicorn has its own proxy-header handling
(`FORWARDED_ALLOW_IPS`, default `127.0.0.1`). Check that the two settings agree in your
deployment.

## Defences against bad deltas

| Threat | Defence |
|---|---|
| NaN or Inf in a delta | Rejected; the /24 subnet is banned for 24 h |
| Huge delta | Above max(5000, 3× the allowed norm): rejected and subnet banned. Above the allowed norm only: scaled down. |
| Many copies of one coordinate to slip past the norm cap | Sparse indices are canonicalised (repeats summed) before the norm is computed |
| Garbage that looks plausible | The pool cross-check: the two members must agree on norm and direction |
| Collusion between two of your own clients | The same-actor rule: no two keys of one account or one IP in a pool |
| Persistent outliers in larger pools | Byzantine flags; 3 flags on a /24 subnet ban it for 24 h |
| Fake training (instant submits) | Minimum 15 minutes between ticket and submit unless the client reports the exact task parameters |
| Inflated token claims | Clamped by steps × tokens per step and by elapsed time × tokens per second |
| Upload floods | Bounded upload slots, per-sender direct-upload cap, size limits, a disk floor, per-subnet quotas |

## Rate limits

The slowapi limiter is created but **no route declares a limit**, so it does nothing. The real
limits are in-memory sliding windows per IP on four routes:

| Route | Limit |
|---|---|
| `POST /auth/register` | 3 per hour |
| `POST /auth/login` | 20 per 10 minutes |
| `POST /auth/forgot-password` | 5 per hour |
| `POST /auth/reset-password` | 10 per 15 minutes |

Wrong admin secrets, proposals and public reads are not limited.

## Password recovery

Recovery is off unless SMTP is configured and `CROWDGPT_PUBLIC_URL` is an https URL. When it is
on:

- `forgot-password` always answers 202, whether the email is registered or not.
- The reset link expires after 30 minutes.
- The token is carried in the URL fragment, so it never reaches server or proxy logs.
- Completing a reset revokes all of the account's sessions.

An operator can also create a link by hand with `/api/admin/password_reset`.

## Privacy

- The access log masks `secret=` and `token=` query values.
- The public log removes fields named like ip, key, token, email or client, and scrubs IP
  addresses.
- Refusal reasons published on `/fl/round_status` have client keys and UUIDs removed.
- CORS allows any origin without credentials. This is safe because authentication uses a header,
  not cookies.

Some data is more public than the public log's promises suggest. These are listed in
[Known gaps](known-gaps.md):

- `byzantineFlagCounts` in `/api/stats` and `status.json` is keyed by /24 subnet.
- Leaderboards publish each user's UUID.
- An anonymous proposal's author is published as `ip:<address>`.

## Bans

An operator can ban:

- an account, with `/api/admin/ban_user`, which also ends its sessions;
- a client key;
- a /24 subnet, with `/api/admin/ban_ip`.

The server also bans subnets on its own, for 24 hours. Every ban list lives **only in memory** and
is cleared by a restart. The session deletion that comes with an account ban is saved, so after a
restart the banned user can log in again.
