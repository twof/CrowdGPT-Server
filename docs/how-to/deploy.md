# How to deploy a server

This guide runs a CrowdGPT coordinator in production, with Docker or with systemd, and covers
upgrades, password recovery, admin access and backups. To try the server locally first, follow
[Run a local server](../tutorials/run-a-local-server.md). For day-to-day operations, see
[Operate a server](operate-a-server.md).

## What lives where

The server keeps its state in `BASE_DIR`: `CROWDGPT_HOME` if set, otherwise **the directory it is
started from**. It logs the directory at startup (`📁 State directory: ...`). A server started from
the wrong directory comes up with a fresh model, a new node identity and no accounts, without
complaint. Set `CROWDGPT_HOME` explicitly in every deployment.

These variables move parts of the state elsewhere:

- `CROWDGPT_STATE_DIR` and `CROWDGPT_DATA_ROOT` (the Docker image sets `/data`) move checkpoints,
  data and uploads.
- `CROWDGPT_ORCHESTRATOR_DB` moves the database.
- `CROWDGPT_OBJECT_DIR` moves the local object store.
- `CROWDGPT_MODEL_VERSION=v1.7` keeps its run under `runs/v1.7`.

The full list of files is in [State and files](../reference/state-and-files.md).

State that must be backed up:

| Path | Contents |
|---|---|
| `orchestrator_state.sqlite3` (+ `-wal`, `-shm`) | rounds, pools, tickets, submissions, round records |
| `orchestrator_node_key.pem` | node identity: losing it changes the node id |
| `orchestrator_object_secret` | signs object-store URLs |
| `public_log_salt.txt` | salt of the public-log pseudonyms |
| `checkpoints/` | model, engram, momentum and EMA |
| `data/` | public round records, dataset position, object store |
| `users.json` | accounts, stats and flags |
| `pending_uploads/`, `work_tmp/` | in-flight uploads: wiped at every start, no need to back up |

The server also writes `server.log`, `status.json`, `leaderboard.json` and the public log files
(`public_events.jsonl`, `public_log.json`, `loss_history.json`). They can be rebuilt.

## Docker (recommended)

```bash
cp .env.example .env
# set CROWDGPT_ADMIN_SECRET and CROWDGPT_PUBLIC_URL
docker compose up -d --build
docker compose logs -f orchestrator
curl -fsS http://127.0.0.1:5006/api/stats >/dev/null && echo ok
```

The compose file mounts the named volume `crowdgpt-data` at `/data`. Out of the box only the
orchestrator database and the object store go there. Checkpoints, `users.json`, the node key, the
object secret and the logs are written to the working directory, `/app`. That is the container
layer, so they are **lost when the container is recreated**.

To keep everything on the volume, point `CROWDGPT_HOME` at it:

```yaml
# docker-compose.override.yml
services:
  orchestrator:
    environment:
      CROWDGPT_HOME: /data/state
```

The server creates `/data/state` on its first start. The volume is owned by the image's UID 10001,
so no `chown` is needed.

To move an existing deployment, stop it, then copy the files out of the old container into the
volume, keeping UID 10001:

- `checkpoints/`
- `data/`
- `users.json`
- `orchestrator_node_key.pem`
- `orchestrator_object_secret`
- `public_log_salt.txt`

Then start it with the override.

Do not bind-mount `users.json` as a single file. The server replaces it atomically (write a
temporary file, then rename). A rename cannot replace a file that is itself a mount point. An
empty `users.json` also stops the server from starting, because the server refuses to overwrite
accounts it cannot read. Mount a directory instead, through `CROWDGPT_HOME`.

If you bind-mount a host directory rather than the named volume, give it to UID 10001 first.
A root-owned mount makes SQLite fail with `unable to open database file`.

Put a TLS reverse proxy in front of port 5006. Set `CROWDGPT_TRUSTED_PROXIES`
to the proxy range. Do not publish 5006 directly to the internet. The image
runs as UID 10001.

## systemd (no Docker)

```bash
sudo useradd --system --home /var/lib/crowdgpt --shell /usr/sbin/nologin crowdgpt
sudo mkdir -p /opt/crowdgpt /var/lib/crowdgpt /etc/crowdgpt
sudo rsync -a --exclude .git --exclude checkpoints --exclude data \
  --exclude pending_uploads --exclude work_tmp ./ /opt/crowdgpt/
sudo python3.12 -m venv /opt/crowdgpt/.venv
sudo /opt/crowdgpt/.venv/bin/pip install -r /opt/crowdgpt/requirements.txt
sudo /opt/crowdgpt/.venv/bin/pip install --no-deps /opt/crowdgpt
sudo cp deploy/crowdgpt-orchestrator.service /etc/systemd/system/
sudo tee /etc/crowdgpt/orchestrator.env >/dev/null <<'ENV'
CROWDGPT_HOME=/opt/crowdgpt
CROWDGPT_ADMIN_SECRET=change-me
CROWDGPT_PUBLIC_URL=https://node.example
CROWDGPT_ORCHESTRATOR_DB=/var/lib/crowdgpt/orchestrator_state.sqlite3
CROWDGPT_OBJECT_DIR=/var/lib/crowdgpt/objects
CROWDGPT_TRUSTED_PROXIES=127.0.0.1/32
ENV
sudo chown -R crowdgpt:crowdgpt /opt/crowdgpt /var/lib/crowdgpt
sudo systemctl daemon-reload
sudo systemctl enable --now crowdgpt-orchestrator
curl -fsS http://127.0.0.1:5006/api/stats >/dev/null && echo ok
```

The unit runs as `crowdgpt` with `ProtectSystem=strict`; `ReadWritePaths`
covers both `/opt/crowdgpt` (checkpoints, `users.json`, logs) and
`/var/lib/crowdgpt` (database, object store). If you move other state, extend
that list.

Upgrades: stop the service, `rsync` the new tree over `/opt/crowdgpt` (with the
same excludes), reinstall requirements and the package
(`pip install --no-deps /opt/crowdgpt`), copy the unit again and reload systemd,
then start it. The database migrates in place.

```bash
sudo systemctl stop crowdgpt-orchestrator
sudo rsync -a --exclude .git --exclude checkpoints --exclude data \
  --exclude pending_uploads --exclude work_tmp ./ /opt/crowdgpt/
sudo /opt/crowdgpt/.venv/bin/pip install -r /opt/crowdgpt/requirements.txt
sudo /opt/crowdgpt/.venv/bin/pip install --no-deps /opt/crowdgpt
sudo cp deploy/crowdgpt-orchestrator.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl start crowdgpt-orchestrator
```

**Upgrading from a version before the `crowdgpt_server` package** (the unit ran
`python /opt/crowdgpt/server.py`): do the steps above, then delete the old
top-level modules, which `rsync` leaves behind and nothing uses any more:

```bash
cd /opt/crowdgpt && sudo rm -f server.py krum_stream.py anchor_runtime.py anchor_step.py \
  outer_step.py pool_policy.py public_log.py solo_check.py password_recovery.py \
  password_recovery.html && sudo rm -rf orchestrator
```

The state files in `/opt/crowdgpt` (`users.json`, `checkpoints/`, the node key)
stay where they are; the new unit runs the server from the same directory.
Set `CROWDGPT_HOME` to keep state somewhere else; the server logs the directory
it uses at startup. Deployment modules such as a `CROWDGPT_ANCHOR_FACTORY` kept in
`/opt/crowdgpt` stay importable through the unit's `PYTHONPATH`.

## Reachability

Trainers make outbound HTTPS requests only; the orchestrator never connects
back to them. The orchestrator needs one inbound HTTPS endpoint — a public IP
behind a reverse proxy, a tunnel, or a private mesh. TLS is not built in;
terminate it at Caddy/Nginx.

## Password recovery

Volunteers can open `/auth/reset-password` on their coordinator and request
a link using the email address they registered with. Enable recovery with
these environment variables in `.env` for Compose or in the service environment
file for systemd.

| Variable | Value |
|---|---|
| `CROWDGPT_PUBLIC_URL` | Public HTTPS base URL for recovery links |
| `CROWDGPT_SMTP_HOST` | Outbound SMTP relay hostname |
| `CROWDGPT_SMTP_PORT` | `587` by default for STARTTLS. Use `465` for implicit TLS. |
| `CROWDGPT_SMTP_FROM` | Sender mailbox authorized by the relay |
| `CROWDGPT_SMTP_USERNAME`, `CROWDGPT_SMTP_PASSWORD` | Set both for an authenticated relay |

The coordinator verifies the relay's TLS certificate. Keep relay credentials
in the deployment environment. Use a writable account-state directory so the
coordinator can replace `users.json` atomically.

Each account can have one outstanding link, valid for 30 minutes. The coordinator
stores its digest in `users.json` so the link survives a restart. Completing the
reset revokes that account's existing sessions. Users then sign in again with the
new password. The recovery page shows its availability when opened.

## Sessions

`users.json` keeps a SHA-256 of each session token, not the token. A server
upgraded from a version that stored them in clear converts them on its first
start, so nobody is logged out. After that an older `server.py` no longer
recognises the sessions: rolling back means everyone signs in again.

An account keeps its newest 50 sessions, and a new login past that ends the
oldest one. `CROWDGPT_SESSIONS_PER_ACCOUNT` changes the number, `0` removes the
limit. `POST /auth/logout` ends the session it is called with, or with
`{"others": true}` every other session of the account.

## Admin authentication

Every `/api/admin/*` endpoint (and `/api/checkpoints`) takes the secret set in
`CROWDGPT_ADMIN_SECRET`. Send it as a header:

```bash
curl -fsS -H "X-Admin-Secret: $CROWDGPT_ADMIN_SECRET" \
  https://node.example/api/admin/clients
# equivalent, for proxies that inject a standard credential:
curl -fsS -H "Authorization: Bearer $CROWDGPT_ADMIN_SECRET" \
  https://node.example/api/admin/clients
```

`?secret=...` still works and is deprecated: a query string is written to every
proxy access log, the operator's browser history, the `Referer` header the page
emits, and shell history. The coordinator's own access log replaces the value
with `<redacted>`, the others don't. A header wins when both are present. If
`CROWDGPT_ADMIN_SECRET` is unset the endpoints reject every call, so an
unconfigured node has no admin surface rather than a guessable one.

## Backup

With the service stopped, copy the state paths listed in [What lives where](#what-lives-where):

```bash
sudo systemctl stop crowdgpt-orchestrator
sudo rsync -a --delete /var/lib/crowdgpt/ /backup/crowdgpt/var-lib/
sudo rsync -a --delete /opt/crowdgpt/checkpoints /opt/crowdgpt/data \
  /opt/crowdgpt/users.json /opt/crowdgpt/orchestrator_node_key.pem \
  /opt/crowdgpt/orchestrator_object_secret /opt/crowdgpt/public_log_salt.txt \
  /backup/crowdgpt/app/
sudo systemctl start crowdgpt-orchestrator
```

For Docker, back up the `crowdgpt-data` volume the same way (with `CROWDGPT_HOME=/data/state`
it holds everything). Copying a live SQLite WAL database can produce an inconsistent
snapshot, so stop the process first.

The node key is identity: restoring it restores the node id.
