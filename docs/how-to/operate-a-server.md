# How to operate a running server

Recipes for common operator tasks on a deployed coordinator. Each one uses the admin API. Every
route and parameter is listed in [HTTP API](../reference/http-api.md#operator-api).

All examples assume:

```bash
export NODE=https://node.example          # or http://127.0.0.1:5006 on the host
export ADMIN="X-Admin-Secret: $CROWDGPT_ADMIN_SECRET"
```

Send the secret as a header. `?secret=` still works but ends up in proxy logs and shell history.

## See what the server is doing

```bash
curl -s $NODE/health                                   # up, round, aggregating?
curl -s $NODE/fl/round_status | python3 -m json.tool   # round timing, pools, refusals
curl -s -H "$ADMIN" $NODE/api/admin/clients            # who is connected, in which pool
curl -s -H "$ADMIN" $NODE/api/chunk_state              # dataset position, pools
curl -s -H "$ADMIN" $NODE/api/admin/disk               # disk use by area
curl -s "$NODE/api/public_log?limit=50"                # recent events
```

The `refusals` block of `/fl/round_status` counts why clients were turned away (version, bans,
codec). Check it first when clients report that they get no work.

## End the current round early

```bash
curl -s -X POST -H "$ADMIN" "$NODE/api/admin/force_round_end?minutes=10"
```

The round ends within 30 seconds after the given time. Pools with at least one delta complete,
everything else is dropped. To cancel before then:

```bash
curl -s -X DELETE -H "$ADMIN" $NODE/api/admin/force_round_end
```

## Require a newer client version

```bash
curl -s -X POST -H "$ADMIN" "$NODE/api/admin/force_update?min_version=4.36&end_round=true"
```

Older clients get 426 on `/fl/task` and are told to update. With `end_round=true` the current
round also ends now, so no old client keeps training. The setting is saved in
`checkpoints/min_client_version.json` and survives restarts. Pass an empty `min_version` to
remove it.

## Ban an abusive user

```bash
curl -s -X POST -H "$ADMIN" \
  "$NODE/api/admin/ban_user?user_id=<uuid>&reason=spam&hours=0&ban_ip=true"
```

This suspends the account (`hours=0` is permanent), ends its sessions, bans the /24 of its last
address, and removes its pending deltas and forming-pool seats. Find the uuid in
`/api/admin/clients` or on the leaderboard.

To ban an address without an account:

```bash
curl -s -X POST -H "$ADMIN" "$NODE/api/admin/ban_ip?ip=203.0.113.7&reason=flood&hours=24"
```

Review and lift bans:

```bash
curl -s -H "$ADMIN" $NODE/api/admin/bans
curl -s -X POST -H "$ADMIN" "$NODE/api/admin/unban_user?user_id=<uuid>"
curl -s -X POST -H "$ADMIN" "$NODE/api/admin/clear_subnet_bans?subnet=203.0.113.0/24"
```

**Bans are kept in memory only.** A restart lifts every ban, and a banned user can then log in
again. After a restart, repeat the bans you want to keep.

## Clear byzantine flags after a false alarm

```bash
curl -s -X POST -H "$ADMIN" "$NODE/api/admin/clear_byzantine_flags?client_key=user:<uuid>"
```

Without `client_key`, every user's flags and every subnet's flag count are cleared.

## Let a trusted volunteer train alone

```bash
curl -s -X POST -H "$ADMIN" "$NODE/api/admin/power_user?username=alice&enabled=true&note=lab+GPU"
```

A power user who finds no pool starts training alone at once. Their deltas skip the pairwise
check and are applied with weight `CROWDGPT_POWER_SOLO_WEIGHT`. Revoke with `enabled=false`. List
power users with `GET /api/admin/power_users`.

## Remove a stuck pool

```bash
curl -s -H "$ADMIN" $NODE/api/admin/clients     # find the pool id
curl -s -X POST -H "$ADMIN" "$NODE/api/admin/dissolve_pool?pool_id=<pool id>"
```

The members are freed and match again on their next poll. The pool's deltas are deleted.

## Roll the model back

To a local checkpoint:

```bash
curl -s -H "$ADMIN" $NODE/api/checkpoints                       # available steps
curl -s -X POST -H "$ADMIN" "$NODE/api/admin/reload?step=-1"    # -1 = model_latest.bin
```

Only one step checkpoint is kept by default (`CROWDGPT_MAX_CHECKPOINTS=1`). To roll back further,
restore a published revision from Hugging Face:

```bash
curl -s -X POST -H "$ADMIN" "$NODE/api/admin/restore_from_hf?revision=<commit sha>"
```

Both reset the outer momentum, the EMA and the loss ratchet. `reload` refuses with 409 while a
round is closing; retry a minute later.

## Publish to Hugging Face now

```bash
curl -s -X POST -H "$ADMIN" $NODE/api/admin/push_hf
```

Normally the server publishes on its own, when it is 20 steps behind and at every round end. This
forces an upload, for example before a planned downtime.

## Send a password reset link by hand

When SMTP is not configured, or a volunteer's mail does not arrive:

```bash
curl -s -X POST -H "$ADMIN" "$NODE/api/admin/password_reset?username=alice"
```

The answer contains `reset_url`, valid for 30 minutes. Send it to the volunteer through a channel
you trust.

## Stop and start safely

Stop with SIGTERM (`systemctl stop`, `docker compose stop`), not SIGKILL. On SIGTERM the server
writes the weights, accounts and dataset position (about 4 GB for v1.6). A killed server loses the
updates applied since its last checkpoint, at most 9 steps.

At startup:

- Uploads in progress are discarded; clients upload again.
- The open round and its pools are restored, so training clients keep their tasks.
- Check the `📁 State directory` line in the log. If it is not the directory you expect, stop at
  once: the server is running with a fresh model.
