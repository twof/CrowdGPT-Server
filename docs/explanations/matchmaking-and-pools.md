# Matchmaking and pools

This page explains why the server trains in pools, how it decides which clients belong together,
and what happens to a pool from creation to removal. For the request and response details of
`/fl/task`, see [Client protocol](../reference/client-protocol.md). For the variables named here,
see [Configuration](../reference/configuration.md#matchmaking-pools-and-rounds).

## Why pools

The server cannot check a volunteer's delta against ground truth. Retraining it would cost as much
as the volunteer's own work. So it uses **redundancy**:

- Two clients get *exactly* the same task: the same data chunk, seed, step count, precision,
  optimizer and learning rate.
- They should then produce nearly the same delta.
- If they disagree, at least one is broken or dishonest, and the server keeps neither.

A pool is this unit of redundancy. With the default `CROWDGPT_POOL_SIZE=2`, every pool is a duo.

Redundancy only works if the two runs are numerically comparable. A bf16 run on one GPU generation
and a bf16 run on another drift apart for reasons that have nothing to do with honesty. This is why
most of matchmaking is about hardware compatibility.

## Who a client is

Every request gets a **client key**:

- `user:<uuid>` for a logged-in client.
- `user:<uuid>:dev:<device>` when the client also sends `X-Client-Device`. One account can then
  train on several machines at once.
- `ip:<address>` for an anonymous client.

The client IP comes from the TCP peer. `CF-Connecting-IP` and `X-Forwarded-For` count only when the
peer is inside `CROWDGPT_TRUSTED_PROXIES`, which defaults to localhost.

A pool never holds two keys with the same account **or** the same source IP (the same-actor rule).
Otherwise one person could pair with themselves and pass verification.

## The hardware signature

On each `/fl/task` the server stores what the client reports in its `X-Client-*` headers and builds
a signature: backend, batch-size bucket, precision (`autocast`), optimizer, GPU architecture class,
card class, compute capability, engram support, `torch.compile` flag, and on v1.7 the DeltaNet
kernel.

Some clients are forced to fp32 whatever they ask for:

- DirectML,
- GPUs whose architecture class is pascal, turing, volta, hopper, blackwell_dc or unknown. The
  unknown class covers CPU and unnamed devices.

Two signatures are **compatible** (`_pools_compatible`) when:

1. The backend and the engram flag are equal.
2. The compile flag and the DeltaNet kernel are equal, when both sides report them.
3. The optimizers match after their aliases are normalised, unless either side is `any`.
4. Precision fits, in one direction only:
   - An **fp32 pool accepts anyone.** A bf16 client in an fp32 pool is told to train in fp32.
   - A **bf16 pool accepts only bf16 clients.** With the default `CROWDGPT_POOL_BF16=arch`, those
     clients must also have the same GPU architecture class and compute capability. `strict` also
     requires the same card.

The batch-size bucket is part of the signature but is never compared.

**Starvation fallback.** A client or pool that has waited `CROWDGPT_MATCH_FALLBACK_S` (90 s)
without a strict match may match more loosely: across GPU generations, across 8-bit and fp32 AdamW,
and ignoring the compile flag. The fallback applies only if every party can run fp32 AdamW, because
the loose pool then trains in fp32.

## How a pool is chosen

`_matchmake` runs under `pool_lock` on every `/fl/task` poll:

1. **Existing assignment.** If the client is in a training pool whose task still exists, it gets the
   same task again. If it is in a forming pool with other members, it keeps waiting. If it is alone
   in a forming pool, it is matched again on every poll and may leave for a better pool.
2. **Rescue seat.** If a half-finished training pool has an open seat the client can fill in time,
   the client takes it (see below).
3. **Candidates.** The server considers every other forming pool that admits the client: compatible
   (strictly or by fallback), with room left, and not breaking the same-actor rule.
4. **Ranking.** Strict matches come before fallback matches. Then the same compute capability,
   keeping 8-bit pools 8-bit, fp32 pools before bf16, fuller pools first, and older pools first.
5. **Join or create.** The client joins the best candidate. If that fills the pool, the pool is
   activated. If activation is refused (round about to end, no dataset), the join is undone. If
   there is no candidate, the client creates a new pool, or stays in its solo pool.

**Power users** are accounts an admin has flagged with `POST /api/admin/power_user`. When no pool
completes for them, they start training alone at once. Their solo delta gets only a sanity check
(finite and readable) and is weighted by `CROWDGPT_POWER_SOLO_WEIGHT` (default 1.0).

## Activation: one task for the whole pool

`_activate_pool` turns a full forming pool into a training pool. It fixes:

- **Data:** the next chunk of a shuffled per-epoch permutation of the dataset. One chunk per pool.
- **Steps:** `CROWDGPT_TARGET_LOCAL_STEPS` (500), scaled by the smallest member's VRAM (`vram/8`,
  clamped). That is then capped twice:
  - by throughput: the slowest member must finish within 60 % of the 75-minute pool deadline;
  - by the time left in the round.

  If fewer than 2 optimizer steps fit, the pool is not activated.
- **Precision:** fp32 if any member needs it or the members' GPUs differ, otherwise the pool's
  precision.
- **Optimizer, learning rate, warmup:** the most conservative value every member supports.
- **Seed:** derived from the pool id, the same for every member.
- **Base step:** the current `global_step`, used later to measure staleness.

The pool becomes `training` and gets a task id `round_<n>_<pool id>`. The change is mirrored to
SQLite and appears in the public log as `pool_start`.

## The life of a pool

```mermaid
stateDiagram-v2
    [*] --> forming: _matchmake finds no candidate
    forming --> forming: compatible client joins, still below POOL_SIZE
    forming --> training: reaches POOL_SIZE (activation)
    forming --> training: power user alone (solo)
    forming --> training: 2+ members waiting 30 min (forced activation)
    forming --> [*]: solo too long (30 min bf16, 60 min fp32),<br/>all members silent, same actor, round end, admin

    training --> training: delta accepted, others still training
    training --> training: member leaves, rescue seat opened and taken
    training --> completing: every member delivered
    training --> completing: 75 min passed with >= 1 delta
    training --> completing: round end with >= 1 delta
    training --> [*]: no delta by the deadline, all members gone,<br/>round end with 0 deltas, admin dissolve

    completing --> [*]: cross-check, then queued for aggregation or discarded
```

Timers that drive the transitions, checked every 60 s by the cleanup tick:

| Event | Default | Variable |
|---|---|---|
| A member counts as gone after silence of | 15 min | `IP_TIMEOUT_S` (constant) |
| A solo bf16 pool dissolves after | 30 min | `CROWDGPT_BF16_SOLO_DISSOLVE_S` |
| A solo fp32 (or other) pool dissolves after | 60 min | `CROWDGPT_FP32_SOLO_DISSOLVE_S` |
| A forming pool with 2+ members is activated after | 30 min | `CROWDGPT_FORMING_TIMEOUT_S` |
| A training pool must complete within | 75 min | `CROWDGPT_POOL_COMPLETE_S` |

### Rescue seats

When a member of a duo leaves (it releases the task or goes silent) and the other member is still
training or has delivered, the pool would otherwise end with one delta. One delta cannot be
verified, so it would be thrown away. Instead the server opens a **rescue seat**: the same task,
offered to the next compatible client. That client must:

- have a measured throughput fast enough to finish before the rescue deadline,
- support the same optimizer, learning rate and warmup,
- not break the same-actor rule.

A seat is opened only once per pool, only if the pool is at most 32 steps stale, and only with at
least 15 minutes of round left. It also opens when a pool reaches its deadline with exactly one
delta. Rescue seats replaced the earlier overflow-seat design; see
[Pool overflow proposal](pool-overflow-proposal.md) for its history.

## Rounds and matchmaking

Matchmaking stops handing out new work:

- while the round is closing,
- for 120 s after a round ends,
- when less than `CROWDGPT_ROUND_END_MIN_TRAIN_S + CROWDGPT_ROUND_END_MARGIN_S` (15 min) is left
  in the round. A client already in a training pool still gets its task.

At the round end, forming pools are dropped, and training pools complete with what they have.

## What is persisted

Pool creation, joins, leaves, activation, completion, removal and tickets are mirrored to SQLite, so
the forming and training pools of an open round come back after a restart. Some changes are only in
memory and are lost on restart:

- silent-member evictions,
- dissolves caused by the same-actor rule,
- round-end drops,
- rescue-seat state.

See [Durability and the audit trail](durability-and-audit.md).
