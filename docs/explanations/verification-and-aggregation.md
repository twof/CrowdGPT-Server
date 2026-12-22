# Verification and aggregation

This page explains how an uploaded delta becomes part of the global model: the checks each delta
passes alone, the comparison between members of a pool, and the outer optimizer step that applies
the result. Earlier design notes on the sparse wire format are in [Sparse deltas](sparse-deltas.md).
Byte layouts and status codes are in [Client protocol](../reference/client-protocol.md).

## The pipeline

```mermaid
flowchart TD
    U["upload: /fl/submit or<br/>/fl/submit/init, chunk, finalize"] --> SL{"upload slot free<br/>within 60 s?"}
    SL -- no --> E503["503 Server busy"]
    SL -- yes --> V["process_decompressed_payload:<br/>checks in a fixed order"]
    V -- "NaN/Inf or norm way too large" --> BAN["400 + /24 subnet banned 24 h"]
    V -- "bad ticket, implausible loss,<br/>too fast, wrong format" --> REJ["4xx, delta dropped"]
    V -- "quota exceeded, stale round,<br/>pool gone" --> DUP["200 duplicate, delta dropped"]
    V -- ok --> W["write pending_deltas/delta_*.bin<br/>pool.deltas[client]; SQLite submission<br/>credit tokens to the user"]
    W --> MC{"pool complete?<br/>all delivered, or 75 min with 1+ delta"}
    MC -- not yet --> WAIT["wait for other members"]
    MC -- yes --> CC["_run_pool_cross_check"]
    CC -- "1 delta, or members disagree" --> DIS["pool discarded, deltas deleted"]
    CC -- "agree" --> Q["agg_queue (memory + SQLite)"]
    Q --> AP["apply_round_aggregation<br/>(batches of up to 8 pools)"]
    AP -- "per-delta re-check fails" --> DROP["that delta skipped"]
    AP -- "weight norm ratio outside 0.7-1.5" --> REV["step reverted, global_step unchanged"]
    AP -- ok --> STEP["global_step + 1, EMA update<br/>checkpoint every 10 steps"]
    STEP --> PUB["Hugging Face upload<br/>(periodic and at round end)"]
```

## Checks on a single delta

`process_decompressed_payload` validates every upload in this order, before the delta can reach a
pool:

1. **Ticket.** If the client presents a ticket, it must match the task, be unexpired and unused,
   and be issued at most 64 steps (`CROWDGPT_MAX_STALE_STEPS`) before the current step. A missing
   ticket is accepted unless `CROWDGPT_REQUIRE_TASK_TICKET=1`.
2. **Signed receipt** (optional). If the client signs a step receipt with its Ed25519 key, the
   signature, the key pinning, the round and the base weights are checked.
3. **Quotas.** There is a per-client cap per round (off by default) and a per-/24-subnet cap per
   round (500). Over quota, the delta is dropped with a 200 "duplicate" answer, so a client does
   not retry it forever.
4. **Codec.** The server asks for sparse deltas: the largest 6.25 % of entries
   (`CROWDGPT_SPARSE_FRAC`). A dense delta is still accepted under the default
   `CROWDGPT_DENSE_DELTA_POLICY=deprecated` and cut down to the same top-k on arrival. Repeated
   indices are summed, so repeating a coordinate cannot slip past the norm cap.
5. **Finiteness.** Any NaN or Inf in the base delta or the engram rows rejects the upload **and
   bans the sender's /24 subnet for 24 hours**.
6. **Engram rows.** Each row is clipped to an L2 norm of 8.0 and stored as bf16.
7. **Task and round.** The task must exist and belong to the current round.
8. **Training time.** A delta that arrives less than 15 minutes after its ticket gets a 429. The
   exception is a client that reports training with exactly the task's seed, steps and batch size.
9. **Claims.** Steps and tokens are clamped to what the task and the elapsed time allow.
10. **Loss plausibility.** The reported loss must be finite and between 1 and 20.
11. **Norm.** The allowed norm grows with the square root of the step count. A delta above
    max(5000, 3× the allowed norm) is rejected and the subnet banned. A delta merely above the
    allowed norm is scaled down to it.

The delta is then written once to `checkpoints/pending_deltas/`. It is recorded in the pool and as
a SQLite `submissions` row. At this point **the user is credited with the tokens**, before any
comparison with the other members. The leaderboard therefore shows reported work, not verified
work.

## Comparing members: the cross-check

When a pool completes, `_run_pool_cross_check` decides which deltas survive:

- **One delta:** discarded. A single delta is never merged, because nothing vouches for it. Power
  users training solo are the one exception.
- **Two deltas** (the normal case): both are kept only if
  - they use the same delta schema,
  - their step-normalised norm ratio is at most 4 (`CROWDGPT_N2_MAX_NORM_RATIO`),
  - their cosine similarity is at least 0.5 (`CROWDGPT_N2_MIN_COS`).

  Otherwise **both** are discarded. With two members the server cannot tell which one is wrong, so
  neither gets a byzantine flag.
- **Three or more** (only with overflow or larger pools): the two closest deltas form the core. A
  delta farther from both core members than 5× the core distance
  (`CROWDGPT_CROSS_CHECK_THRESHOLD`) is an outlier. It is deleted and its sender flagged. Three
  flags on one /24 subnet ban that subnet for 24 hours.

Distances come from `krum_stream.streaming_pairwise_sq_l2`. It computes them exactly on the sparse
indices, or in streamed chunks for dense data, so two deltas never need to be in memory at once.

Survivors are weighted by their tokens, and their senders' `contributions` count increases. That
count is the basis of the displayed trust score.

### The objective gate that is not active

`solo_check.py` implements a different gate: accept a delta unless it measurably worsens a held-out
loss. The server is configured to prefer it (`CROWDGPT_CROSS_CHECK=objective`). It only runs when
an evaluator is registered through `set_replay_evaluator`, and nothing in this repository registers
one. Every pool therefore falls back to the geometric gate described above
(`CROWDGPT_GATE_FALLBACK="legacy"`, a constant). Setting `CROWDGPT_CROSS_CHECK_ENABLED=0` does
**not** disable that gate.

Despite its name, `solo_check.py` is not the power-user check. "SOLO" there refers to MOSAIC
per-module submissions. The power-user check is `_run_power_solo_check` in `server.py`.

## Applying a pool: the outer step

Training follows the DiLoCo pattern. Clients run many local optimizer steps. The server treats the
average of their deltas as a *pseudo-gradient* and applies it with an outer optimizer.

Aggregation mode is **online** (a constant): each surviving pool is queued when its cross-check
ends. `_drain_online_agg_queue` applies up to 8 queued pools at a time with
`apply_round_aggregation`:

1. **Pool weight.** `min(1, verified tokens / 50 M)` (`CROWDGPT_ONLINE_STEP_TOKENS`): a pool that
   processed 50 M tokens makes one full outer step. Verified tokens are capped at what the task
   could have produced.
2. **Staleness damping.** A pool trained on weights `lag` steps old is scaled by
   `1 / (1 + lag/32)` (`CROWDGPT_STALE_DAMP_HALF_STEPS`).
3. **Per-delta re-check.** The delta is re-read and its norm recomputed. It is skipped if that norm
   is not within 0.8–1.25× the norm in its header. It is clipped at 12000
   (`CROWDGPT_MAX_DELTA_APPLY_NORM`) and scaled by its optimizer step count relative to the task
   (clamped to [0.5, 2]).
4. **Nesterov step.** The server learning rate is 0.7 (`CROWDGPT_SERVER_LR`), cosine-decayed to
   5 % over 50 000 steps. Outer momentum is 0.5 on the trunk and 0 on the token embeddings. The
   velocity buffer is a memory-mapped file, `checkpoints/outer_momentum.f32`, so momentum survives
   restarts without holding another 2.6 GB in RAM. The update streams through the weights in bands
   of 4 M parameters, under `weights_lock`.
5. **Anti-halving safeguard.** The step is reverted if it changes the weight norm by more than
   −30 % or +50 %. The weights are restored from the snapshot taken before the step, the momentum
   is zeroed and `global_step` does not advance.
6. **Engram.** The engram rows get a plain SGD update (no momentum), with each row re-clipped.
7. **Anchor (optional).** With `CROWDGPT_ANCHOR_FACTORY` and `CROWDGPT_ANCHOR_EVERY` set, the
   server also takes one full-model gradient step of its own every N steps (`anchor_runtime.py`).
8. **Bookkeeping.** `global_step` increases by one, `global_state.json` is saved, and the weight
   EMA (`ema_weights.f32`, decay 0.95) is updated. Every 10 steps a checkpoint is written.

### After a restart

The aggregation queue is mirrored in SQLite:

- pools still `queued` when the server stopped are applied after the restart;
- a batch that was `applying` is **dropped, not replayed**, because the saved weights may already
  contain part of it.

## The loss ratchet

`CROWDGPT_LOSS_CHECK_MODE=log|enforce` can send a candidate model to an external evaluator
(`CROWDGPT_LOSS_CHECK_URL`). It then rejects the step if the held-out loss got worse. The ratchet
is wired into the round-mode branch of the round watchdog only. In online mode it never runs, and
turning it on also turns off the periodic checkpoints. See [Known gaps](known-gaps.md).

## Publishing the result

- **Checkpoints:** fp32 `checkpoints/model_step_<N>.bin` and `engram_step_<N>.bin` every 10 steps,
  hard-linked as `model_latest.bin` and `engram_latest.bin`. Only the newest is kept by default.
- **Hugging Face:**
  - `model_bf16.safetensors` and `engram_bf16.safetensors` when the published model is 20 or more
    steps behind (at most every 25 minutes), and at every round end;
  - fp32 copies every 24 h and the EMA every 6 h;
  - each upload records the revision, so tasks can point clients at it.
- **Clients:** a task gives the newest Hugging Face revision within 128 steps of the pool's base
  step (`CROWDGPT_HF_STALE_STEPS`). If there is none, the server streams a bf16 snapshot itself.
