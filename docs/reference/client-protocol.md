# Client protocol

What the CrowdGPT client sends to the server and what it gets back on the training routes. The
client itself lives in the [client repository](https://github.com/Vxtzq/CrowdGPT). The reasons
behind these rules are in [Matchmaking and pools](../explanations/matchmaking-and-pools.md) and
[Verification and aggregation](../explanations/verification-and-aggregation.md).

## Request headers read on `GET /fl/task`

| Header | Meaning |
|---|---|
| `Authorization: Bearer <token>` | Session. Changes the client key from `ip:<addr>` to `user:<uuid>`. |
| `X-Client-Device` | Device id (`[A-Za-z0-9_-]`, ≤ 32 characters). Gives the key the suffix `:dev:<id>`. |
| `X-Client-Version` | Client version, compared against the minimum. |
| `X-Client-Backend` | `cuda`, `rocm`, `directml`, `cpu`, … |
| `X-Client-Autocast` | `bf16` or `fp32` |
| `X-Client-Optim`, `X-Client-Optim-Can-Fp32`, `X-Client-Optim-Can-8bit` | Optimizer and the optimizers it can run |
| `X-Client-Gpu-Name`, `X-Client-Compute-Cap`, `X-Client-Vram-Gb` | Hardware. The compute capability is inferred from the name when missing. |
| `X-Client-Tokens-Per-Sec[-Bf16\|-Fp32]` | Measured throughput, used to cap steps and for rescue seats |
| `X-Client-Batch-Size`, `X-Client-Batch-Size-Declared` (v1.7: `-V17` variants) | Batch size |
| `X-Client-Oom-Downscales` | Out-of-memory downscales so far |
| `X-Client-Compiled` | `torch.compile` in use |
| `X-Client-Target-Lr`, `X-Client-Target-Warmup` | The client supports a server-set learning rate and warmup |
| `X-Client-Delta-Codec` | `sparse` when the client uploads sparse deltas |
| `X-Client-Engram`, `X-Client-Engram-Codec` | Engram support (`0` = none) and codec (`q4` or `bf16`) |
| `X-Client-Model-Versions` | Model versions supported (v1.7 requires `v1.7`) |
| `X-Client-DeltaNet-Kernel` | v1.7: `fla` or `torch` |
| `X-Client-Pubkey` | 64 hex: Ed25519 key for signed receipts |
| `CF-Connecting-IP`, `X-Forwarded-For`, `CF-IPCountry` | Believed only from `CROWDGPT_TRUSTED_PROXIES` |

## Answers from `GET /fl/task`

Gates are checked in this order. The first one that applies decides the answer.

| Condition | Status | Body / headers |
|---|---|---|
| Round is closing | 200 | `{"status":"wait","message":"Server aggregating"}`, `X-Status: wait` |
| Banned key, suspended account or blacklisted subnet | 403 | `detail` names the reason |
| Below the minimum client version, or no version header (with `CROWDGPT_BLOCK_UNVERSIONED=1`) | 426 | `{"status":"update_required","minVersion":…}`, `X-Status: update` |
| Sparse codec required (only with `CROWDGPT_DENSE_DELTA_POLICY=reject`) | 426 | `X-Required-Codec: sparse` |
| q4 engram required (only with `CROWDGPT_ENGRAM_CODEC_POLICY=reject`) | 426 | `X-Required-Engram-Codec: q4` |
| v1.7 server, client lacks v1.7 | 426 | `X-Required-Model-Version` |
| Free disk below 10 GiB | 200 | wait, "Server storage full" |
| Within 120 s after a round end | 200 | wait, "Aggregating, wait Ns" |
| Less than 15 min left in the round (not in a training pool) | 200 | wait, "Round N closes in …" |
| Dataset not ready | 200 | wait, "Waiting for dataset chunks" |
| In a forming pool | 200 | `{"status":"wait","message":"Matching pool (n/2)","poolId","poolFill","poolSize"}`, headers `X-Status: wait`, `X-Pool-Id`, `X-Pool-Fill` |
| Weight streaming disabled and `skip_weights` not set | 200 | wait |
| In a training pool | 200 | the task (below), headers `X-Task-Id`, `X-Round`, `X-Global-Step`, `X-Pool-Id` |

## The task

With `skip_weights=true` the task is JSON. Otherwise the body is a binary stream: a 4-byte
little-endian length, the same JSON, then the flat bf16 model weights and the engram weights
(or fp16 when `format` is not `bf16`).

| Field | Contents |
|---|---|
| `taskId` | `round_<round>_<poolId>` |
| `globalStep`, `currentRound`, `createdAt` | Step of the weights handed out, round, activation time (ms) |
| `modelVersion`, `modelSize`, `engramParams`, `modelConfig`, `weightFormat` | The model |
| `datasetConfig` | `repoId`, `chunkIdx`, `totalChunks`, `subChunkSize`, `epoch`, `tokensPerSample`, `tokenBytes` |
| `shardConfig` | `shardId` (= pool id), `slot` (member index), `total` (members) |
| `roundConfig` | `maxHours`, `targetDurationHours` |
| `crossCheck` | `enabled`, `cohortSize`, `cohortPosition`, `targetSeed`, `targetLocalSteps`, `targetBatchSize`, `targetAccumSteps`, `targetAutocast`, `targetOptimizer`, `targetLr`, `targetWarmupSteps`, `targetDeltaNetKernel` (v1.7), `deadlineInS`, `targetDeltaCodec` (`sparse`), `targetSparseFrac`, `targetEngramCodec`, `harmonizeMode`, `instruction` |
| `ticket` | `ng-ticket-1`: ids, nonce, round, task, pool, step and token budget, `createdAt`, `expiresAt`, `baseWeights`, Ed25519 `signature`, `publicKey` |
| `weights` | `{"source":"huggingface","repo","revision","step","files":{…url,size,sha256…}}` when a published revision is within 128 steps of the pool's base step; otherwise `{"source":"coordinator", …}` and the weights follow in the body |

Every member of a pool receives the same values, except `slot` and `cohortPosition`.

## While training

- `GET /fl/heartbeat?taskId=<id>` → `{"status":"ok","task":"active"}` while the pool trains and
  the client is a member, otherwise `"gone"`. A client silent for 15 minutes is removed from its
  pool.
- `POST /fl/task/release?taskId=<id>` → `{"status":"ok","released":true}`, or 409
  `already_submitted`.

## Uploading a delta

**Paths:**

- **Direct:** `POST /fl/submit`, body ≤ 90 MiB, at most 2 in flight per sender.
- **Chunked:**
  1. `POST /fl/submit/init`
  2. `POST /fl/submit/chunk?uploadId&index` for each chunk (≤ 80 MiB each, ≤ 512 chunks,
     ≤ 3 GiB total)
  3. `POST /fl/submit/finalize`

  With `"async": true`, finalize answers 202 and the client polls `GET /fl/submit/status`.
  Finalize is idempotent: a retry gets the stored result.

**Body:** gzip optional (detected by its magic bytes). After decompression the layout is:

```
<u32 little-endian meta_len><meta JSON><base block><engram tail>
```

- **Base block:** dense (`MODEL_SIZE` values in `weightFormat`), or sparse
  (`baseCodec: "sparse"`, `baseBytes` bytes, magic `SPK1` or `SPK2`, bf16 values).
- **Engram tail:** `engramSparseCount` rows of unique bucket indices, `q4` or `bf16` values.

Important metadata fields:

| Field | Meaning |
|---|---|
| `taskId` | The task |
| `ticketId` | The ticket |
| `checksum` | SHA-256 of the payload |
| `weightFormat` | Format of a dense base block |
| `deltaCodec` | `off` or `sparse` |
| `baseCodec`, `baseBytes` | Format and size of the base block |
| `hasEngram`, `engramSparseCount`, `engramCodec` | The engram tail |
| `loss` | Must be finite and in [1, 20] |
| `localSteps`, `optimizerSteps`, `tokensProcessed` | Work claimed (clamped) |
| `crossCheckUsed`, `actualSeed`, `actualSteps`, `actualBatchSize` | What the client actually ran |
| `deltaSchema` | `embproj1` after the embedding-projection switch |
| `receipt`, `receiptSig`, `clientPubkey` | Optional signed receipt |

## Upload answers

| Status | Reason |
|---|---|
| 200 `{"status":"success","globalStep","normalized","round","loss","savedPath"}` | Stored. `normalized: true` means the delta was scaled down to the norm limit. |
| 200 duplicate | Already submitted, quota exceeded, task from an old round, pool gone, not a member, round ended during the upload. Do not retry. |
| 202 `finalizing` | Async finalize running; poll `/fl/submit/status`. |
| 400 | Malformed, missing chunks, checksum mismatch, NaN/Inf (subnet banned), norm far too large (subnet banned), `implausible_loss`, unsupported codec |
| 403 | Banned, not a member of the pool, ticket errors (`ticket_expired`, `ticket_mismatch`, `ticket_task_mismatch`, `ticket_consumed`, `base_weights_changed`), receipt errors |
| 404 | Task expired, unknown upload |
| 409 | Upload not open |
| 413 | Too large: use the chunked path, or the size exceeds a limit |
| 426 | `sparse_delta_required`, `engram_q4_required`, `projection_required` |
| 429 | Too many direct uploads in flight, or submitted sooner than the minimum training time |
| 503 | Round closing (retry next round), no upload slot, disk low |
