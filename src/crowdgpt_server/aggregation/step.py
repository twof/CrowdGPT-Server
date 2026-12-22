"""One aggregation: applies the deltas of the pools that are ready to the global model."""
import gc
import logging
import math
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Tuple

from crowdgpt_server.aggregation.anchor import Anchor
from crowdgpt_server.aggregation.apply import apply_base_deltas
from crowdgpt_server.aggregation.budget import RoundBudget
from crowdgpt_server.aggregation.momentum import OuterMomentum
from crowdgpt_server.aggregation.weighting import (round_ref_steps, server_lr, stale_pool_scale, step_scale,
                                                   verified_tokens)
from crowdgpt_server.deltas.engram import apply_engram_tails
from crowdgpt_server.deltas.files import (any_sparse, delta_opt_steps, pool_delta_stats, pool_token_count,
                                          read_metadata, stored_norm)
from crowdgpt_server.krum_stream import open_delta
from crowdgpt_server.model.average import WeightAverage
from crowdgpt_server.model.checkpoints import Checkpoints
from crowdgpt_server.model.snapshots import WeightSnapshots
from crowdgpt_server.model.state import ModelState
from crowdgpt_server.outer_step import streaming_scales
from crowdgpt_server.pools.lag import PoolLag

log = logging.getLogger(__name__)


def _discard(path: str) -> None:
    try: os.remove(path)
    except Exception: pass


def _discard_all(pools: List[dict]) -> None:
    for pool in pools:
        for path, _weight in pool.get("deltas", []): _discard(path)


@dataclass
class _Checked:
    """What validation made of the deltas of one step."""
    accepted: List[tuple] = field(default_factory=list)     # (pool id, path, weight in pool, delta, total scale, pool weight)
    rejected: int = 0
    clipped: int = 0
    step_scales: List[float] = field(default_factory=list)
    step_scaled: int = 0
    legacy_steps: int = 0                                   # deltas that do not say how many steps they took
    n_refs: List[int] = field(default_factory=list)         # optimizer steps expected of each pool


@dataclass(kw_only=True)
class AggregationStep:
    """In online mode `run` is called from the per-pool completion threads, one batch at a time
    (see AggregationQueue); in round mode, once at the end of the round."""
    model: ModelState
    model_size: int
    config: dict
    engram_buckets: int
    fl_config: dict
    cross_check: dict
    harden: dict

    momentum: OuterMomentum
    budget: RoundBudget
    anchor: Anchor
    lag: PoolLag
    snapshots: WeightSnapshots
    checkpoints: Checkpoints
    average: WeightAverage
    publog: Any

    # Lock hierarchy: shard_lock -> weights_lock. Never take shard_lock while holding weights_lock.
    shard_lock: Any
    weights_lock: Any
    stats_lock: Any

    online: bool
    step_tokens: int            # tokens per 1.0 of pool weight; 0 = the budget's estimate
    stale_half_steps: float     # a pool this many updates behind counts half
    checkpoint_every: int       # online mode: updates between two checkpoints
    evict_below_gb: float       # online mode: free memory below which the momentum buffer is dropped from it

    mem_guard: Callable[[float, str], bool]
    available_gb: Callable[[], float]
    trim_heap: Callable[[], Any]

    def run(self, ready_pools: List[dict]) -> None:
        if not ready_pools:
            log.warning("⚠️ No pool results to aggregate"); return
        lr = server_lr(self.model.step, self.fl_config)
        wd = self.fl_config["WEIGHT_DECAY"]
        cap = self.fl_config["MAX_DELTA_APPLY_NORM"]
        mxn = self.fl_config["MAX_WEIGHT_NORM"]
        n_ref = round_ref_steps(self.cross_check.get("TARGET_LOCAL_STEPS"), self.cross_check)
        step_before = self.model.step
        n_pools = len(ready_pools)
        pool_w = self._pool_weights(ready_pools, step_before)
        if sum(pool_w) <= 0.0:
            log.warning("⚖️ Round weight budget exhausted (pw_total=0); skipping update without mutating weights or step")
            _discard_all(ready_pools)
            return
        log.info(f"🧮 Merging {n_pools} pool result(s) "
                 f"(lr={lr:.4f}, pool_w={[round(x, 4) for x in pool_w]}, wd={wd}, "
                 f"delta_cap={cap}, max_norm={mxn}, targetOptSteps={n_ref or 'legacy'})")
        if not self._has_memory(ready_pools):
            _discard_all(ready_pools)
            return
        mom = self.momentum.beta()
        wte_end = self.momentum.wte_end
        wte_mom = self.momentum.wte_beta() if wte_end > 0 else mom
        grad_buf = self.momentum.buffer() if (mom > 0 or wte_mom > 0) else None
        if grad_buf is None:
            mom = 0.0; wte_mom = 0.0
        # Validate deltas before mutating the weights or outer momentum so an all-rejected
        # batch never shifts weights, decays velocity, or advances the step.
        t_agg0 = time.monotonic()
        checked = self._check(ready_pools, pool_w, n_ref, cap)
        if not checked.accepted:
            self.publog.event("agg_skipped", reason="all_rejected", rejected=checked.rejected)
            log.warning(f"⚠️ All {checked.rejected} delta(s) rejected; skipping update without mutating weights or step")
            return
        # Exact fractional DiLoCo step applied by this call (1.0 in round mode; applied pool weight
        # in online mode). Scaling momentum continuously (beta ** dt, carry *= dt) preserves the
        # multi-step DiLoCo time constant and cuts online single-pool noise by ~4x.
        applied_pw = sum(pw * weight for _pid, _path, weight, _df, _eff, pw in checked.accepted)
        step_fraction = min(1.0, max(0.0, applied_pw)) if self.online else 1.0
        decoupled_wte = (grad_buf is not None and wte_end > 0 and abs(wte_mom - mom) > 1e-9)
        oscale = streaming_scales(lr=lr, momentum=mom, step_fraction=step_fraction) if mom > 0 or decoupled_wte else None
        wte_oscale = streaming_scales(lr=lr, momentum=wte_mom, step_fraction=step_fraction) if decoupled_wte else None
        t_val = time.monotonic() - t_agg0
        t_base0 = time.monotonic()
        t_eng = 0.0
        lags = []
        try:
            pre_norm, norm, total_applied, total_tokens, engram_specs = apply_base_deltas(
                self.model.weights, grad_buf, checked.accepted, self.model_size, lr, wd, applied_pw,
                mom, wte_mom, wte_end, oscale, wte_oscale, state=self.momentum, lock=self.weights_lock,
            )
            t_base = time.monotonic() - t_base0
            with self.weights_lock:
                if not self._norm_is_sane(pre_norm, norm, step_before):
                    self._revert(step_before, grad_buf)
                    return
                if norm > mxn:
                    self.model.weights.mul_(mxn / norm)
                    log.warning(f"⚠️ Weight norm {norm:.2f} clipped to {mxn}")
                if engram_specs and self.model.engram_weights is not None:
                    _t_eng0 = time.monotonic()
                    apply_engram_tails(
                        engram_specs, int(self.config.get("engramDim", self.config["dim"])), self.engram_buckets,
                        self.harden["ENGRAM_ROW_NORM_MAX"], lr, self.harden["ENGRAM_FULL_TRUST_WEIGHT"], self.model.engram_weights,
                    )
                    t_eng = time.monotonic() - _t_eng0
                    gc.collect(); self.trim_heap()
                anchored = self.anchor.take(self.model.step + 1)
                with self.stats_lock: self.model.step += 1
                try:
                    lags = self.lag.note(ready_pools, {v[0] for v in checked.accepted}, step_before, step_fraction)
                except Exception as e:
                    log.warning(f"⚠️ pool lag not recorded: {e}")
                if self.online:
                    # Credit round weight only once validation and the norm guard both pass.
                    self.budget.spent += applied_pw
            # Release stale snapshot under shard_lock (<0.1 ms, strictly AFTER releasing weights_lock),
            # then persist state and run disk-streamed EMA outside BOTH locks (serialized by AggregationQueue)
            # so HTTP /fl/task, pool activation, and /fl/submit/finalize never stall.
            with self.shard_lock:
                self.snapshots.release()      # stale by construction; rebuilt on demand
            self.checkpoints.save_state()
            self.average.update(step_fraction, self.model.step)
        finally:
            for _pid, path, *_rest in checked.accepted: _discard(path)
            if grad_buf is not None and (not self.online or self.available_gb() < self.evict_below_gb):
                self.momentum.evict()
            gc.collect(); self.trim_heap()
        if anchored:
            self.publog.event("anchor_step", step=self.model.step, loss=self.anchor.last_loss,
                              every=anchored, rounds=self.anchor.rounds)
            log.info("⚓ Anchor step %d: full-model step on the true loss every %d rounds "
                     "(loss %.4f)", self.anchor.rounds, anchored, self.anchor.last_loss)
        self.publog.event(
            "aggregation", step=self.model.step, pools=n_pools, applied=total_applied, rejected=checked.rejected,
            clipped=checked.clipped, tokens=total_tokens, norm=norm, lr=lr,
            poolWeights=[round(x, 4) for x in pool_w], stepScales=sorted(set(checked.step_scales)),
            poolNRefs=checked.n_refs,
            stepScaled=checked.step_scaled, legacySteps=checked.legacy_steps, maxDeltaApplyNorm=cap,
            outerMomentum=mom, wteOuterMomentum=wte_mom, stepFraction=round(step_fraction, 4),
            outerDecay=round(oscale.get("decay", 0.0), 5) if oscale else 0.0,
            poolLag=[l for l, _o in lags],
            poolLagOuter=[round(o, 3) if o is not None else None for _l, o in lags])
        # The single number that decides whether learning is fast or slow: how much of ||W|| the
        # update actually moved. 0.3%/round over 3h is what v1.5 was doing; the LR is the knob.
        drel = ((norm - pre_norm) / pre_norm) if pre_norm > 0 else 0.0
        self.budget.seen += total_tokens
        log.info(f"✅ SGD step {self.model.step}: applied {total_applied}, rejected {checked.rejected}, "
                 f"tokens={total_tokens:,}, norm={norm:.2f}, moved={drel * 100:+.4f}% of ||W||, "
                 f"lr={lr:.4f}, clipped={checked.clipped}/{total_applied}, "
                 f"step_scaled={checked.step_scaled}, legacy_steps={checked.legacy_steps}, "
                 f"elapsed={time.monotonic() - t_agg0:.1f}s (val={t_val:.1f}s base={t_base:.1f}s eng={t_eng:.1f}s)"
                 + (f", pool_lag={[l for l, _o in lags]}" if lags else "")
                 + (f", outer_momentum={mom} (wte={wte_mom}, dt={step_fraction:.4f}, decay={oscale.get('decay', 0.0):.5f}, x{oscale.get('factor', 1.0):.3f} update)" if oscale else ""))
        if self.harden["LOSS_CHECK_MODE"] == "off":
            # A checkpoint is 2.6 GB of model + 1.4 GB of engram.  Writing it per update would be
            # ~4 GB every few minutes in online mode; every `checkpoint_every` updates keeps the
            # rollback point fresh without thrashing the disk.
            if not self.online or self.model.step % self.checkpoint_every == 0:
                self.checkpoints.save_step()
        gc.collect(); self.trim_heap()

    def _pool_weights(self, pools: List[dict], step: int) -> List[float]:
        """A3: weight pools by the tokens their merged delta represents instead of 1/n_pools.
        Unknown counts count as one average pool so a pool is never silently dropped."""
        raw_tokens = [pool_token_count(pool) for pool in pools]
        if not self.online:
            known = [t for t in raw_tokens if t > 0]
            if sum(raw_tokens) <= 0: return [1.0 / len(pools)] * len(pools)
            fill = max(1, int(sum(known) / len(known)))
            filled = [t if t > 0 else fill for t in raw_tokens]
            total = float(sum(filled))
            return [t / total for t in filled]
        if self.step_tokens > 0:
            # Fixed DiLoCo token step unit (opt-in via CROWDGPT_ONLINE_STEP_TOKENS): bound
            # each pool's tokens by its server-assigned work budget (target_steps * target_bs
            # * maxSeqLen) so inflated client-reported tokensProcessed cannot inflate dt.
            unit = float(self.step_tokens)
            seq = int(self.config.get("maxSeqLen") or 2048)
            tokens = [verified_tokens(pool, cross_check=self.cross_check, max_seq_len=seq) for pool in pools]
            weights = [min(1.0, (t / unit) if t > 0 else (1.0 / unit)) for t in tokens]
        else:
            # Default adaptive round-EMA denominator + ROUND_WEIGHT_BUDGET cap (preserves
            # existing SERVER_LR scale while fractional-step momentum fixes noise/decay).
            unit = max(1.0, self.budget.estimate)
            weights = [(t / unit) if t > 0 else (1.0 / unit) for t in raw_tokens]
        for i, pool in enumerate(pools):
            scale = stale_pool_scale(pool.get("weight_step"), step, self.stale_half_steps)
            if scale < 0.9999: weights[i] *= scale
        if self.step_tokens <= 0:
            # Legacy adaptive mode: cap the round's total weight against ROUND_WEIGHT_BUDGET.
            want = float(sum(weights))
            left = max(0.0, self.budget.limit - self.budget.spent)
            if want > left and want > 0:
                shrink = left / want
                weights = [w * shrink for w in weights]
                log.warning(f"⚖️ Round weight budget: requested {want:.4f}, "
                            f"left {left:.4f} → pools scaled by {shrink:.4f}")
        return weights

    def _has_memory(self, pools: List[dict]) -> bool:
        # A sparse delta is scattered straight into the resident weights, so the aggregation needs
        # a buffer for one 8 MB block, not for a 1.3 GB fp32 vector per peer.  Asking for 1.5 GB
        # anyway turns a healthy small VPS into "Round advances WITHOUT model update" — the one
        # failure this guard causes more often than it prevents.
        dense = any(pool.get("deltas") and not any_sparse(pool["deltas"], self.model_size) for pool in pools)
        need = 1.5 if dense else 0.4
        if self.mem_guard(need, "pool aggregation"): return True
        self.publog.event("agg_skipped", reason="memory", needGB=need, availGB=round(self.available_gb(), 2))
        log.error("❌ Skipping aggregation — memory pressure. Round advances WITHOUT model update.")
        return False

    def _check(self, pools: List[dict], pool_w: List[float], n_ref: int, cap: float) -> _Checked:
        """Open every delta and work out its scale. A delta that cannot be trusted is deleted."""
        out = _Checked()
        for pool, pw in zip(pools, pool_w):
            pool_id = pool["pool_id"]
            target = pool.get("target_steps")
            if target:
                pool_n_ref = round_ref_steps(target, self.cross_check) or n_ref
            else:
                pool_n_ref = int(pool_delta_stats(pool.get("deltas", [])).get("optimizerSteps") or 0) or n_ref
            out.n_refs.append(pool_n_ref)
            for path, weight in pool["deltas"]:
                opened = self._open(path)
                if opened is None:
                    out.rejected += 1
                    _discard(path)
                    continue
                md, dnorm, df = opened
                scale = (cap / dnorm) if (dnorm > cap > 0) else 1.0
                if scale < 1.0:
                    out.clipped += 1
                    log.warning(f"⚠️ Delta cap tripped for {path}: ‖δ‖={dnorm:.1f} > cap={cap:.1f}; scaled by {scale:.4f}")
                if delta_opt_steps(md) is None:
                    by_steps = 1.0
                    out.legacy_steps += 1
                else:
                    by_steps = step_scale(pool_n_ref, md)
                    if by_steps != 1.0: out.step_scaled += 1
                out.step_scales.append(round(by_steps, 4))
                out.accepted.append((pool_id, path, weight, df, pw * weight * by_steps * scale, pw))
        return out

    def _open(self, path: str) -> Optional[Tuple[dict, float, Any]]:
        """The delta's metadata, norm and contents, or None if they do not add up."""
        md = read_metadata(path)
        if md is None:
            log.error(f"🚨 REJECTING {path}: metadata missing/corrupt"); return None
        dnorm = float(md.get("delta_norm", 0.0))
        if not math.isfinite(dnorm) or dnorm <= 0:
            log.error(f"🚨 REJECTING {path}: delta_norm={dnorm}"); return None
        try:
            df = open_delta(path, self.model_size)
            actual_norm = stored_norm(path, self.model_size)
        except Exception as e:
            log.error(f"🚨 REJECTING {path}: open_delta failed: {e}"); return None
        if actual_norm <= 0:
            log.error(f"🚨 REJECTING {path}: actual norm=0 or NaN/Inf"); return None
        ratio = actual_norm / dnorm
        if ratio < 0.8 or ratio > 1.25:
            log.error(f"🚨 REJECTING {path}: metadata={dnorm:.2f} vs actual={actual_norm:.2f}"); return None
        return md, dnorm, df

    def _norm_is_sane(self, before: float, after: float, step: int) -> bool:
        if before <= 0 or after <= 0: return True
        ratio = after / before
        if ratio < 0.70 or ratio > 1.50:
            self.publog.event("aggregation_reverted", step=step, norm_before=before, norm_after=after, ratio=ratio)
            log.error(f"🚨🚨 AGGREGATION SANITY FAIL: norm {before:.1f} → {after:.1f} (ratio={ratio:.3f}). Reverting, NOT advancing step.")
            return False
        log.info(f"✅ Norm sanity: {before:.1f} → {after:.1f} (ratio={ratio:.3f})")
        return True

    def _revert(self, step: int, grad_buf) -> None:
        """Go back to the weights of `step`, or else to the last checkpoint. The caller holds weights_lock."""
        reverted_step = step
        saved_step = self.checkpoints.saved_step
        if self.online and saved_step != step and self.snapshots.restore(step):
            log.warning(f"↩️ Restored exact pre-step weights from disk snapshot (step {step})")
        elif self.checkpoints.load_model() and self.checkpoints.load_engram():
            saved_step = self.checkpoints.saved_step
            if saved_step is not None and saved_step < step:
                reverted_step = int(saved_step)
                log.warning(f"↩️ Disk checkpoint is from step {reverted_step}; syncing global_step {step} → {reverted_step}")
        else:
            log.error("🚨 Revert reload FAILED; in-memory weights still contain the discarded round")
        if grad_buf is not None:
            # The round was discarded, so its velocity is invalid: reset to zero.
            grad_buf.zero_()
            log.warning("Outer momentum buffer reset after revert")
        with self.stats_lock: self.model.step = reverted_step
