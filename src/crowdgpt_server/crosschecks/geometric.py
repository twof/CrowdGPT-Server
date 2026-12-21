"""Compares a pool's deltas with each other: clients that trained on the same data should have moved the same way."""
import logging
import math
from typing import Any, Dict, List

from crowdgpt_server.deltas.files import delta_opt_steps, read_metadata
from crowdgpt_server.krum_stream import open_delta, streaming_pairwise_sq_l2

log = logging.getLogger(__name__)


class GeometricCheck:
    def __init__(self, *, tasks: Dict[str, dict], hardware: Dict[str, dict], stream_steps: Dict[str, int],
                 limits: Dict[str, Any], cross_check: Dict[str, Any], max_norm_ratio: float, min_cos: float):
        self.tasks = tasks                      # task id -> what its clients were asked to do
        self.hardware = hardware
        self.stream_steps = stream_steps        # client key -> step of the weights it downloaded
        self.limits = limits
        self.cross_check = cross_check
        self.max_norm_ratio = max_norm_ratio    # a pair further apart than either of these is discarded
        self.min_cos = min_cos

    def check(self, paths: List[str], model_size: int):
        n = len(paths)
        if n == 0: return [], [], [], []
        if n == 1: return paths, [1.0], [], []
        dfs = []
        unreadable = []
        for p in paths:
            try: dfs.append(open_delta(p, model_size))
            except Exception as e: log.error(f"Cannot open delta {p}: {e}"); unreadable.append(p)
        if len(dfs) < 2:
            if len(dfs) == 1:
                log.warning(f"📥 Cross-check: only 1 readable delta — keeping it, discarding {len(unreadable)}")
                return [dfs[0].path], [1.0], [], unreadable
            return [], [], [], paths
        if len(dfs) == 2:
            toks = [max(1, d.tokens) for d in dfs]
            total = sum(toks)
            weights = [t/total for t in toks]
            log.info(f"📥 Cross-check: 2 deltas (no 3-way possible, no trust)")
            md0 = read_metadata(dfs[0].path) or {}
            md1 = read_metadata(dfs[1].path) or {}
            sc0 = str(md0.get("deltaSchema") or "missing")
            sc1 = str(md1.get("deltaSchema") or "missing")
            if sc0 != sc1:
                log.warning(f"⚠️ Cross-check: mixed delta schema {sc0}/{sc1} — a projected and an "
                            f"unprojected delta can never be merged, DISCARDING BOTH")
                return [], [], [], [d.path for d in dfs] + unreadable
            try:
                dist_sq, bad, sq_norms = streaming_pairwise_sq_l2(dfs, max_ram_bytes=self.limits["KRUM_RAM_BYTES"])
                if bad[0] or bad[1]:
                    log.warning(f"⚠️ Cross-check: NaN/Inf in n=2 cohort — discarding both")
                    return [], [], [], [d.path for d in dfs] + unreadable
                d = math.sqrt(max(0.0, float(dist_sq[0, 1].item())))
                n0 = math.sqrt(max(0.0, float(sq_norms[0].item())))
                n1 = math.sqrt(max(0.0, float(sq_norms[1].item())))
                lo = max(1e-9, min(n0, n1)); hi = max(n0, n1)
                cos = ((n0 * n0 + n1 * n1 - d * d) / (2.0 * n0 * n1)) if n0 * n1 > 0 else 0.0
                s0 = delta_opt_steps(md0) or 0
                s1 = delta_opt_steps(md1) or 0
                # Normalise the magnitude by the optimizer steps each client actually ran. A delta
                # from 4x the steps is legitimately ~2x larger; comparing raw norms would call that
                # divergence. With both step counts known, compare the per-step rates instead, so a
                # version mismatch (same steps, ~5x norm) still fails and a step-count difference
                # does not.
                if s0 > 0 and s1 > 0:
                    r0 = n0 / math.sqrt(s0); r1 = n1 / math.sqrt(s1)
                    norm_ratio = max(r0, r1) / max(1e-9, min(r0, r1))
                else:
                    norm_ratio = hi / lo
                def _seed_pair(md):
                    t = self.tasks.get(md.get("taskId") or "") or {}
                    return (f"{md.get('actualSeed')}/{t.get('targetSeed')} "
                            f"chunk={t.get('chunkIdx')}")
                def _hw_brief(md):
                    hw = self.hardware.get(md.get("nodeKey") or "") or {}
                    return f"{hw.get('backend','?')}/{hw.get('autocast','?')}/{hw.get('optim','?')}"
                log.info(f"🔍 Cross-check n=2: norms=[{n0:.2e}, {n1:.2e}], steps=[{s0},{s1}], "
                         f"norm_ratio={norm_ratio:.3f}, cos={cos:.3f}, distance={d:.3e}; "
                         f"wstep=[{self.stream_steps.get(md0.get('nodeKey'))},"
                         f"{self.stream_steps.get(md1.get('nodeKey'))}]; "
                         f"schema=[{sc0},{sc1}] hw=[{_hw_brief(md0)},{_hw_brief(md1)}]; "
                         f"a: bs={md0.get('actualBatchSize')} opt={md0.get('actualOptimizer')} "
                         f"asteps={md0.get('actualSteps')} seed={_seed_pair(md0)} "
                         f"tok={md0.get('tokensProcessed')}; "
                         f"b: bs={md1.get('actualBatchSize')} opt={md1.get('actualOptimizer')} "
                         f"asteps={md1.get('actualSteps')} seed={_seed_pair(md1)} "
                         f"tok={md1.get('tokensProcessed')}")
                # A raw L2 distance mixes two different failures: a delta with a much smaller
                # norm (a client that ran far fewer steps, or a non-projecting 4.12 next to a
                # projected 4.13) and a delta pointing elsewhere. The first is a scale problem,
                # the second a direction problem. Judge them separately: the step-normalised norm
                # ratio catches the scale mismatch, and the cosine catches divergence without
                # caring about step count or hardware.
                if norm_ratio > self.max_norm_ratio or cos < self.min_cos:
                    log.warning(f"⚠️ Cross-check: 2-client mismatch (norms {n0:.2f}/{n1:.2f}, "
                                f"ratio {norm_ratio:.2f} > {self.max_norm_ratio:.1f} or "
                                f"cos {cos:.3f} < {self.min_cos:.2f}) — DISCARDING BOTH")
                    return [], [], [], [d.path for d in dfs] + unreadable
            except Exception as e:
                log.error(f"n=2 distance check failed: {e}")
                return [], [], [], [d.path for d in dfs] + unreadable
            return [d.path for d in dfs], weights, [], unreadable
        try:
            dist_sq, bad, sq_norms = streaming_pairwise_sq_l2(dfs, max_ram_bytes=self.limits["KRUM_RAM_BYTES"])
        except Exception as e:
            log.error(f"Cross-check distance computation failed: {e}, discarding all {len(dfs)}")
            return [], [], [], [d.path for d in dfs] + unreadable
        good = [i for i in range(len(dfs)) if not bad[i]]
        bad_idx = [i for i in range(len(dfs)) if bad[i]]
        for i in bad_idx: log.warning(f"🚩 Cross-check: NaN/Inf in delta {dfs[i].path}")
        if len(good) < 2:
            log.warning(f"🚩 Cross-check: only {len(good)}/{len(dfs)} good — flagging bad, discarding good")
            return [], [], [dfs[i].path for i in bad_idx] + unreadable, [dfs[i].path for i in good]
        core_i, core_j, core_dist_sq = None, None, float('inf')
        for ai in range(len(good)):
            for bi in range(ai + 1, len(good)):
                i, j = good[ai], good[bi]
                d = float(dist_sq[i, j].item())
                if d < core_dist_sq: core_dist_sq = d; core_i, core_j = i, j
        core_dist = math.sqrt(max(0.0, core_dist_sq))
        min_norm = math.sqrt(max(1.0, min(float(sq_norms[i].item()) for i in good)))
        abs_floor = 0.02 * min_norm
        ratio = self.cross_check["DISTANCE_THRESHOLD_RATIO"]
        threshold = max(ratio * core_dist, abs_floor)
        kept_idx = [core_i, core_j]
        flagged_idx = list(bad_idx)
        for k in good:
            if k == core_i or k == core_j: continue
            d_ik = math.sqrt(max(0.0, float(dist_sq[core_i, k].item())))
            d_jk = math.sqrt(max(0.0, float(dist_sq[core_j, k].item())))
            min_k = min(d_ik, d_jk)
            if min_k > threshold:
                flagged_idx.append(k)
                log.warning(f"🚩 Cross-check outlier: {dfs[k].path} (min_dist_to_core={min_k:.4e} > threshold={threshold:.4e}, core_dist={core_dist:.4e}, floor={abs_floor:.4e})")
            else: kept_idx.append(k)
        if not any(f not in bad_idx for f in flagged_idx):
            log.info(f"✅ Cross-check: all {len(kept_idx)} kept (core_dist={core_dist:.4e}, threshold={threshold:.4e})")
        kept_paths = [dfs[i].path for i in kept_idx]
        flagged_paths = [dfs[i].path for i in flagged_idx]
        toks = [max(1, dfs[i].tokens) for i in kept_idx]
        total = sum(toks)
        weights = [t/total for t in toks] if total > 0 else [1.0/len(kept_idx)]*len(kept_idx)
        return kept_paths, weights, flagged_paths, unreadable
