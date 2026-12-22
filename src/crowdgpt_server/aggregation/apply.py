"""Adds the accepted deltas to the weights, one band of parameters at a time."""
import logging
import math
import traceback
from typing import Optional

import torch

from crowdgpt_server.krum_stream import open_base_delta_band_reader

log = logging.getLogger(__name__)

BAND_PARAMS = 4_194_304   # 16 MB fp32 band = 64 x 65536 (exact SPK2 chunk multiple)


def apply_base_deltas(weights: torch.Tensor, grad_buf: Optional[torch.Tensor],
                      validated: list, model_size: int, lr: float, wd: float,
                      applied_pw: float, mom: float, wte_mom: float, wte_end: int,
                      oscale: Optional[dict], wte_oscale: Optional[dict],
                      state=None, lock=None, band_params: int = BAND_PARAMS):
    """Fused single-pass sequential band aggregation of all validated base deltas.

    Accumulates all deltas in a batch into one reusable 16 MB fp32 band buffer outside
    ``lock``, then touches ``weights[b0:b1]`` and disk-backed ``grad_buf[b0:b1]``
    once sequentially (fusing pre-norm, momentum carry/decay, weight decay, update, and
    post-norm). Eliminates N x 40M scattered ``index_add_`` writes directly into the 2.45 GiB
    velocity memmap and keeps peak temporary RAM under ~30 MB. ``state`` is the OuterMomentum that
    ``grad_buf`` belongs to; it remembers whether the embedding part is already zeroed.
    """
    decoupled_wte = (grad_buf is not None and wte_end > 0 and abs(wte_mom - mom) > 1e-9)
    wd_scale = (1.0 - lr * wd * applied_pw) if wd > 0.0 else 1.0
    if grad_buf is not None:
        if not decoupled_wte and "decay" not in oscale:
            log.error("⚠️ outer_step.streaming_scales() missing 'decay' key — deploy the matching outer_step.py! Falling back to zeroing grad_buf.")
        elif decoupled_wte:
            if mom > 0.0 and "decay" not in oscale:
                log.error("⚠️ outer_step.streaming_scales() missing 'decay' key — deploy the matching outer_step.py! Falling back to zeroing grad_buf.")
            if wte_mom > 0.0 and "decay" not in wte_oscale:
                log.error("⚠️ outer_step.streaming_scales() missing 'decay' key — deploy the matching outer_step.py! Falling back to zeroing grad_buf.")

    active_readers = []
    engram_specs = []
    total_applied = 0
    total_tokens = 0
    try:
        for pool_id, path, weight, df, eff, _pw in validated:
            try:
                if weight > 0:
                    reader = open_base_delta_band_reader(df)
                    active_readers.append((reader, eff, pool_id, path))
                    engram_specs.append((path, df, weight, eff))
                total_applied += 1
                total_tokens += df.tokens
            except Exception as e:
                log.error(f"Failed to open band reader for {path} (pool {pool_id}): {e}")
                traceback.print_exc()

        bands = []
        step = max(1, int(band_params))
        for b0 in range(0, model_size, step):
            b1 = min(model_size, b0 + step)
            if decoupled_wte and b0 < wte_end < b1:
                bands.append((b0, wte_end))
                bands.append((wte_end, b1))
            else:
                bands.append((b0, b1))

        max_band = max((b1 - b0 for b0, b1 in bands), default=0)
        acc_full = torch.empty(max_band, dtype=torch.float32) if max_band > 0 else torch.empty(0, dtype=torch.float32)
        pre_norm_sq = 0.0
        norm_sq = 0.0
        wte_was_zeroed = state is not None and state.wte_zeroed

        for b0, b1 in bands:
            cnt = b1 - b0
            acc = acc_full[:cnt]
            acc.zero_()
            if active_readers:
                failed = None
                for i_r, (reader, eff, pool_id, path) in enumerate(active_readers):
                    try:
                        reader.accumulate_band(b0, b1, acc, eff)
                    except Exception as e:
                        log.error(f"Failed to accumulate band [{b0}:{b1}] for {path} (pool {pool_id}): {e}")
                        try:
                            reader.close()
                        except Exception:
                            pass
                        if failed is None:
                            failed = set()
                        failed.add(i_r)
                if failed is not None:
                    active_readers = [r for i_r, r in enumerate(active_readers) if i_r not in failed]

            if grad_buf is None:
                has_mom = False; carry = 0.0; decay = 0.0; w_scale = lr; b_scale = 0.0; zero_g = False
            elif not decoupled_wte:
                has_decay = ("decay" in oscale)
                has_mom = True; carry = oscale["carry"]
                decay = oscale["decay"] if has_decay else 0.0
                w_scale = oscale["weight"]; b_scale = oscale["buffer"]; zero_g = not has_decay
            elif b1 <= wte_end:
                if wte_mom > 0.0:
                    has_decay = ("decay" in wte_oscale)
                    has_mom = True; carry = wte_oscale["carry"]
                    decay = wte_oscale["decay"] if has_decay else 0.0
                    w_scale = wte_oscale["weight"]
                    b_scale = wte_oscale["buffer"] if (has_decay and decay > 0.0) else 0.0
                    zero_g = not has_decay
                else:
                    has_mom = False; carry = 0.0; decay = 0.0
                    w_scale = wte_oscale["weight"]; b_scale = 0.0
                    zero_g = not wte_was_zeroed
            else:
                if mom > 0.0:
                    has_decay = ("decay" in oscale)
                    has_mom = True; carry = oscale["carry"]
                    decay = oscale["decay"] if has_decay else 0.0
                    w_scale = oscale["weight"]
                    b_scale = oscale["buffer"] if (has_decay and decay > 0.0) else 0.0
                    zero_g = not has_decay
                else:
                    has_mom = False; carry = 0.0; decay = 0.0
                    w_scale = oscale["weight"]; b_scale = 0.0; zero_g = True

            if lock is not None:
                lock.acquire()
            try:
                w_slice = weights[b0:b1]
                w_f = w_slice if w_slice.dtype == torch.float32 else w_slice.float()
                pre_norm_sq += float(torch.dot(w_f, w_f).item())
                if has_mom:
                    g_slice = grad_buf[b0:b1]
                    w_slice.add_(g_slice, alpha=carry)
                    if zero_g:
                        g_slice.zero_()
                    else:
                        g_slice.mul_(decay)
                elif zero_g and grad_buf is not None:
                    grad_buf[b0:b1].zero_()
                if wd_scale != 1.0:
                    w_slice.mul_(wd_scale)
                if w_scale != 0.0:
                    w_slice.add_(acc, alpha=w_scale)
                if has_mom and b_scale != 0.0:
                    grad_buf[b0:b1].add_(acc, alpha=b_scale)
                w_f2 = w_slice if w_slice.dtype == torch.float32 else w_slice.float()
                norm_sq += float(torch.dot(w_f2, w_f2).item())
            finally:
                if lock is not None:
                    lock.release()

        del acc_full
        if decoupled_wte:
            state.wte_zeroed = (wte_mom <= 0.0)
        return math.sqrt(max(0.0, pre_norm_sq)), math.sqrt(max(0.0, norm_sq)), total_applied, total_tokens, engram_specs
    finally:
        for reader, _eff, _pid, _path in active_readers:
            try:
                reader.close()
            except Exception:
                pass
