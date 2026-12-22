"""Sparse deltas (SPK1): the largest values of a delta with their positions in the flat model."""
import logging
import math
import struct
from typing import Callable, Optional, Tuple

import numpy as np
import torch

from crowdgpt_server.krum_stream import SPARSE_MAGIC

log = logging.getLogger(__name__)

# The client's `crowd_sparse` sends top-k entries carrying GLOBAL indices into the flat
# server vector.  Storing them as-is is what makes a 100-client, 150 GB deployment fit:
# a dense bf16 delta is MODEL_SIZE * 2 = 1.26 GB, and the old path wrote it twice (a temp
# expansion, then the final copy) — 2.5 GB of disk per submission, per client.  At 2% of
# coordinates the same delta is ~79 MB, written once, and the aggregation scatters it with
# `index_add_` into the weights it already holds.
SPARSE_ENTRY_BYTES = 6            # uint32 index + bf16 value


def encode_sparse_block(idx: torch.Tensor, vals: torch.Tensor, model_size: int) -> bytes:
    """Serialise (indices, values) back to the client's `SPK1` layout."""
    i = idx.detach().to("cpu", torch.int64).numpy().astype(np.uint32)
    v = vals.detach().to("cpu", torch.bfloat16).view(torch.int16).numpy().astype(np.uint16)
    return (SPARSE_MAGIC + struct.pack('<II', int(i.size), int(model_size))
            + i.tobytes() + v.tobytes())


def canonical_sparse(idx: torch.Tensor, vals: torch.Tensor):
    """Sort by index and sum repeats → strictly ascending, duplicate-free.

    Done once, on the write path, so every later reader may assume order and uniqueness:
    the cross-check's `searchsorted` needs ascending, and the norm of the entry list then
    *is* the norm of the scattered vector.  Summing repeats matters for more than tidiness:
    `index_add_` adds them, so a peer that shipped one coordinate k times would otherwise
    pass a per-delta norm cap computed from the entry list while writing k× the value.

    Returns ``(idx, vals, was_already_canonical)``.
    """
    n = idx.numel()
    if n <= 1: return idx, vals, True
    if bool((idx[1:] > idx[:-1]).all()): return idx, vals, True
    order = torch.argsort(idx)
    i = idx[order]; v = vals[order]
    first = torch.ones(n, dtype=torch.bool); first[1:] = i[1:] != i[:-1]
    seg = torch.cumsum(first.to(torch.int64), 0) - 1
    i_u = i[first]
    v_u = torch.zeros(int(i_u.numel()), dtype=torch.float32).index_add_(0, seg, v)
    return i_u, v_u, False


def top_k(path: str, model_size: int, frac: float, mem_guard: Callable[[float, str], bool]) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Reduce a stored bf16 dense delta to the top `frac` of its coordinates.

    A peer that cannot ship sparse still gets its work counted, but the delta must arrive at
    the same density as the sparse path or the pool mean is biased: the L2 norm of a full
    bf16 delta is ~sqrt(1/frac) ≈ 5.7x that of a top-1/32 truncation, so a duo of one dense
    and one sparse peer would silently weight the dense one 5.7x, and any distance-based check
    comparing them is comparing two different scales.  Stripping restores that: every stored
    delta is a top-k at `DeltaCodecs.sparse_frac`, whatever the client could send.

    Selection is on |value| and exactly `ceil(frac * model_size)` entries are kept — the same
    `Q(Top-k(e))` the client would have applied.  It is done on the bf16 BIT PATTERN: bf16 is
    sign-magnitude, so ordering the low 15 bits as an integer orders |x| exactly, which keeps
    the whole pass in uint16 (1.26 GB) instead of a 2.6 GB fp32 copy.

    NOTE there is no error feedback here: the client owns that state.  A dense peer therefore
    loses the coordinates it did not keep, once per round, which is strictly better than the
    delta being refused, and worse than the same peer shipping sparse.

    Returns ``(indices, values)`` ascending and unique, or None when the buffer cannot be
    allocated — the caller then keeps the dense delta instead of losing it.
    """
    k = max(1, int(math.ceil(frac * model_size)))
    if k >= model_size: return None
    need_gb = (model_size * 5 + k * 8) / (1024 ** 3)
    if not mem_guard(need_gb, "dense delta -> top-k"):
        return None
    try:
        # Threshold pass on a working copy: `partition` reorders its input in place, so it must
        # not run on the array whose positions we are about to read back.
        mag = np.fromfile(path, dtype=np.uint16)
        if mag.size != model_size:
            log.warning(f"dense->top-k: {path} has {mag.size} values, expected {model_size}")
            return None
        mag &= np.uint16(0x7FFF)            # sign-magnitude: this orders |x| exactly
        probe = mag.copy()
        probe.partition(probe.size - k)      # in place, on the throwaway copy
        thr = probe[probe.size - k]
        del probe
        # Keep every strictly larger entry first; only break ties at `thr` by index so
        # bf16 ties in `wte` (early indices) cannot evict strictly larger block deltas.
        gt = np.flatnonzero(mag > thr)
        if gt.size < k:
            eq = np.flatnonzero(mag == thr)[:k - gt.size]
            keep = np.union1d(gt, eq)
        else:
            keep = gt[:k]
        del mag
        # Second read for the sign bits: the magnitude array above is masked, the values are not.
        bits = np.fromfile(path, dtype=np.uint16)
        idx = torch.from_numpy(keep.astype(np.int64))
        vals = torch.from_numpy(bits[keep].copy()).view(torch.bfloat16).to(torch.float32)
        return idx, vals
    except Exception as e:
        log.warning(f"⚠️ dense->top-k failed ({e}); keeping the dense delta")
        return None
