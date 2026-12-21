"""Reads the delta files the server has stored: a JSON header, the base weights' block, then the engram rows."""
import json
import logging
import math
import struct
from typing import Optional

import numpy as np
import torch

from crowdgpt_server.krum_stream import open_delta, sparse_norm_and_validate

log = logging.getLogger(__name__)


def read_metadata(path: str) -> Optional[dict]:
    try:
        with open(path, "rb") as f:
            n = struct.unpack("<I", f.read(4))[0]
            return json.loads(f.read(n))
    except Exception: return None


def delta_opt_steps(md: Optional[dict]) -> Optional[int]:
    """Optimizer steps a delta actually took, or None for a legacy client (field absent).

    None is deliberately not 1: a legacy delta carries ~15 optimizer steps, and scaling it
    by n_ref/1 would double its magnitude instead of leaving it alone.
    """
    if not md: return None
    raw = md.get("optimizerSteps")
    if raw is None: return None
    try: n = int(raw)
    except (TypeError, ValueError): return None
    return n if n > 0 else None


def pool_delta_stats(survivors: list) -> dict:
    """Token count and agreed optimizer-step count of one pool's survivors (A3 metadata)."""
    tokens = 0; steps = []
    for path, _w in survivors:
        md = read_metadata(path) or {}
        try: tokens += max(0, int(md.get("tokensProcessed") or md.get("tokens") or 0))
        except (TypeError, ValueError): pass
        n = delta_opt_steps(md)
        if n is not None: steps.append(n)
    agreed = None
    if steps:
        agreed = max(set(steps), key=steps.count)
        if len(set(steps)) > 1:
            log.warning(f"⚠️ pool members disagree on optimizerSteps={sorted(set(steps))}; using {agreed}")
    return {"tokens": tokens, "optimizerSteps": agreed}


def pool_token_count(pool_result: dict) -> int:
    """Tokens a ready pool entry represents; 0 when the metadata is absent."""
    try: t = int(pool_result.get("tokens") or 0)
    except (TypeError, ValueError): t = 0
    if t > 0: return t
    total = 0
    for path, _w in pool_result.get("deltas", []):
        md = read_metadata(path) or {}
        try: total += max(0, int(md.get("tokensProcessed") or md.get("tokens") or 0))
        except (TypeError, ValueError): pass
    return total


def stored_norm(path: str, model_size: int) -> float:
    """‖δ‖ of a stored delta, exactly as it will be applied.

    The old version always read `model_size * 2` bytes. For a sparse block that walks into
    the engram tail, or hits EOF and returns 0.0 — which the caller reads as "unreadable"
    and rejects. So a sparse delta could be stored and never aggregated.
    """
    try: df = open_delta(path, model_size)
    except Exception: return 0.0
    if getattr(df, "base_codec", "dense") == "sparse":
        return float(sparse_norm_and_validate(path, df, model_size))
    try:
        with open(path, 'rb') as f:
            f.seek(df.base_offset)
            total_sq = 0.0; remaining = model_size; chunk = 4_194_304
            while remaining > 0:
                read = min(chunk, remaining)
                raw = f.read(read * 2)
                if len(raw) < read * 2: return 0.0
                arr = torch.from_numpy(np.frombuffer(raw, dtype=np.int16).copy()).view(torch.bfloat16).to(torch.float32)
                if not bool(torch.isfinite(arr).all()): return 0.0
                total_sq += float((arr * arr).sum().item())
                remaining -= read
    except Exception: return 0.0
    return math.sqrt(max(0.0, total_sq))


def any_sparse(survivors: list, model_size: int) -> bool:
    """True if any survivor is a SPK1 delta.

    Checked before merging because merging reads every delta densely:
    one fp32 delta is 2.6 GB, so merging four sparse peers would need ~10 GB of RAM to
    produce a file that is *larger* than the blocks it replaces. Skipping the merge is not
    an approximation — the caller keeps each delta with its token weight, and the
    aggregation's `eff = pool_w * weight` sums to exactly the merged result.
    """
    for path, _w in survivors:
        try:
            if getattr(open_delta(path, model_size), "base_codec", "dense") == "sparse":
                return True
        except Exception:
            return True      # unreadable: never assume it is dense
    return False
