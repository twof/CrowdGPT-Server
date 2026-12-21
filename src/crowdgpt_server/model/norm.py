"""The norm of the weights."""
import logging
import math
import threading
import time

import torch

from crowdgpt_server.model.state import ModelState

log = logging.getLogger(__name__)


def flat_norm(t, chunk: int = 10_000_000) -> float:
    """‖·‖ of a flat buffer accumulated in float64.

    ``Tensor.norm()`` accumulates the whole buffer in float32: at 657 M parameters it
    under-reports by ~12 % (519.4 instead of the true 581.7), which is enough to fail the
    G0 gate on a perfectly good initialisation. Chunked double accumulation matches
    ``t.double().norm()`` to ~1e-9 without materialising a second full-size copy.
    """
    flat = t.reshape(-1)
    total = float(flat.numel())
    if total == 0:
        return 0.0
    sq = 0.0
    for i in range(0, flat.numel(), chunk):
        c = flat[i:i + chunk].to(torch.float64)
        sq += float((c * c).sum())
    return math.sqrt(sq)


class WeightNorm:
    """The norm shown in /api/stats, with the step it was computed at."""

    def __init__(self):
        self.cache = {"step": None, "t": 0.0, "v": 0.0}
        self.lock = threading.Lock()

    def reset(self) -> None:
        self.cache.update(step=None, t=0.0, v=0.0)

    def value(self, model: ModelState, aggregating: bool, ttl_s: float = 120.0) -> float:
        """Cached ||model.weights|| for /api/stats.

        Computing it walks all ~657M parameters in float64 (seconds of CPU, GIL-heavy) and it
        raced with aggregation rewriting the tensor ("RuntimeError: unknown parameter type"
        -> HTTP 500 on /api/stats). Stats are display-only, so: recompute at most every
        `ttl_s` seconds, never while aggregating, never let an error escape, and serve the
        last good value otherwise.
        """
        c = self.cache
        now = time.time()
        if model.weights is None: return 0.0
        if c["step"] == model.step and now - c["t"] < ttl_s: return c["v"]
        if aggregating: return c["v"]
        if not self.lock.acquire(blocking=False): return c["v"]
        try:
            v = flat_norm(model.weights)
            c.update(step=model.step, t=now, v=v)
        except Exception as e:
            log.warning(f"weightNorm unavailable ({e}); serving last value")
            c["t"] = now - ttl_s + 15.0   # retry in ~15 s instead of on every request
        finally:
            self.lock.release()
        return c["v"]
