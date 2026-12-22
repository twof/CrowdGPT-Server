"""Sends a task together with the weights to train from, as one long response."""
import asyncio
import functools
import json
import logging
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, AsyncIterator, Callable, Container, Dict, Optional

import numpy as np
import torch

from crowdgpt_server.model.snapshots import WeightSnapshots
from crowdgpt_server.model.state import ModelState

log = logging.getLogger(__name__)

CHUNK_ELEMS = 4_000_000        # 8 MB of bf16: the per-stream buffer 100 peers hold at once


class WeightStreams:
    def __init__(self, snapshots: WeightSnapshots, *, model: ModelState, model_size: int, engram_size: int, weights_lock: Any,
                 drop_cache: Callable[[Any], None], workers: int = 8):
        self.snapshots = snapshots
        self.model = model
        self.model_size = model_size
        self.engram_size = engram_size
        self.weights_lock = weights_lock
        self.drop_cache = drop_cache
        # Own threads for the chunks, so 100 downloads do not each hold a request thread for a 1.3 GB response.
        self.executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="crowd-bulk")
        # Weight streams in flight.  In round mode the base never moved during a round, so a stream
        # could not be torn; online, an update landing mid-stream would give a client half-old,
        # half-new weights.  An online update waits for this to reach zero (bounded, see wait_idle).
        self.serving = 0
        self.steps: Dict[str, int] = {}     # client key -> step of the weights it downloaded

    def stream(self, metadata: dict, fmt: str = "bf16", client_key: Optional[str] = None,
               target_step: Optional[int] = None) -> AsyncIterator[bytes]:
        snapshot = self.snapshots.for_step(target_step) if fmt == "bf16" else None
        if snapshot is not None:
            metadata["globalStep"] = int(snapshot.step)
            if client_key:
                self.steps[client_key] = snapshot.step
        metadata_json = json.dumps(metadata).encode('utf-8')
        metadata_length = struct.pack('<I', len(metadata_json))

        async def gen():
            """Async on purpose.  A sync generator handed to StreamingResponse is driven by
            `iterate_in_threadpool`, which pins one request-pool thread for the whole 1.3 GB —
            so 24 concurrent downloads starve every heartbeat.  Yielding through the bulk lane
            releases the thread between chunks instead."""
            self.serving += 1
            pinned = False
            try:
                yield metadata_length + metadata_json
                if snapshot is not None and self.snapshots.acquire(snapshot):
                    pinned = True
                    for p in (snapshot.model_path, snapshot.engram_path):
                        if not p: continue
                        with open(p, "rb") as sf:
                            while True:
                                buf = await self._run(sf.read, CHUNK_ELEMS * 2)
                                if not buf:
                                    break
                                yield buf
                            self.drop_cache(sf.fileno())
                    return
                for src, n in ((self.model.weights, self.model_size), (self.model.engram_weights, self.engram_size)):
                    if src is None: continue
                    for i in range(0, n, CHUNK_ELEMS):
                        yield await self._run(self._encode, src, i, min(CHUNK_ELEMS, n - i), fmt)
            finally:
                if pinned:
                    self.snapshots.let_go(snapshot)
                self.serving -= 1
        return gen()

    def wait_idle(self, timeout_s: float = 30.0) -> None:
        """Wait, bounded, for weight streams to finish.

        A generator that is abandoned without being closed would leak the counter, so the wait is
        short and says so: better one torn update than every update stalling behind a dead stream.
        """
        t0 = time.time()
        while self.serving > 0 and time.time() - t0 < timeout_s:
            time.sleep(0.25)
        if self.serving > 0:
            log.warning(f"⚠️ Aggregating with {self.serving} weight stream(s) still open "
                        f"after {timeout_s:.0f}s")

    def forget_absent(self, active: Container[str]) -> None:
        for k in list(self.steps):
            if k not in active: self.steps.pop(k, None)

    async def _run(self, fn, *args):
        """A weight-stream chunk encode: one chunk of work, then the thread is released."""
        return await asyncio.get_running_loop().run_in_executor(self.executor, functools.partial(fn, *args))

    def _encode(self, src: torch.Tensor, start: int, count: int, fmt: str) -> bytes:
        # The weights are a CPU tensor, so a slice is a view: clone it under weights_lock,
        # otherwise an online update tears the chunk being serialised.
        with self.weights_lock:
            chunk = src[start:start + count].clone()
        try:
            if fmt == "bf16": return chunk.to(torch.bfloat16).view(torch.uint16).numpy().tobytes()
            return chunk.float().numpy().astype(np.float16).tobytes()
        finally:
            del chunk
