"""Merges the deltas of a pool into one, weighted by how much each client trained, to save disk space."""
import json
import logging
import math
import os
import struct
import threading
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch

from crowdgpt_server.deltas.engram import merge_engram_tails
from crowdgpt_server.deltas.files import any_sparse, delta_opt_steps, read_metadata
from crowdgpt_server.krum_stream import open_delta

log = logging.getLogger(__name__)

META_PAD = 512      # fixed-size header, rewritten in place at the end (no second copy of the file)


def _meta_bytes(meta: dict) -> bytes:
    b = json.dumps(meta).encode("utf-8")
    return b + b" " * (META_PAD - len(b))     # JSON tolerates trailing spaces


class DeltaMerger:
    def __init__(self, directory: Path, *, model_size: int, engram_dim: int, engram_buckets: int, drop_cache: Callable[[str], None]):
        self.directory = directory
        self.model_size = model_size
        self.engram_dim = engram_dim
        self.engram_buckets = engram_buckets
        self.drop_cache = drop_cache        # evicts a file from the page cache
        self.lock = threading.Lock()        # one merge at a time: the extra disk needed is bounded to ONE merged delta

    def merge(self, pool_id: str, survivors: list, chunk_size: int = 10_000_000) -> Optional[str]:
        """Merge multiple delta files into one weighted-average delta to save disk space."""
        if len(survivors) <= 1:
            return survivors[0][0] if survivors else None
        if any_sparse(survivors, self.model_size):
            log.info(f"📦 Pool {pool_id}: {len(survivors)} sparse blocks kept separate "
                     f"(a dense merge would need {len(survivors) * self.model_size * 4 / 2**30:.1f} GB RAM)")
            return None
        with self.lock:
            return self._merge(pool_id, survivors, chunk_size)

    def _merge(self, pool_id: str, survivors: list, chunk_size: int) -> Optional[str]:
        merged_path = str(self.directory / f"merged_{pool_id}_{int(time.time()*1000)}.bin")
        fds = []
        try:
            dfs = []
            for path, _ in survivors:
                try:
                    f = open(path, 'rb')
                    df = open_delta(path, self.model_size)
                    fds.append(f)
                    dfs.append(df)
                except Exception as e:
                    log.error(f"Merge: cannot open {path}: {e}")
                    return None
            total_tokens = sum(df.tokens for df in dfs)
            merged_steps = None
            for path, _w in survivors:
                merged_steps = delta_opt_steps(read_metadata(path))
                if merged_steps is not None: break
            meta_common = {"tokensProcessed": total_tokens, "tokens": total_tokens}
            if merged_steps is not None: meta_common["optimizerSteps"] = int(merged_steps)
            weights = [w for _, w in survivors]
            wsum = sum(weights)
            if wsum <= 0: wsum = 1.0
            weights = [w / wsum for w in weights]
            norm_sq = 0.0
            with open(merged_path, 'wb') as out_f:
                out_f.write(struct.pack('<I', META_PAD))
                out_f.write(_meta_bytes({"delta_norm": 0.0, **meta_common}))
                for offset in range(0, self.model_size, chunk_size):
                    read_size = min(chunk_size, self.model_size - offset)
                    sum_chunk = torch.zeros(read_size, dtype=torch.float32)
                    for f, df, w in zip(fds, dfs, weights):
                        f.seek(df.base_offset + offset * 2)
                        raw = f.read(read_size * 2)
                        if len(raw) < read_size * 2:
                            raise RuntimeError(f"Short read from {df.path}")
                        arr = torch.from_numpy(np.frombuffer(raw, dtype=np.int16).copy()).view(torch.bfloat16).to(torch.float32)
                        sum_chunk += arr * w
                    out_f.write(sum_chunk.to(torch.bfloat16).view(torch.uint16).numpy().tobytes())
                    norm_sq += float((sum_chunk * sum_chunk).sum().item())
                merge_engram_tails(fds, dfs, weights, self.engram_dim, self.engram_buckets, out_f)
                out_f.seek(0)       # real header (same fixed length) now that the norm is known
                out_f.write(struct.pack('<I', META_PAD))
                out_f.write(_meta_bytes({"delta_norm": math.sqrt(norm_sq), **meta_common}))
            self.drop_cache(merged_path)
            for path, _ in survivors:
                try: os.remove(path)
                except Exception: pass
            return merged_path
        except Exception as e:
            log.error(f"Merge failed for pool {pool_id}: {e}")
            try:
                if os.path.exists(merged_path): os.remove(merged_path)
            except Exception: pass
            return None
        finally:
            for f in fds:
                try: f.close()
                except Exception: pass
