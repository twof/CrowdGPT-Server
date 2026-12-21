"""Weights as clients download them: float32 files re-encoded as bf16, fp16 or fp8."""
from typing import Iterator

import numpy as np
import torch


def float32_to_bf16_array(a): return torch.from_numpy(a.astype(np.float32)).to(torch.bfloat16).view(torch.uint16).numpy()
def float32_to_fp16_array(a): return np.clip(np.ascontiguousarray(a, dtype=np.float32), -65504.0, 65504.0).astype(np.float16).view(np.uint16)
def float32_to_fp8_array(a): return torch.from_numpy(a.astype(np.float32)).to(torch.float8_e4m3fn).view(torch.uint8).numpy()


def stream_f32_file(path, n_params: int, fmt: str, piece: int = 10_000_000) -> Iterator[bytes]:
    enc = float32_to_fp8_array if fmt == "fp8" else float32_to_fp16_array if fmt == "fp16" else float32_to_bf16_array
    with open(path, "rb") as f:
        left = n_params
        while left > 0:
            a = np.fromfile(f, dtype=np.float32, count=min(piece, left))
            if a.size == 0: break
            left -= a.size
            yield enc(a).tobytes()
