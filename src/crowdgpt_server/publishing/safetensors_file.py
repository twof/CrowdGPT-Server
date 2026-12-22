"""Writes the weights as safetensors files without holding a second copy of them in memory."""
import json
import os
import struct

import numpy as np
import torch

_DTYPES = {"bf16": ("BF16", 2), "fp32": ("F32", 4), "fp16": ("F16", 2)}


def _write(path, n, st_dtype, chunk_bytes, piece=8_000_000, key="weights"):
    """Write ONE flat 1-D tensor as a safetensors file, `piece` elements at a time.

    `safetensors.torch.save_file` serialises the whole tensor into a bytes object first, so saving
    the 2.6 GB fp32 model (or a 1.3 GB bf16 copy of it) costs another 1.3-2.6 GB of RAM on top of
    the resident weights. The format is a u64 header length, a JSON header padded to 8 bytes, then
    the raw little-endian data, so a single tensor can be streamed with a ~16 MB working set.
    `chunk_bytes(start, count)` returns the raw bytes of elements [start, start+count).
    """
    tag, bpe = _DTYPES[st_dtype]
    nbytes = int(n) * bpe
    header = json.dumps({key: {"dtype": tag, "shape": [int(n)], "data_offsets": [0, nbytes]}},
                        separators=(",", ":")).encode("utf-8")
    header += b" " * ((8 - len(header) % 8) % 8)
    written = 0
    dirty = 0
    fdatasync = getattr(os, "fdatasync", None) or getattr(os, "fsync", None)
    fadvise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    with open(path, "wb") as f:
        fd = f.fileno()
        f.write(struct.pack("<Q", len(header))); f.write(header)
        for i in range(0, int(n), piece):
            b = chunk_bytes(i, min(piece, int(n) - i))
            f.write(b); written += len(b); dirty += len(b)
            if dirty >= 128 * 1024 * 1024:
                f.flush()
                if fdatasync is not None:
                    try: fdatasync(fd)
                    except Exception: pass
                if fadvise is not None and dontneed is not None:
                    try: fadvise(fd, 0, f.tell(), dontneed)
                    except Exception: pass
                dirty = 0
        f.flush()
        if fdatasync is not None:
            try: fdatasync(fd)
            except Exception: pass
        if fadvise is not None and dontneed is not None:
            try: fadvise(fd, 0, 0, dontneed)
            except Exception: pass
    if written != nbytes or os.path.getsize(path) != 8 + len(header) + nbytes:
        raise RuntimeError(f"streamed safetensors size mismatch for {path}: wrote {written} of {nbytes} bytes")
    return os.path.getsize(path)


def export_tensor(path, src, dtype):
    """Stream a CPU torch tensor (any shape, flattened) into `path` without a full-size copy."""
    flat = src.detach().reshape(-1)
    if dtype == torch.bfloat16:
        name = "bf16"; conv = lambda c: c.to(torch.bfloat16).contiguous().view(torch.int16).numpy().tobytes()
    elif dtype == torch.float32:
        name = "fp32"; conv = lambda c: c.to(torch.float32).contiguous().numpy().tobytes()
    else:
        raise ValueError(f"unsupported dtype {dtype}")
    return _write(path, flat.numel(), name, lambda i, k: conv(flat[i:i + k]))


def export_f32_file(out_path, f32_path, n, dtype, *, drop_cache, piece=4_000_000):
    """Stream a flat little-endian float32 disk file directly into safetensors (~16 MB peak RAM)."""
    if dtype == torch.bfloat16:
        name = "bf16"
    elif dtype == torch.float32:
        name = "fp32"
    else:
        raise ValueError(f"unsupported dtype {dtype}")
    fadvise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    with open(f32_path, "rb") as src_f:
        src_fd = src_f.fileno()
        def _read_chunk(i, k):
            src_f.seek(i * 4)
            raw = src_f.read(k * 4)
            if len(raw) < k * 4:
                raise RuntimeError(f"short read from {f32_path}: got {len(raw)} of {k * 4} bytes")
            if fadvise is not None and dontneed is not None:
                try: fadvise(src_fd, i * 4, k * 4, dontneed)
                except Exception: pass
            if dtype == torch.float32:
                return raw
            t = torch.from_numpy(np.frombuffer(raw, dtype="<f4").copy())
            return t.to(torch.bfloat16).contiguous().view(torch.int16).numpy().tobytes()
        sz = _write(out_path, int(n), name, _read_chunk, piece=piece)
    drop_cache(f32_path)
    return sz
