"""The engram rows at the end of a delta file: how they are encoded, and merging or applying them a band at a time."""
import logging
import os
import struct
from typing import Optional

import numpy as np
import torch

log = logging.getLogger(__name__)

ENGRAM_IO_ROWS = 4096       # 4096 * 1536 * 4 B = 25 MB fp32 working set
ENGRAM_BAND_BUCKETS = 8192  # 8192 * 1536 * 4 B = 50 MB fp32 band accumulator
ENGRAM_Q4_BLOCK = 128       # per-block symmetric 4-bit quantization group size
ENGRAM_Q4_LEVELS = 7        # signed levels in [-7, +7], stored as nibble (q + 8) in [1, 15]


def engram_q4_row_bytes(dim: int) -> int:
    """Wire size in bytes of one row-major q4 engram row of width ``dim``."""
    if dim <= 0:
        raise ValueError(f"Invalid engram dim: {dim}")
    n_blocks = (dim + ENGRAM_Q4_BLOCK - 1) // ENGRAM_Q4_BLOCK
    packed_bytes = (dim + 1) // 2
    return n_blocks * 2 + packed_bytes


def encode_engram_q4_rows(rows_f32: torch.Tensor) -> bytes:
    """Encode ``(n_rows, dim)`` float32 engram deltas into row-major q4 bytes.

    Each row is ``n_blocks`` little-endian float16 scales followed by ``(dim + 1) // 2``
    packed uint8 nibble bytes (low nibble = even column, high nibble = odd column,
    ``nibble = q + 8`` for ``q in [-7, +7]``). Row-major layout lets the coordinator
    stream-decode bounded ``ENGRAM_IO_ROWS`` chunks directly to disk.
    """
    t = rows_f32 if isinstance(rows_f32, torch.Tensor) else torch.as_tensor(rows_f32)
    if t.ndim != 2:
        raise ValueError(f"Expected 2D tensor, got shape {tuple(t.shape)}")
    n_rows, dim = int(t.shape[0]), int(t.shape[1])
    row_bytes = engram_q4_row_bytes(dim)
    if n_rows == 0:
        return b""
    n_blocks = (dim + ENGRAM_Q4_BLOCK - 1) // ENGRAM_Q4_BLOCK
    pad_dim = n_blocks * ENGRAM_Q4_BLOCK
    out = np.empty((n_rows, row_bytes), dtype=np.uint8)
    for start in range(0, n_rows, ENGRAM_IO_ROWS):
        end = min(n_rows, start + ENGRAM_IO_ROWS)
        blk = t[start:end].detach().to(device="cpu", dtype=torch.float32)
        m = end - start
        if pad_dim > dim:
            padded = torch.zeros((m, pad_dim), dtype=torch.float32)
            padded[:, :dim] = blk
        else:
            padded = blk
        grouped = padded.view(m, n_blocks, ENGRAM_Q4_BLOCK)
        max_abs = grouped.abs().amax(dim=2)
        scales_f16 = (max_abs / float(ENGRAM_Q4_LEVELS)).clamp(max=65504.0).to(torch.float16)
        scales_eff = scales_f16.float()
        inv = torch.where(scales_eff > 0.0, 1.0 / scales_eff.clamp_min(1e-30), torch.zeros_like(scales_eff))
        if dim == pad_dim:
            q = torch.round(grouped * inv.unsqueeze(2)).clamp(-ENGRAM_Q4_LEVELS, ENGRAM_Q4_LEVELS).view(m, dim)
        else:
            inv_col = inv.repeat_interleave(ENGRAM_Q4_BLOCK, dim=1)[:, :dim]
            q = torch.round(blk * inv_col).clamp(-ENGRAM_Q4_LEVELS, ENGRAM_Q4_LEVELS)
        u = (q.to(torch.int16) + 8).to(torch.uint8)
        if dim % 2 == 1:
            u_pad = torch.full((m, dim + 1), 8, dtype=torch.uint8)
            u_pad[:, :dim] = u
            u = u_pad
        packed = (u[:, 0::2] | (u[:, 1::2] << 4)).numpy()
        scale_bytes = scales_f16.numpy().astype("<f2", copy=False).view(np.uint8).reshape(m, n_blocks * 2)
        out[start:end, :n_blocks * 2] = scale_bytes
        out[start:end, n_blocks * 2:] = packed
    return out.tobytes()


def decode_engram_q4_rows(raw_bytes, n_rows: int, dim: int) -> torch.Tensor:
    """Decode ``n_rows`` row-major q4 engram rows of width ``dim`` into float32."""
    if n_rows < 0:
        raise ValueError(f"Invalid n_rows: {n_rows}")
    row_bytes = engram_q4_row_bytes(dim)
    if n_rows == 0:
        if len(raw_bytes) != 0:
            raise ValueError(f"Expected 0 bytes for 0 rows, got {len(raw_bytes)}")
        return torch.empty((0, dim), dtype=torch.float32)
    expected = n_rows * row_bytes
    if len(raw_bytes) != expected:
        raise ValueError(f"Expected {expected} q4 bytes for {n_rows}x{dim}, got {len(raw_bytes)}")
    n_blocks = (dim + ENGRAM_Q4_BLOCK - 1) // ENGRAM_Q4_BLOCK
    packed_bytes = (dim + 1) // 2
    scale_len = n_blocks * 2
    mat = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(n_rows, row_bytes)
    scales_np = np.ascontiguousarray(mat[:, :scale_len]).view("<f2").astype(np.float32)
    if bool((scales_np < 0.0).any()):
        raise ValueError("Negative q4 engram block scale")
    packed = torch.from_numpy(np.array(mat[:, scale_len:], dtype=np.uint8, copy=True))
    low = (packed & 0x0F).to(torch.int16) - 8
    high = ((packed >> 4) & 0x0F).to(torch.int16) - 8
    q = torch.stack((low, high), dim=2).reshape(n_rows, packed_bytes * 2)[:, :dim].clamp_(
        -ENGRAM_Q4_LEVELS, ENGRAM_Q4_LEVELS
    ).float()
    scales_t = torch.from_numpy(scales_np)
    if dim % ENGRAM_Q4_BLOCK == 0:
        q.view(n_rows, n_blocks, ENGRAM_Q4_BLOCK).mul_(scales_t.unsqueeze(2))
    else:
        q.mul_(scales_t.repeat_interleave(ENGRAM_Q4_BLOCK, dim=1)[:, :dim])
    return q


def write_engram_tail_from_file(out_f, engram_indices, val_path: Optional[str], dim: int, scale: float = 1.0) -> None:
    """Stream validated bf16 engram rows from ``val_path`` into ``out_f`` in bounded chunks."""
    if engram_indices is None or len(engram_indices) == 0 or not val_path:
        out_f.write(struct.pack('<I', 0))
        return
    n_rows = len(engram_indices)
    out_f.write(struct.pack('<I', n_rows))
    out_f.write(np.asarray(engram_indices, dtype=np.uint32).tobytes())
    row_bytes = dim * 2
    chunk_bytes = ENGRAM_IO_ROWS * row_bytes
    with open(val_path, 'rb') as in_f:
        if scale == 1.0:
            rem = n_rows * row_bytes
            while rem > 0:
                buf = in_f.read(min(chunk_bytes, rem))
                if not buf:
                    break
                out_f.write(buf)
                rem -= len(buf)
        else:
            done = 0
            while done < n_rows:
                take = min(ENGRAM_IO_ROWS, n_rows - done)
                raw = in_f.read(take * row_bytes)
                if len(raw) < take * row_bytes:
                    raise RuntimeError("Short read from temp engram file")
                t = torch.frombuffer(bytearray(raw), dtype=torch.uint16).view(torch.bfloat16).reshape(take, dim).float()
                t.mul_(scale)
                out_f.write(t.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes())
                del t
                done += take


def _read_engram_tail_header(f, tail_offset: int, dim: int, num_buckets: int):
    """Read only the tiny uint32 index header (<= 0.9 MB) of a delta's engram tail."""
    f.seek(tail_offset)
    hdr = f.read(4)
    if len(hdr) < 4:
        return None, 0
    eng_count = struct.unpack('<I', hdr)[0]
    if eng_count <= 0:
        return None, 0
    idx_bytes = f.read(eng_count * 4)
    if len(idx_bytes) < eng_count * 4:
        return None, 0
    val_off = tail_offset + 4 + eng_count * 4
    f.seek(0, os.SEEK_END)
    if f.tell() < val_off + eng_count * dim * 2:
        return None, 0
    eng_idx = np.frombuffer(idx_bytes, dtype=np.uint32).copy()
    return eng_idx, val_off


def _accumulate_engram_band(f, val_off: int, src_idx: np.ndarray, band: np.ndarray,
                            dim: int, acc: torch.Tensor, w_acc: np.ndarray,
                            eff_acc: Optional[np.ndarray], weight: float, eff: float,
                            row_lim: Optional[float] = None) -> None:
    """Stream matching rows from one delta file into the current sorted bucket band (<= 25 MB temp)."""
    pos = np.searchsorted(band, src_idx)
    in_range = pos < len(band)
    matched = np.flatnonzero(in_range)
    if matched.size == 0:
        return
    pos_m = pos[matched]
    exact = (band[pos_m] == src_idx[matched])
    matched = matched[exact]
    if matched.size == 0:
        return
    dst_pos = pos_m[exact]
    row_bytes = dim * 2
    k = 0
    m_len = int(matched.size)
    while k < m_len:
        r0 = int(matched[k])
        # Coalesce disk reads within one ENGRAM_IO_ROWS window (<= 12.6 MB bf16 raw)
        k2 = k + 1
        while k2 < m_len and int(matched[k2]) - r0 < ENGRAM_IO_ROWS:
            k2 += 1
        r_end = int(matched[k2 - 1]) + 1
        span = r_end - r0
        f.seek(val_off + r0 * row_bytes)
        raw = f.read(span * row_bytes)
        if len(raw) < span * row_bytes:
            break
        block = torch.frombuffer(bytearray(raw), dtype=torch.uint16).view(torch.bfloat16).reshape(span, dim)
        del raw
        n_sel = k2 - k
        if span == n_sel:
            vals = block.float()
        else:
            rel = torch.from_numpy((matched[k:k2] - r0).astype(np.int64))
            vals = block.index_select(0, rel).float()
        del block
        sub_dst = dst_pos[k:k2]
        if row_lim is not None:
            rn = vals.norm(dim=1)
            ok = torch.isfinite(rn)
            if not bool(ok.all()):
                ok_np = ok.numpy()
                vals = vals[ok]
                rn = rn[ok]
                sub_dst = sub_dst[ok_np]
            if vals.numel() == 0:
                k = k2
                continue
            rscale = torch.clamp(row_lim / rn.clamp_min(1e-12), max=1.0)
            vals.mul_(rscale.unsqueeze(1))
            del rn, rscale
        if eff != 1.0:
            vals.mul_(eff)
        acc.index_add_(0, torch.from_numpy(sub_dst.astype(np.int64)), vals)
        np.add.at(w_acc, sub_dst, weight)
        if eff_acc is not None:
            np.add.at(eff_acc, sub_dst, eff)
        del vals
        k = k2


def merge_engram_tails(fds, dfs, weights, dim: int, num_buckets: int, out_f) -> int:
    """Merge sparse engram tails across a pool in bounded bucket bands (~55 MB peak RAM)."""
    sources = []
    idx_parts = []
    for f, df, w in zip(fds, dfs, weights):
        tail_off = df.base_offset + df.base_bytes
        eng_idx, val_off = _read_engram_tail_header(f, tail_off, dim, num_buckets)
        if eng_idx is None or eng_idx.size == 0:
            continue
        sources.append((f, val_off, eng_idx, float(w)))
        idx_parts.append(eng_idx)
    if not idx_parts:
        out_f.write(struct.pack('<I', 0))
        return 0
    union_idx = np.unique(np.concatenate(idx_parts))
    del idx_parts
    out_f.write(struct.pack('<I', len(union_idx)))
    out_f.write(union_idx.astype(np.uint32).tobytes())
    for b0 in range(0, len(union_idx), ENGRAM_BAND_BUCKETS):
        band = union_idx[b0:b0 + ENGRAM_BAND_BUCKETS]
        acc = torch.zeros((len(band), dim), dtype=torch.float32)
        wsum = np.zeros(len(band), dtype=np.float64)
        for f, val_off, eng_idx, w in sources:
            _accumulate_engram_band(f, val_off, eng_idx, band, dim, acc, wsum, None, w, w, row_lim=None)
        inv = np.where(wsum > 0.0, 1.0 / np.where(wsum > 0.0, wsum, 1.0), 1.0).astype(np.float32)
        acc.mul_(torch.from_numpy(inv).unsqueeze(1))
        out_f.write(acc.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes())
        del acc, wsum, inv
    return int(len(union_idx))


def apply_engram_tails(delta_specs, dim: int, num_buckets: int, row_lim: float,
                                  lr: float, ftw: float, target_engram: torch.Tensor) -> int:
    """Apply validated engram tails directly into ``target_engram`` in bounded bands (~65 MB peak)."""
    sources = []
    idx_parts = []
    fds = []
    try:
        for path, df, weight, eff in delta_specs:
            if weight <= 0:
                continue
            try:
                f = open(path, 'rb')
                fds.append(f)
                tail_off = df.base_offset + df.base_bytes
                eng_idx, val_off = _read_engram_tail_header(f, tail_off, dim, num_buckets)
                if eng_idx is None or eng_idx.size == 0:
                    continue
                valid_mask = eng_idx < num_buckets
                if not bool(valid_mask.all()):
                    eng_idx_valid = eng_idx[valid_mask]
                else:
                    eng_idx_valid = eng_idx
                if eng_idx_valid.size == 0:
                    continue
                sources.append((f, val_off, eng_idx, float(weight), float(eff)))
                idx_parts.append(eng_idx_valid)
            except Exception as e:
                log.error(f"Failed to open engram tail {path}: {e}")
        if not idx_parts:
            return 0
        union_idx = np.unique(np.concatenate(idx_parts))
        del idx_parts
        log.info(f"🧠 Updating {len(union_idx)} engram buckets")
        eng_2d = target_engram.view(num_buckets, dim)
        # Fast single-pass sequential path: client engram tails are ordered by row update
        # magnitude (not bucket index), so the banded path below re-reads every unsorted
        # delta tail once per 8,192-bucket band (~25x disk I/O amplification). Whenever
        # ftw <= 0 or every source alone satisfies weight >= ftw (all 1-5 peer pools at the
        # default ftw=0.2), trust[b] == 1.0 identically for every bucket with >=1 finite row,
        # so each file can be streamed once sequentially in bounded ENGRAM_IO_ROWS chunks.
        if ftw <= 0.0 or all(w >= ftw for _, _, _, w, _ in sources):
            row_bytes = dim * 2
            for f, val_off, eng_idx, _weight, eff in sources:
                scale = float(lr) * float(eff)
                if scale == 0.0:
                    continue
                n_rows = int(eng_idx.size)
                f.seek(val_off)
                for r0 in range(0, n_rows, ENGRAM_IO_ROWS):
                    take = min(ENGRAM_IO_ROWS, n_rows - r0)
                    raw = f.read(take * row_bytes)
                    if len(raw) < take * row_bytes:
                        break
                    sub_idx = eng_idx[r0:r0 + take]
                    in_bounds = sub_idx < num_buckets
                    if not bool(in_bounds.any()):
                        continue
                    vals = torch.frombuffer(bytearray(raw), dtype=torch.uint16).view(torch.bfloat16).reshape(take, dim).float()
                    del raw
                    if not bool(in_bounds.all()):
                        vals = vals[torch.from_numpy(in_bounds)]
                        sub_idx = sub_idx[in_bounds]
                    if row_lim is not None:
                        rn = vals.norm(dim=1)
                        ok = torch.isfinite(rn)
                        if not bool(ok.all()):
                            ok_np = ok.numpy()
                            vals = vals[ok]
                            rn = rn[ok]
                            sub_idx = sub_idx[ok_np]
                        if vals.numel() == 0:
                            continue
                        rscale = torch.clamp(row_lim / rn.clamp_min(1e-12), max=1.0)
                        vals.mul_(rscale.unsqueeze(1))
                        del rn, rscale
                    else:
                        ok = torch.isfinite(vals).all(dim=1)
                        if not bool(ok.all()):
                            vals = vals[ok]
                            sub_idx = sub_idx[ok.numpy()]
                        if vals.numel() == 0:
                            continue
                    if scale != 1.0:
                        vals.mul_(scale)
                    eng_2d.index_add_(0, torch.from_numpy(sub_idx.astype(np.int64)), vals)
                    del vals
            return int(len(union_idx))
        for b0 in range(0, len(union_idx), ENGRAM_BAND_BUCKETS):
            band = union_idx[b0:b0 + ENGRAM_BAND_BUCKETS]
            vs = torch.zeros((len(band), dim), dtype=torch.float32)
            ws = np.zeros(len(band), dtype=np.float64)
            weff = np.zeros(len(band), dtype=np.float64)
            for f, val_off, eng_idx, weight, eff in sources:
                _accumulate_engram_band(f, val_off, eng_idx, band, dim, vs, ws, weff, weight, eff, row_lim=row_lim)
            active = weff > 0.0
            if bool(active.any()):
                if ftw > 0:
                    trust = np.minimum(1.0, ws / ftw)
                else:
                    trust = np.ones_like(ws)
                scale = np.where(active, lr * trust, 0.0).astype(np.float32)
                vs.mul_(torch.from_numpy(scale).unsqueeze(1))
                eng_2d.index_add_(0, torch.from_numpy(band.astype(np.int64)), vs)
            del vs, ws, weff
        return int(len(union_idx))
    finally:
        for f in fds:
            try:
                f.close()
            except Exception:
                pass
