"""Reads an uploaded delta: checks every value, clips what is too large, and writes the file that is aggregated."""
import json
import logging
import math
import os
import struct
import tempfile
from pathlib import Path
from typing import Any, BinaryIO, Callable, Dict, Optional

import numpy as np
import torch
from fastapi import HTTPException

from crowdgpt_server.bans import ban_subnet
from crowdgpt_server.deltas.encoding import BYTES_PER_PARAM, decode, encode_bf16
from crowdgpt_server.deltas.engram import ENGRAM_IO_ROWS, decode_engram_q4_rows, engram_q4_row_bytes, write_engram_tail_from_file
from crowdgpt_server.deltas.sparse import SPARSE_ENTRY_BYTES, canonical_sparse, encode_sparse_block, top_k
from crowdgpt_server.krum_stream import SPARSE_HEADER_BYTES, _parse_sparse as parse_sparse_block
from crowdgpt_server.public_log import PublicLog
from crowdgpt_server.tasks.requirements import CodecGate

log = logging.getLogger(__name__)

CHUNK_PARAMS = 10_000_000


def read_exact(file_obj: BinaryIO, num_bytes: int) -> bytes:
    data = bytearray()
    while len(data) < num_bytes:
        chunk = file_obj.read(num_bytes - len(data))
        if not chunk: break
        data.extend(chunk)
    return bytes(data)


class UploadedDelta:
    """A delta on its way in. Call discard() when done with it: it deletes the temporary files."""

    def __init__(self):
        self.model_size = 0
        self.engram_dim = 0
        self.fmt = "bf16"
        self.deprecated = False                     # arrived dense where sparse was asked
        self.submitted_norm = 0.0                   # of what the client sent
        self.norm = 0.0                             # of what is kept of it
        self.sparse_idx: Optional[torch.Tensor] = None
        self.sparse_vals: Optional[torch.Tensor] = None
        self.sparse_block: Optional[bytes] = None   # None for a dense delta, whose values are in dense_path
        self.dense_path: Optional[str] = None
        self.engram_codec = "bf16"
        self.engram_indices: Optional[np.ndarray] = None    # None without engram rows
        self.engram_path: Optional[str] = None              # the rows, clipped, as bf16

    def discard(self) -> None:
        for path in (self.dense_path, self.engram_path):
            if path and os.path.exists(path):
                try: os.unlink(path)
                except Exception: pass
        self.dense_path = self.engram_path = None

    def write(self, path, metadata: Dict[str, Any], max_norm: float, client_key: str) -> None:
        """Store the delta, scaled down to max_norm if it is larger. Completes the metadata with what was done."""
        scale = 1.0
        if self.norm > max_norm:
            scale = max_norm / self.norm
            metadata["normalized"] = True
            metadata["unclipped_norm"] = float(self.norm)
            metadata["delta_norm"] = float(max_norm)
        if self.sparse_block is not None:
            # The header is fully known at this point (norm, tokens, steps), so a sparse
            # delta is written exactly once: no temp expansion, no second copy.
            if self.norm > max_norm:
                log.warning(f"⚠️ {client_key}: sparse delta ‖δ‖={self.norm:.1f} > "
                            f"{max_norm:.1f}; rescaling entry values by {scale:.4f}")
                self.sparse_block = encode_sparse_block(self.sparse_idx, self.sparse_vals.mul(scale), self.model_size)
            metadata.update({"baseCodec": "sparse", "baseBytes": len(self.sparse_block),
                             "baseCount": int(self.sparse_idx.numel())})
        with open(path, 'wb') as out_f:
            mb = json.dumps(metadata).encode('utf-8')
            out_f.write(struct.pack('<I', len(mb))); out_f.write(mb)
            if self.sparse_block is not None: out_f.write(self.sparse_block)
            else: self._copy_dense(out_f, scale)
            write_engram_tail_from_file(out_f, self.engram_indices, self.engram_path, self.engram_dim, scale)

    def _copy_dense(self, out_f: BinaryIO, scale: float) -> None:
        bpp = BYTES_PER_PARAM[self.fmt]
        with open(self.dense_path, 'rb') as in_f:
            offset = 0
            while offset < self.model_size:
                rp = min(CHUNK_PARAMS, self.model_size - offset)
                cb = in_f.read(rp * bpp)
                if not cb or len(cb) < rp * bpp:
                    raise HTTPException(status_code=400, detail=f"Incomplete delta during {'copy' if scale == 1.0 else 'normalization'}")
                if self.fmt == "bf16" and scale == 1.0: out_f.write(cb)
                else:
                    ct = decode(bytearray(cb), self.fmt)
                    if scale != 1.0: ct.mul_(scale)
                    out_f.write(encode_bf16(ct)); del ct
                offset += rp


class DeltaReader:
    def __init__(self, gate: CodecGate, *, model_size: int, engram_dim: int, engram_buckets: int, limits: Dict[str, Any],
                 publog: PublicLog, work: Path, mem_guard: Callable[[float, str], bool]):
        self.gate = gate                    # the codecs this deployment asks for, and who ignored them
        self.model_size = model_size
        self.engram_dim = engram_dim
        self.engram_buckets = engram_buckets
        self.limits = limits
        self.publog = publog
        self.work = work                    # directory for temporary files
        self.mem_guard = mem_guard          # (GB needed, what for) -> is there room

    def read(self, f: BinaryIO, body: dict, delta: UploadedDelta, client_key: str, client_ip: str) -> None:
        """Read the values that follow the header `body` in `f` into `delta`. Raises HTTPException for a delta that is not taken."""
        delta.model_size, delta.engram_dim = self.model_size, self.engram_dim
        delta.fmt = fmt = body.get("weightFormat", "bf16")
        if fmt not in BYTES_PER_PARAM:
            raise HTTPException(status_code=400, detail=f"Unsupported format: {fmt}")
        engram_rows = self._engram_rows(body, delta, client_key)
        delta_codec = str(body.get("deltaCodec") or "off")
        base_codec = str(body.get("baseCodec") or "dense")
        if delta_codec not in ("off", "sparse") or base_codec not in ("dense", "sparse"):
            # Rejected before any norm check so an unreadable codec is never mistaken for a huge delta.
            raise HTTPException(status_code=400, detail=f"Unsupported delta codec: {delta_codec}/{base_codec}")
        if self.gate.codecs.base == "sparse" and base_codec != "sparse":
            self._dense_instead_of_sparse(client_key)
            delta.deprecated = True
        if base_codec == "sparse": self._read_sparse(f, body, delta, client_key, client_ip)
        else: self._read_dense(f, delta, client_ip)
        # Norm of what the client actually sent. Stripping below lowers the norm, and the
        # anti-abuse tripwire must still see the untruncated magnitude it was written against.
        delta.submitted_norm = delta.norm
        if delta.deprecated and self.gate.codecs.sparse_frac > 0: self._strip(delta, client_key)
        if engram_rows > 0: self._read_engram(f, engram_rows, delta, client_key, client_ip)

    def _engram_rows(self, body: dict, delta: UploadedDelta, client_key: str) -> int:
        """How many engram rows follow the base weights, once their description is accepted."""
        has_engram = bool(body.get("hasEngram", False))
        try: count = int(body.get("engramSparseCount", 0) or 0)
        except Exception: count = 0
        if count < 0 or count > self.engram_buckets:
            raise HTTPException(status_code=400, detail="Invalid engramSparseCount")
        delta.engram_codec = codec = str(body.get("engramCodec") or "bf16").strip().lower()
        if codec not in ("bf16", "q4"):
            raise HTTPException(status_code=400, detail=f"Unsupported engram codec: {codec}")
        if not has_engram: return 0
        if (count > 0 and self.gate.codecs.engram == "q4" and codec != "q4"
                and self.gate.codecs.engram_policy == "reject"):
            log.warning(f"🚫 {client_key}: bf16 engram delta refused (this deployment requires q4)")
            if self.gate.engram.mark(client_key):
                self.publog.event("engram_bf16_refused", user=self.publog.who(client_key),
                                  note="uploaded bf16 engram under ENGRAM_CODEC_POLICY=reject")
            raise HTTPException(status_code=426, detail={
                "status": "update_required",
                "reason": "engram_q4_required",
                "detail": "bf16 engram deltas are refused: update client.py (engramCodec=q4)",
                "requires": {"engramCodec": "q4"}})
        return count

    def _dense_instead_of_sparse(self, client_key: str) -> None:
        if self.gate.codecs.dense_policy == "reject":
            # Authoritative refusal: /fl/task already tells an un-updated client this is
            # coming, so a dense delta arriving here means a client whose header lies (it
            # advertises sparse, crowd_sparse fell back to dense) or a script that ignored
            # it. Refusing after the upload wastes only this one; accepting it silently
            # means 2.5 GB of disk per submission and no way to fit 100 clients.
            log.warning(f"🚫 {client_key}: dense delta refused (this deployment requires sparse)")
            if self.gate.dense.mark(client_key):
                self.publog.event("dense_refused", user=self.publog.who(client_key),
                                  note="advertises sparse, uploaded dense — now refused at /fl/task")
            raise HTTPException(status_code=426, detail={
                "reason": "sparse_delta_required",
                "detail": "dense deltas are refused: update client.py (deltaCodec=sparse, baseCodec=sparse)",
                "requires": {"deltaCodec": "sparse", "sparseFrac": self.gate.codecs.sparse_frac}})
        # DEPRECATED, ACCEPTED.  The delta goes through the plain dense path — decode,
        # norm, clamp, store, scatter — which is the same arithmetic a sparse block
        # reaches through `index_add_`, so the aggregate is not approximated.
        if self.gate.dense.mark(client_key):
            self.publog.event("dense_deprecated", user=self.publog.who(client_key),
                              note="accepted and aggregated; the client still ships dense")
        log.warning(f"⚠️ {client_key}: DENSE delta accepted (deprecated) — crowd_sparse.py "
                    f"next to this client.py is missing or from an older release")

    def _read_sparse(self, f: BinaryIO, body: dict, delta: UploadedDelta, client_key: str, client_ip: str) -> None:
        # Keep the SPK1 block.  Expanding it to a dense bf16 file (the previous
        # behaviour) is what cost 2.5 GB of disk per submission and 2.6 GB of RAM
        # per peer during the cross-check; every reader downstream understands the
        # sparse layout, so nothing has to be materialised at all.
        if delta.fmt != "bf16":
            raise HTTPException(status_code=400, detail="Sparse deltas must be bf16")
        try: base_bytes = int(body.get("baseBytes") or 0)
        except (TypeError, ValueError): base_bytes = 0
        if base_bytes < SPARSE_HEADER_BYTES or base_bytes > SPARSE_HEADER_BYTES + self.model_size * SPARSE_ENTRY_BYTES:
            raise HTTPException(status_code=400, detail="Invalid baseBytes")
        try:
            block = read_exact(f, base_bytes)
            idx, vals = parse_sparse_block(block, self.model_size)
        except ValueError as e: raise HTTPException(status_code=400, detail=f"Invalid sparse delta: {e}")
        if idx.numel() and (int(idx.min()) < 0 or int(idx.max()) >= self.model_size):
            raise HTTPException(status_code=400, detail="Sparse index out of range")
        if not bool(torch.isfinite(vals).all()):
            ban_subnet(self.publog, client_ip, "submitted NaN/Inf delta")
            raise HTTPException(status_code=400, detail="Invalid delta (NaN/Inf)")
        if vals.numel() == 0:
            raise HTTPException(status_code=400, detail="Empty sparse delta")
        # No dense scatter on the hot path: `index_add_` does not care about order.
        # Canonicalising (sort + sum repeats) is done once here, so the block on disk
        # is what every later reader wants and its entry-list norm is already the norm
        # of the vector that will be applied.
        idx, vals, canonical = canonical_sparse(idx, vals)
        if not canonical:
            log.info(f"🔀 {client_key}: sparse block canonicalised "
                     f"({base_bytes}B → {SPARSE_HEADER_BYTES + idx.numel() * SPARSE_ENTRY_BYTES}B)")
            block = encode_sparse_block(idx, vals, self.model_size)
        delta.sparse_idx, delta.sparse_vals, delta.sparse_block = idx, vals, block
        delta.norm = float(vals.norm().item())

    def _read_dense(self, f: BinaryIO, delta: UploadedDelta, client_ip: str) -> None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".delta", dir=str(self.work)) as tdf:
            delta.dense_path = tdf.name
        bpp = BYTES_PER_PARAM[delta.fmt]
        norm_sq = 0.0; offset = 0
        with open(delta.dense_path, 'wb') as td:
            while offset < self.model_size:
                read_params = min(CHUNK_PARAMS, self.model_size - offset)
                chunk_bytes = f.read(read_params * bpp)
                if not chunk_bytes or len(chunk_bytes) < read_params * bpp:
                    raise HTTPException(status_code=400, detail="Incomplete base delta payload")
                td.write(chunk_bytes)
                chunk_t = decode(bytearray(chunk_bytes), delta.fmt)
                if torch.isnan(chunk_t).any() or torch.isinf(chunk_t).any():
                    ban_subnet(self.publog, client_ip, "submitted NaN/Inf delta")
                    raise HTTPException(status_code=400, detail="Invalid delta (NaN/Inf)")
                norm_sq += torch.sum(chunk_t * chunk_t).item()
                offset += read_params; del chunk_t
        delta.norm = math.sqrt(norm_sq)

    def _strip(self, delta: UploadedDelta, client_key: str) -> None:
        # Strip the dense delta to the sparse path's density before storing it, so every
        # delta in a pool carries the same scale (a full bf16 vector's norm is ~5.7x a
        # top-1/32 one, which would weight a dense peer 5.7x in the pool mean). It also
        # keeps 1.26 GB off the disk. Only bf16 can be stripped here: the temp file is
        # in the client's own format, and every real dense upload is bf16.
        frac = self.gate.codecs.sparse_frac
        stripped = None if delta.fmt != "bf16" else top_k(delta.dense_path, self.model_size, frac, self.mem_guard)
        if stripped is None:
            log.warning(f"⚠️ {client_key}: dense delta kept dense (fmt={delta.fmt}, "
                        f"strip unavailable) — the pool mean will mix scales")
            return
        delta.sparse_idx, delta.sparse_vals = stripped
        delta.sparse_block = encode_sparse_block(*stripped, self.model_size)
        delta.norm = float(delta.sparse_vals.norm().item())
        delta.discard()     # the dense values; no engram rows have been read yet
        log.info(f"📉 {client_key}: dense delta stripped to top-"
                 f"{frac:.5f} → {delta.sparse_idx.numel():,} entries, "
                 f"‖δ‖={delta.norm:.2f}, {len(delta.sparse_block) / 2**20:.1f} MB")

    def _read_engram(self, f: BinaryIO, count: int, delta: UploadedDelta, client_key: str, client_ip: str) -> None:
        idx_bytes = read_exact(f, count * 4)
        if len(idx_bytes) < count * 4:
            raise HTTPException(status_code=400, detail="Incomplete engram payload")
        indices = np.frombuffer(bytearray(idx_bytes), dtype=np.uint32)
        if np.any(indices >= self.engram_buckets):
            raise HTTPException(status_code=400, detail="Invalid engram index")
        if len(np.unique(indices)) != len(indices):
            raise HTTPException(status_code=400, detail="Duplicate engram indices")
        delta.engram_indices = indices
        # Stream & validate/clip engram rows to a temp file in bounded chunks (~25 MB fp32)
        # instead of holding raw bytes + bytearray + bf16 + fp32 (~2.8 GB per upload!).
        with tempfile.NamedTemporaryFile(delete=False, suffix=".engram", dir=str(self.work)) as tef:
            delta.engram_path = tef.name
        limit = self.limits["ENGRAM_ROW_NORM_MAX"]
        clipped_rows = 0
        with open(delta.engram_path, "wb") as out:
            for start in range(0, count, ENGRAM_IO_ROWS):
                values = self._read_engram_rows(f, min(ENGRAM_IO_ROWS, count - start), delta)
                if not bool(torch.isfinite(values).all()):
                    ban_subnet(self.publog, client_ip, "NaN/Inf engram delta")
                    raise HTTPException(status_code=400, detail="Invalid engram delta (NaN/Inf)")
                rn = values.norm(dim=1)
                over = rn > limit
                if bool(over.any()):
                    clipped_rows += int(over.sum().item())
                    values.mul_(torch.clamp(limit / rn.clamp_min(1e-12), max=1.0).unsqueeze(1))
                out.write(encode_bf16(values))
                del values, rn, over
        if clipped_rows > 0:
            log.warning(f"⚠️ {client_key}: clipping {clipped_rows} engram rows")

    def _read_engram_rows(self, f: BinaryIO, rows: int, delta: UploadedDelta) -> torch.Tensor:
        q4 = delta.engram_codec == "q4"
        size = rows * (engram_q4_row_bytes(self.engram_dim) if q4 else self.engram_dim * BYTES_PER_PARAM[delta.fmt])
        raw = read_exact(f, size)
        if len(raw) < size:
            raise HTTPException(status_code=400, detail="Incomplete engram payload")
        if not q4: return decode(bytearray(raw), delta.fmt).reshape(rows, self.engram_dim)
        try: return decode_engram_q4_rows(raw, rows, self.engram_dim)
        except ValueError as e: raise HTTPException(status_code=400, detail=f"Invalid engram q4 payload: {e}")
