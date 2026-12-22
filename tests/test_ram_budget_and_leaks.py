"""Regression tests for the <12 GB RAM budget and memory-leak fixes.

Covers:
1. Disk-backed bf16 weight snapshots: see test_weight_snapshots.py.
2. Container-aware `_avail_mem_gb()` (cgroup / CROWDGPT_MEM_LIMIT_GB) and 12 GB-safe
   HF upload guard thresholds.
3. Streaming chunked engram tail write, pool merge, and round aggregation
   (multi-chunk, multi-band, unsorted indices, row-norm clipping, NaN/Inf
   filtering, trust ramp) matching the exact mathematical reference.
4. Chunked `krum_stream.streaming_pairwise_sq_l2` for dense, mixed sparse+dense,
   and corrupt/NaN peers without holding full fp32 vectors simultaneously.
5. Zero-copy `load_model_weights` / `load_engram_weights` and `gc.collect()`
   heap-trim hygiene.
"""

import ast
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Optional
from unittest import mock

import numpy as np

from server_source import SERVER_PY
SOURCE = SERVER_PY.read_text(encoding="utf-8")
TREE = ast.parse(SOURCE, filename=str(SERVER_PY))


try:
    import torch
    from crowdgpt_server import krum_stream
    from crowdgpt_server.deltas import engram
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def _load_server_funcs(names, ns):
    body = []
    for node in TREE.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names:
            node.decorator_list = []
            body.append(node)
    found = {n.name for n in body}
    missing = set(names) - found
    if missing:
        raise AssertionError(f"Missing functions in server.py: {sorted(missing)}")
    exec(compile(ast.Module(body=body, type_ignores=[]), str(SERVER_PY), "exec"), ns)
    return ns


@unittest.skipUnless(HAS_TORCH, "needs torch")
class StreamingEngramTests(unittest.TestCase):
    def setUp(self):
        small = mock.patch.multiple(engram, ENGRAM_IO_ROWS=3, ENGRAM_BAND_BUCKETS=4)   # force multi-chunk I/O and multi-band processing
        small.start()
        self.addCleanup(small.stop)

    def _write_delta(self, path: Path, base_size: int, idx_list, vals_2d):
        meta = json.dumps({"tokensProcessed": 100}).encode("utf-8")
        with open(path, "wb") as f:
            f.write(struct.pack("<I", len(meta)))
            f.write(meta)
            f.write(b"\x00" * (base_size * 2))
            f.write(struct.pack("<I", len(idx_list)))
            if len(idx_list):
                f.write(np.asarray(idx_list, dtype=np.uint32).tobytes())
                bf = torch.tensor(vals_2d, dtype=torch.float32).to(torch.bfloat16)
                f.write(bf.contiguous().view(torch.uint16).numpy().tobytes())
        return SimpleNamespace(path=str(path), base_offset=4 + len(meta), base_bytes=base_size * 2)

    def test_write_engram_tail_from_file_multi_chunk_and_scale(self):
        with tempfile.TemporaryDirectory() as tmp:
            val_path = Path(tmp) / "eng.tmp"
            out_path = Path(tmp) / "out.bin"
            idx = np.array([15, 2, 9, 0, 12, 7, 4], dtype=np.uint32)
            vals = torch.randn(len(idx), 4, dtype=torch.float32).to(torch.bfloat16)
            val_path.write_bytes(vals.view(torch.uint16).numpy().tobytes())

            with open(out_path, "wb") as f:
                engram.write_engram_tail_from_file(f, idx, str(val_path), 4, scale=0.5)

            raw = out_path.read_bytes()
            cnt = struct.unpack("<I", raw[:4])[0]
            self.assertEqual(cnt, len(idx))
            got_idx = np.frombuffer(raw[4:4 + cnt * 4], dtype=np.uint32)
            got_vals = torch.frombuffer(bytearray(raw[4 + cnt * 4:]), dtype=torch.uint16).view(torch.bfloat16).reshape(cnt, 4).float()
            self.assertEqual(got_idx.tolist(), idx.tolist())
            self.assertTrue(torch.allclose(got_vals, (vals.float() * 0.5).to(torch.bfloat16).float(), atol=1e-2))

    def test_merge_engram_tails_streaming_matches_reference_unsorted_multiband(self):
        dim, nb = 4, 20
        torch.manual_seed(7)
        peers = [
            ([14, 1, 9, 3, 18, 0, 11], torch.randn(7, dim).tolist(), 0.25),
            ([3, 19, 1, 7, 14, 5], torch.randn(6, dim).tolist(), 0.50),
            ([11, 2, 18, 9, 12], torch.randn(5, dim).tolist(), 0.25),
        ]
        # Exact reference matching legacy engram_acc dict
        ref = {}
        for idxs, vals, w in peers:
            bf_vals = torch.tensor(vals, dtype=torch.float32).to(torch.bfloat16).float()
            for i, v in zip(idxs, bf_vals):
                if i not in ref:
                    ref[i] = [torch.zeros(dim, dtype=torch.float32), 0.0]
                ref[i][0] += v * w
                ref[i][1] += w

        with tempfile.TemporaryDirectory() as tmp:
            dfs, fds, ws = [], [], []
            try:
                for k, (idxs, vals, w) in enumerate(peers):
                    p = Path(tmp) / f"d{k}.bin"
                    dfs.append(self._write_delta(p, 8, idxs, vals))
                    fds.append(open(p, "rb"))
                    ws.append(w)
                out_p = Path(tmp) / "merged.bin"
                with open(out_p, "wb") as out_f:
                    count = engram.merge_engram_tails(fds, dfs, ws, dim, nb, out_f)
            finally:
                for f in fds:
                    f.close()

            self.assertEqual(count, len(ref))
            raw = out_p.read_bytes()
            got_cnt = struct.unpack("<I", raw[:4])[0]
            self.assertEqual(got_cnt, len(ref))
            got_idx = np.frombuffer(raw[4:4 + got_cnt * 4], dtype=np.uint32).tolist()
            got_vals = torch.frombuffer(bytearray(raw[4 + got_cnt * 4:]), dtype=torch.uint16).view(torch.bfloat16).reshape(got_cnt, dim).float()
            exp_idx = sorted(ref.keys())
            self.assertEqual(got_idx, exp_idx)
            exp_vals = torch.stack([(ref[i][0] / ref[i][1]).to(torch.bfloat16).float() for i in exp_idx])
            self.assertTrue(torch.allclose(got_vals, exp_vals, atol=2e-2))

    def test_apply_engram_tails_streaming_matches_reference_with_clip_nan_and_trust(self):
        dim, nb = 4, 20
        row_lim = 1.5
        lr = 0.7
        ftw = 0.6
        # Include: normal row, over-norm row (clipped), NaN row (dropped), out-of-range idx (skipped)
        d0_idx = [15, 2, 9, 4, 25]
        d0_val = [[0.2, -0.3, 0.1, 0.4], [10.0, 0.0, 0.0, 0.0], [float("nan"), 1.0, 0.0, 0.0], [0.5, 0.5, -0.5, 0.5], [1.0, 1.0, 1.0, 1.0]]
        d1_idx = [9, 2, 12, 0, 15, 6]
        d1_val = [[0.4, 0.2, -0.2, 0.1], [0.0, 2.0, 0.0, 0.0], [0.3, -0.3, 0.3, -0.3], [0.1, 0.2, 0.3, 0.4], [-0.2, 0.3, 0.2, -0.1], [5.0, 5.0, 0.0, 0.0]]
        specs_raw = [(d0_idx, d0_val, 0.4, 0.2), (d1_idx, d1_val, 0.5, 0.3)]

        # Reference calculation
        ref_eng = torch.zeros(nb * dim, dtype=torch.float32)
        acc = {}
        for idxs, vals, weight, eff in specs_raw:
            evf = torch.tensor(vals, dtype=torch.float32).to(torch.bfloat16).float()
            rn = evf.norm(dim=1)
            ok = torch.isfinite(rn)
            rscale = torch.where(ok, torch.clamp(row_lim / rn.clamp_min(1e-12), max=1.0), torch.zeros_like(rn))
            evf = torch.where(ok.unsqueeze(1), evf, torch.zeros_like(evf)) * rscale.unsqueeze(1)
            for idx, val, okk in zip(idxs, evf, ok.tolist()):
                if not okk or not (0 <= idx < nb):
                    continue
                if idx not in acc:
                    acc[idx] = [torch.zeros(dim, dtype=torch.float32), 0.0, 0.0]
                acc[idx][0] += val * eff
                acc[idx][1] += weight
                acc[idx][2] += eff
        for idx, (vs, ws, weff) in acc.items():
            if weff > 0:
                trust = min(1.0, ws / ftw)
                ref_eng[idx * dim:(idx + 1) * dim] += vs * (lr * trust)

        with tempfile.TemporaryDirectory() as tmp:
            delta_specs = []
            for k, (idxs, vals, weight, eff) in enumerate(specs_raw):
                p = Path(tmp) / f"agg_{k}.bin"
                df = self._write_delta(p, 8, idxs, vals)
                delta_specs.append((str(p), df, weight, eff))
            got_eng = torch.zeros(nb * dim, dtype=torch.float32)
            engram.apply_engram_tails(delta_specs, dim, nb, row_lim, lr, ftw, got_eng)

        self.assertTrue(torch.allclose(got_eng, ref_eng, atol=1e-5), (got_eng - ref_eng).abs().max())


@unittest.skipUnless(HAS_TORCH, "needs torch")
class ChunkedKrumPairwiseTests(unittest.TestCase):
    def _write_dense(self, path: Path, vec: torch.Tensor):
        meta = json.dumps({"tokensProcessed": 10}).encode("utf-8")
        with open(path, "wb") as f:
            f.write(struct.pack("<I", len(meta)))
            f.write(meta)
            f.write(vec.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes())
        return krum_stream.open_delta(str(path), int(vec.numel()))

    def _write_sparse(self, path: Path, vec: torch.Tensor):
        nz = torch.nonzero(vec != 0, as_tuple=False).view(-1)
        idx = nz.numpy().astype(np.uint32)
        vals = vec[nz].to(torch.bfloat16).contiguous().view(torch.uint16).numpy()
        block = b"SPK1" + struct.pack("<II", len(idx), int(vec.numel())) + idx.tobytes() + vals.tobytes()
        meta = json.dumps({"tokensProcessed": 10, "baseCodec": "sparse",
                           "baseBytes": len(block), "baseCount": len(idx)}).encode("utf-8")
        with open(path, "wb") as f:
            f.write(struct.pack("<I", len(meta)))
            f.write(meta)
            f.write(block)
        return krum_stream.open_delta(str(path), int(vec.numel()))

    def test_mixed_dense_sparse_and_nan_peers_match_exact_l2(self):
        torch.manual_seed(123)
        n_params = 1024
        v0 = torch.randn(n_params)
        v1 = torch.zeros(n_params)
        v1[::7] = torch.randn(len(v1[::7]))
        v2 = torch.randn(n_params)
        v2[500] = float("nan")
        with tempfile.TemporaryDirectory() as tmp:
            d0 = self._write_dense(Path(tmp) / "d0.bin", v0)
            d1 = self._write_sparse(Path(tmp) / "d1.bin", v1)
            d2 = self._write_dense(Path(tmp) / "d2.bin", v2)
            dist, bad, sq = krum_stream.streaming_pairwise_sq_l2([d0, d1, d2])

        self.assertEqual(bad, [False, False, True])
        q0 = v0.to(torch.bfloat16).double()
        q1 = v1.to(torch.bfloat16).double()
        self.assertAlmostEqual(float(sq[0]), float((q0 * q0).sum()), places=2)
        self.assertAlmostEqual(float(sq[1]), float((q1 * q1).sum()), places=2)
        self.assertEqual(float(sq[2]), 0.0)
        self.assertAlmostEqual(float(dist[0, 1]), float(((q0 - q1) ** 2).sum()), places=2)
        self.assertAlmostEqual(float(dist[0, 2]), float(sq[0]), places=2)
        self.assertAlmostEqual(float(dist[1, 2]), float(sq[1]), places=2)


class MemoryGuardsAndTelemetryTests(unittest.TestCase):
    def test_avail_mem_gb_respects_env_limit_and_cgroup_helper(self):
        ns = _load_server_funcs(("_avail_mem_gb",), {
            "os": os, "Optional": Optional,
            "_HAS_PSUTIL": False,
            "_cgroup_avail_mem_gb": lambda: 7.2,
            "_rss_mb": lambda: 5120.0,  # 5.0 GiB
        })
        old = os.environ.get("CROWDGPT_MEM_LIMIT_GB")
        try:
            os.environ["CROWDGPT_MEM_LIMIT_GB"] = "12"
            # min(cgroup=7.2, env=12-5=7.0) == 7.0
            self.assertAlmostEqual(ns["_avail_mem_gb"](), 7.0, places=3)
            os.environ["CROWDGPT_MEM_LIMIT_GB"] = "0"
            self.assertAlmostEqual(ns["_avail_mem_gb"](), 7.2, places=3)
        finally:
            if old is None:
                os.environ.pop("CROWDGPT_MEM_LIMIT_GB", None)
            else:
                os.environ["CROWDGPT_MEM_LIMIT_GB"] = old

    def test_hf_upload_guard_is_12gb_container_compatible_and_gc_trims(self):
        self.assertIn('_mem_guard(2.0, "HF weights upload")', SOURCE)
        self.assertIn("_cgroup_avail_mem_gb", SOURCE)
        self.assertNotIn("torch.from_numpy(buf.copy())", SOURCE)
        self.assertNotIn("torch.from_numpy(buf_eng.copy())", SOURCE)
        # No bare gc.collect() without _trim_heap() on same or next line
        lines = SOURCE.splitlines()
        missing = []
        for i, line in enumerate(lines):
            if "gc.collect()" in line and "_trim_heap()" not in line:
                nxt = lines[i + 1] if i + 1 < len(lines) else ""
                if "_trim_heap()" not in nxt:
                    missing.append(i + 1)
        self.assertEqual(missing, [], f"Bare gc.collect() at lines {missing}")


if __name__ == "__main__":
    unittest.main()
