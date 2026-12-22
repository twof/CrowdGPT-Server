"""Unit tests for 4-bit (q4) engram delta codec and old-client rolling-upgrade guardrails.

Covers:
1. Row-major per-128-block symmetric q4 codec (`engram_q4_row_bytes`,
   `encode_engram_q4_rows`, `decode_engram_q4_rows`): wire size, accuracy
   (cosine > 0.99), odd/non-multiple-of-128 widths, zero/extreme values,
   chunked streaming equivalence, and malformed/NaN/negative-scale rejection.
2. `CROWDGPT_SPARSE_FRAC` and `CROWDGPT_DENSE_DELTA_POLICY` env wiring; the refusals are in
   test_task_requirements.py.

Reading uploaded engram rows is tested in test_delta_reader.py.
"""

import unittest
from unittest import mock

import numpy as np

from server_source import SERVER_PY
SOURCE = SERVER_PY.read_text(encoding="utf-8")


try:
    import torch
    from crowdgpt_server.deltas import engram
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "needs torch")
class EngramQ4CodecTests(unittest.TestCase):
    def setUp(self):
        small = mock.patch.object(engram, "ENGRAM_IO_ROWS", 16)
        small.start()
        self.addCleanup(small.stop)

    def test_row_bytes_formula(self):
        fn = engram.engram_q4_row_bytes
        # Production dim=1536: 12 * 2B scales + 768B packed nibbles = 792 B (vs 3072 B bf16 = 3.88x)
        self.assertEqual(fn(1536), 792)
        self.assertEqual(fn(128), 66)
        self.assertEqual(fn(129), 69)
        self.assertEqual(fn(1), 3)
        self.assertEqual(fn(4), 4)
        with self.assertRaises(ValueError):
            fn(0)
        with self.assertRaises(ValueError):
            fn(-8)

    def test_roundtrip_accuracy_1536(self):
        torch.manual_seed(42)
        rows = torch.randn(40, 1536, dtype=torch.float32) * 0.01
        # Exact zero row + sparse spike row + very small subnormal-underflow row
        rows[0].zero_()
        rows[1] = 0.0
        rows[1, 17] = 0.25
        rows[1, 1535] = -0.18
        rows[2].fill_(1e-12)
        raw = engram.encode_engram_q4_rows(rows)
        self.assertEqual(len(raw), 40 * 792)
        dec = engram.decode_engram_q4_rows(raw, 40, 1536)
        self.assertEqual(tuple(dec.shape), (40, 1536))
        self.assertTrue(bool(torch.isfinite(dec).all()))
        # Zero row stays exact zero
        self.assertEqual(float(dec[0].abs().max()), 0.0)
        # Spike row preserves spikes tightly
        self.assertAlmostEqual(float(dec[1, 17]), 0.25, places=3)
        self.assertAlmostEqual(float(dec[1, 1535]), -0.18, places=3)
        # Global cosine across all rows > 0.99
        cos = float(torch.nn.functional.cosine_similarity(
            rows.reshape(1, -1), dec.reshape(1, -1)
        ).item())
        self.assertGreater(cos, 0.99)

    def test_roundtrip_non_multiple_of_128_and_odd_dims(self):
        torch.manual_seed(7)
        for dim in (1, 3, 4, 7, 127, 128, 129, 255, 257):
            rows = torch.randn(5, dim, dtype=torch.float32) * 0.05
            raw = engram.encode_engram_q4_rows(rows)
            self.assertEqual(len(raw), 5 * engram.engram_q4_row_bytes(dim))
            dec = engram.decode_engram_q4_rows(raw, 5, dim)
            self.assertEqual(tuple(dec.shape), (5, dim))
            self.assertTrue(bool(torch.isfinite(dec).all()))
            cos = float(torch.nn.functional.cosine_similarity(
                rows.reshape(1, -1), dec.reshape(1, -1)
            ).item())
            self.assertGreater(cos, 0.985, f"low cosine for dim={dim}: {cos}")

    def test_empty_zero_rows(self):
        raw = engram.encode_engram_q4_rows(torch.empty((0, 1536), dtype=torch.float32))
        self.assertEqual(raw, b"")
        dec = engram.decode_engram_q4_rows(b"", 0, 1536)
        self.assertEqual(tuple(dec.shape), (0, 1536))

    def test_chunked_streaming_matches_full_decode(self):
        torch.manual_seed(123)
        n_rows, dim = 50, 1536
        rows = torch.randn(n_rows, dim, dtype=torch.float32) * 0.02
        raw = engram.encode_engram_q4_rows(rows)
        full = engram.decode_engram_q4_rows(raw, n_rows, dim)
        rb = engram.engram_q4_row_bytes(dim)
        chunks = []
        for start in range(0, n_rows, 16):
            take = min(16, n_rows - start)
            piece = raw[start * rb:(start + take) * rb]
            chunks.append(engram.decode_engram_q4_rows(piece, take, dim))
        streamed = torch.cat(chunks, dim=0)
        self.assertTrue(torch.equal(full, streamed))

    def test_malformed_payloads_and_nibble_clamp(self):
        dim = 128
        rb = engram.engram_q4_row_bytes(dim)
        # Wrong length
        with self.assertRaises(ValueError):
            engram.decode_engram_q4_rows(b"\x00" * (rb - 1), 1, dim)
        with self.assertRaises(ValueError):
            engram.decode_engram_q4_rows(b"\x00" * (rb + 1), 1, dim)
        # Negative scale rejected
        neg_scale = np.array([-1.0], dtype="<f2").tobytes() + bytes([0x88] * (dim // 2))
        with self.assertRaises(ValueError):
            engram.decode_engram_q4_rows(neg_scale, 1, dim)
        # NaN / Inf scale yields non-finite output (caught by server isfinite guard)
        for bad_val in (float("nan"), float("inf")):
            bad_scale = np.array([bad_val], dtype="<f2").tobytes() + bytes([0x88] * (dim // 2))
            dec = engram.decode_engram_q4_rows(bad_scale, 1, dim)
            self.assertFalse(bool(torch.isfinite(dec).all()))
        # Corrupted nibble 0 (0 - 8 = -8) is clamped symmetrically to -7
        one_scale = np.array([1.0], dtype="<f2").tobytes() + bytes([0x00] * (dim // 2))
        dec = engram.decode_engram_q4_rows(one_scale, 1, dim)
        self.assertTrue(torch.allclose(dec, torch.full((1, dim), -7.0)))


class EngramGuardrailAndVersionGateTests(unittest.TestCase):
    def test_server_source_wires_env_knobs_and_gates(self):
        self.assertIn('os.getenv("CROWDGPT_SPARSE_FRAC"', SOURCE)
        self.assertIn('os.getenv("CROWDGPT_DENSE_DELTA_POLICY"', SOURCE)
        self.assertIn('os.getenv("CROWDGPT_ENGRAM_CODEC"', SOURCE)
        self.assertIn('os.getenv("CROWDGPT_ENGRAM_CODEC_POLICY"', SOURCE)
        self.assertIn('os.getenv("CROWDGPT_MIN_CLIENT_VERSION"', SOURCE)


if __name__ == "__main__":
    unittest.main()
