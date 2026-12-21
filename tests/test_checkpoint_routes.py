"""The checkpoint download routes on a bare app."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

try:
    import torch
except ImportError as _missing:  # pragma: no cover
    raise unittest.SkipTest(f"needs torch: {_missing}")

from crowdgpt_server.model import router as model_router
from crowdgpt_server.model.dependencies import ModelFiles
from crowdgpt_server.model.encoding import stream_f32_file
from crowdgpt_server.model.state import ModelState

SECRET = "unit-test-admin-secret"
WEIGHTS = np.array([0.5, -1.0, 2.0, 4.0, -8.0], dtype=np.float32)   # exact in every format


def _decode(raw, fmt):
    if fmt == "fp8":
        return torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(torch.float8_e4m3fn).float().numpy()
    dtype = torch.float16 if fmt == "fp16" else torch.bfloat16
    return torch.frombuffer(bytearray(raw), dtype=torch.uint16).view(dtype).float().numpy()


class CheckpointRoutesTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        app = FastAPI()
        app.state.admin_secret = SECRET
        app.state.model = self.model = ModelState(step=7)
        app.state.model_files = ModelFiles(directory=self.dir, latest=self.dir / "model_latest.bin",
                                           engram_latest=self.dir / "engram_latest.bin", size=5, engram_size=3)
        app.include_router(model_router.router)
        self.client = TestClient(app)

    def test_downloads_in_each_format(self):
        WEIGHTS.tofile(self.dir / "model_latest.bin")
        for fmt in ("bf16", "fp16", "fp8", "unknown"):   # an unknown format falls back to bf16
            response = self.client.get("/api/checkpoint", params={"format": fmt})
            np.testing.assert_array_equal(_decode(response.content, fmt), WEIGHTS)
            self.assertEqual((response.headers["x-global-step"], response.headers["x-model-size"]), ("7", "5"))

    def test_the_step_is_read_on_each_request(self):
        WEIGHTS.tofile(self.dir / "model_latest.bin")
        self.model.step = 8
        self.assertEqual(self.client.get("/api/checkpoint").headers["x-global-step"], "8")

    def test_engram_download(self):
        WEIGHTS[:3].tofile(self.dir / "engram_latest.bin")
        response = self.client.get("/api/engram_checkpoint")
        np.testing.assert_array_equal(_decode(response.content, "bf16"), WEIGHTS[:3])
        self.assertEqual(response.headers["x-engram-size"], "3")

    def test_missing_files_are_404(self):
        self.assertEqual(self.client.get("/api/checkpoint").status_code, 404)
        self.assertEqual(self.client.get("/api/engram_checkpoint").status_code, 404)

    def test_streams_in_pieces_and_stops_at_a_short_file(self):
        path = self.dir / "w.bin"
        WEIGHTS.tofile(path)
        self.assertEqual([len(p) for p in stream_f32_file(path, 5, "bf16", piece=2)], [4, 4, 2])
        self.assertEqual([len(p) for p in stream_f32_file(path, 99, "bf16", piece=4)], [8, 2])

    def test_listing_needs_the_admin_secret(self):
        for name in ("model_step_3.bin", "model_step_12.bin", "model_step_bad.bin", "engram_step_12.bin"):
            (self.dir / name).write_bytes(b"1234")
        self.assertEqual(self.client.get("/api/checkpoints").status_code, 403)
        listed = self.client.get("/api/checkpoints", headers={"X-Admin-Secret": SECRET}).json()
        self.assertEqual((listed["current_step"], [c["step"] for c in listed["checkpoints"]]), (7, [12, 3]))


if __name__ == "__main__":
    unittest.main()
