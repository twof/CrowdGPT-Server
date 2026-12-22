"""Uploading the weights to Hugging Face: which files, when, and what happens when it fails."""
import json
import struct
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from crowdgpt_server.model.dependencies import ModelSpec
from crowdgpt_server.model.publication import PublicationState
from crowdgpt_server.model.state import ModelState
from crowdgpt_server.publishing import uploader as uploader_module
from crowdgpt_server.publishing.safetensors_file import export_f32_file, export_tensor
from crowdgpt_server.publishing.uploader import WeightUploader

BASIC = {"model_bf16.safetensors", "engram_bf16.safetensors", "training_state.json"}
FULL = BASIC | {"model_fp32.safetensors", "engram_fp32.safetensors"}
CONFIG = {k: 1 for k in ("vocabSize", "dim", "nLayers", "nHeads", "nKvHeads", "headDim", "maxSeqLen", "mlpHidden", "weightTying",
                         "numEntryLayers", "numCoreLayers", "numExitLayers", "numLoops", "maxLoops", "effectiveLayers", "engramLayer",
                         "mtpWeight", "zLossWeight", "embShared")} | {"architecture": "SotaGPT"}


def read(path):
    raw = path.read_bytes(); n = struct.unpack("<Q", raw[:8])[0]
    info = json.loads(raw[8:8 + n])["weights"]
    dtype = {"BF16": torch.bfloat16, "F32": torch.float32}[info["dtype"]]
    return info["shape"], torch.frombuffer(bytearray(raw[8 + n:]), dtype=dtype).float()


# ---- the file format ---------------------------------------------------------------

@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_a_tensor_and_a_file_export_the_same(tmp_path, dtype):
    from safetensors.torch import load_file
    values = torch.arange(24, dtype=torch.float32) / 7
    (tmp_path / "src.f32").write_bytes(values.numpy().tobytes())
    size = export_tensor(tmp_path / "a", values.view(4, 6), dtype)
    drop = mock.Mock()
    assert export_f32_file(tmp_path / "b", tmp_path / "src.f32", 24, dtype, drop_cache=drop, piece=7) == size
    drop.assert_called_once_with(tmp_path / "src.f32")
    assert (tmp_path / "a").read_bytes() == (tmp_path / "b").read_bytes()
    assert torch.equal(load_file(tmp_path / "a")["weights"], values.to(dtype))


def test_a_bad_export_is_an_error(tmp_path):
    (tmp_path / "short.f32").write_bytes(b"\0" * 8)
    with pytest.raises(RuntimeError, match="short read"):
        export_f32_file(tmp_path / "out", tmp_path / "short.f32", 24, torch.float32, drop_cache=lambda p: None)
    with pytest.raises(ValueError): export_tensor(tmp_path / "out", torch.zeros(2), torch.float16)


# ---- uploading ---------------------------------------------------------------------

class Rig:
    def __init__(self, tmp, **overrides):
        self.uploads, self.events, self.on_hub, self.sleeps = [], [], [], []
        self.failures, self.gb, self.disk = 0, 99.0, 1 << 40
        self.model = ModelState(weights=torch.ones(6), engram_weights=torch.ones(4), step=9)
        self.published = PublicationState()
        self.repo = SimpleNamespace(repo_id="org/model", enabled=True, latest_revision=lambda: "newest", step_at=lambda rev: 9)
        self.average = SimpleNamespace(path=tmp / "avg.f32", engram_path=tmp / "avg_eng.f32", updates=0, decay=lambda: 0.0)
        self.queue_lock, self.round_state = threading.Lock(), {"current_round": 3, "is_aggregating": False}
        self.checkpoint = tmp / "model_latest.bin"
        self.tmp = tmp
        self.uploader = WeightUploader(**{**dict(
            repo=self.repo, downloads=SimpleNamespace(announce=self._announce), published=self.published, api=lambda: self,
            model=self.model, spec=ModelSpec("v1.6", CONFIG, 6, 4, 2), engram_buckets=2, average=self.average, latest_checkpoint=self.checkpoint,
            work_dir=tmp, data_dir=tmp, round_state=self.round_state, queue_lock=self.queue_lock,
            publog=SimpleNamespace(event=lambda name, **kw: self.events.append((name, kw))),
            fp32_hours=24.0, average_hours=6.0, max_steps=20, min_interval_s=1500.0, interval_hours=2.0,
            available_gb=lambda: self.gb, free_disk=lambda: self.disk, drop_cache=lambda *a, **k: None, trim_heap=lambda: 0.0), **overrides})

    def _announce(self, revision, step):
        self.published.revision, self.published.step = revision, step
        return True

    def list_repo_files(self, repo_id, repo_type): return self.on_hub

    def upload_folder(self, *, folder_path, repo_id, repo_type, commit_message):
        if self.failures: self.failures -= 1; raise RuntimeError("hub down")
        assert not self.queue_lock.locked(), "aggregation must not wait for the network"
        files = {p.name: p for p in Path(folder_path).iterdir()}
        self.uploads.append(set(files)); self.message = commit_message
        self.state = json.loads(files["training_state.json"].read_text())
        self.tensors = {n: read(p) for n, p in files.items() if n.endswith(".safetensors")}
        return SimpleNamespace(oid=f"commit{len(self.uploads)}")


@pytest.fixture
def rig(tmp_path, monkeypatch):
    rig = Rig(tmp_path)
    # Only in this module: other threads of the process sleep too.
    monkeypatch.setattr(uploader_module, "time", SimpleNamespace(time=time.time, sleep=rig.sleeps.append))
    return rig


def test_fp32_goes_along_only_once_a_day(rig):
    assert rig.uploader.upload() and rig.uploader.upload()
    assert rig.uploads == [FULL, BASIC]
    rig.uploader.uploaded_at["fp32"] -= 24 * 3600 + 1
    rig.uploader.upload()
    assert rig.uploads[-1] == FULL
    assert rig.message == "Update step 9 round 3" and rig.published.revision == "commit3" and rig.published.last_upload > 0
    assert rig.events[0] == ("hf_upload", {"step": 9, "fp32": True, "ema": False})
    assert rig.tensors["model_bf16.safetensors"][0] == [6] and rig.tensors["engram_fp32.safetensors"][0] == [4]
    assert [p.name for p in rig.tmp.glob("hf_upload_*")] == []


@pytest.mark.parametrize("gb, disk", [(1.0, 1 << 40), (99.0, 1 << 30)])
def test_fp32_waits_for_memory_and_disk(rig, gb, disk):
    rig.gb, rig.disk = gb, disk
    assert rig.uploader.upload() and rig.uploads == [BASIC]
    assert rig.uploader.uploaded_at["fp32"] == 0.0      # still due


def test_the_average_goes_along_when_there_is_one(rig):
    rig.average.updates, rig.average.decay = 2, lambda: 0.9
    rig.average.path.write_bytes(torch.full((6,), 2.0).numpy().tobytes())
    rig.uploader.upload()
    assert rig.uploads[0] == FULL | {"model_ema_bf16.safetensors"}
    assert rig.tensors["model_ema_bf16.safetensors"][1].tolist() == [2.0] * 6
    rig.uploader.upload()
    assert rig.uploads[1] == BASIC      # every 6 hours


def test_the_description_of_the_model(rig):
    rig.uploader.upload()
    assert rig.state["globalStep"] == 9 and rig.state["modelSize"] == 6 and rig.state["engramBuckets"] == 2 and rig.state["engramDim"] == 2
    assert "numLoops" not in rig.state
    rig.uploader.spec = ModelSpec("v1.7", {**CONFIG, "architecture": "CrowdV17"}, 6, 4, 2); rig.uploader.looped = True
    rig.uploader.upload()
    assert rig.state["numLoops"] == 1 and rig.state["modelVersion"] == "v1.7"


def test_a_failed_upload_is_retried_then_given_up(rig):
    rig.failures = 2
    assert rig.uploader.upload() and rig.sleeps == [5, 10]
    rig.failures = 9
    assert not rig.uploader.upload(retries=1)
    assert not rig.uploader.lock.locked() and not list(rig.tmp.glob("hf_upload_*"))


def test_off_means_off(rig):
    rig.repo.enabled = False
    assert not rig.uploader.upload() and not rig.uploader.due(1e9)
    rig.uploader.sync()
    assert rig.uploads == []


# ---- when --------------------------------------------------------------------------

@pytest.mark.parametrize("behind, waited, attempted, due", [
    (25, 600, None, False), (25, 1600, None, True), (25, 1600, 100, False), (5, 1600, None, False), (5, 7201, None, True), (0, 7201, None, False)])
def test_an_upload_is_due(rig, behind, waited, attempted, due):
    rig.model.step, rig.published.step, rig.published.last_upload = 3100, 3100 - behind, 1000.0
    now = 1000.0 + waited
    rig.uploader.last_attempt = now - attempted if attempted else 0.0
    assert rig.uploader.due(now) is due


def test_no_upload_is_due_while_busy(rig):
    rig.published.last_upload = 1.0
    assert rig.uploader.due(1e6)
    with rig.uploader.lock: assert not rig.uploader.due(1e6)
    rig.round_state["is_aggregating"] = True
    assert not rig.uploader.due(1e6)


# ---- startup -----------------------------------------------------------------------

def test_startup_adopts_the_commit_of_this_step(rig):
    rig.on_hub = sorted(BASIC)
    rig.uploader.sync()
    assert rig.uploads == [] and rig.published.revision == "newest" and rig.published.last_upload > 0


def test_startup_fills_an_incomplete_repository(rig):
    rig.uploader.sync()
    assert len(rig.uploads) == 1


def test_startup_uploads_newer_weights_only_from_a_checkpoint(rig):
    rig.on_hub, rig.model.step = sorted(BASIC), 12
    rig.uploader.sync()
    assert rig.uploads == []            # freshly initialized weights must not replace trained ones
    rig.checkpoint.write_bytes(b"")
    rig.uploader.sync()
    assert len(rig.uploads) == 1
    rig.model.step = 5                  # the hub is ahead: leave it alone
    rig.uploader.sync()
    assert len(rig.uploads) == 1
