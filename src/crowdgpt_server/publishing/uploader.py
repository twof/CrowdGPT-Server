"""Uploads the weights to Hugging Face, so that clients can download them from there."""
import gc
import json
import logging
import shutil
import tempfile
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

from crowdgpt_server.model.average import WeightAverage
from crowdgpt_server.model.dependencies import ModelSpec
from crowdgpt_server.model.publication import PublicationState
from crowdgpt_server.model.state import ModelState
from crowdgpt_server.publishing.downloads import WeightDownloads
from crowdgpt_server.publishing.repository import WEIGHT_FILES, HubRepository
from crowdgpt_server.publishing.safetensors_file import export_f32_file, export_tensor

log = logging.getLogger(__name__)

RETRY_AFTER_S = 300.0       # between two periodic uploads, also after a failed one
CONFIG_FIELDS = ("architecture", "vocabSize", "dim", "nLayers", "nHeads", "nKvHeads", "headDim", "maxSeqLen", "mlpHidden", "weightTying")
LOOPED_FIELDS = ("numEntryLayers", "numCoreLayers", "numExitLayers", "numLoops", "maxLoops", "effectiveLayers",
                 "engramLayer", "mtpWeight", "zLossWeight", "embShared")


def _commit_sha(commit_info) -> Optional[str]:
    if commit_info is None: return None
    for attr in ("commit_oid", "oid", "commit_id", "sha"):
        v = getattr(commit_info, attr, None)
        if v: return str(v)
    url = getattr(commit_info, "commit_url", None)
    if url: return str(url).rstrip("/").split("/")[-1]
    return None


@dataclass(kw_only=True)
class WeightUploader:
    repo: HubRepository
    downloads: WeightDownloads
    published: PublicationState
    api: Callable[[], Any]          # a huggingface_hub.HfApi with the write token
    model: ModelState
    spec: ModelSpec
    looped: bool = False            # a v1.7 model, whose layers repeat
    engram_buckets: int
    average: WeightAverage
    latest_checkpoint: Path
    work_dir: Path                  # where the files are written before the upload
    data_dir: Path                  # rounds and nutrition label, uploaded along
    round_state: dict
    queue_lock: Any                 # AggregationQueue.lock: the weights do not change while it is held
    publog: Any

    # Hours between two uploads of the large files: 0 = every upload, negative = never.
    fp32_hours: float
    average_hours: float
    # A periodic upload is due `max_steps` behind (0 = off) and `min_interval_s` after the last, or after `interval_hours`.
    max_steps: int
    min_interval_s: float
    interval_hours: float

    available_gb: Callable[[], float]
    free_disk: Callable[[], int]
    drop_cache: Callable[..., None]
    trim_heap: Callable[[], Any]

    lock: Any = field(default_factory=threading.Lock)       # held during an upload
    last_attempt: float = 0.0                               # when the last periodic upload was started
    uploaded_at: Dict[str, float] = field(default_factory=lambda: {"fp32": 0.0, "ema": 0.0})

    def due(self, now: Optional[float] = None) -> bool:
        """True when online steps have drifted far enough behind HF to push a bf16 update."""
        if not self.repo.enabled or self.round_state.get("is_aggregating") or self.lock.locked():
            return False
        if int(self.model.step) <= 0:
            return False
        steps_behind = int(self.model.step) - int(self.published.step)
        if steps_behind <= 0:
            return False
        now = time.time() if now is None else float(now)
        if self.last_attempt > 0.0 and (now - self.last_attempt) < RETRY_AFTER_S:
            return False
        since_s = max(0.0, now - float(self.published.last_upload))
        if self.max_steps > 0 and steps_behind >= self.max_steps and since_s >= self.min_interval_s:
            return True
        return self.interval_hours > 0 and since_s >= float(self.interval_hours) * 3600.0

    def upload(self, retries: int = 3) -> bool:
        if not self.repo.enabled: return False
        with self.lock:
            for attempt in range(1, retries + 1):
                temp_dir = None
                try:
                    log.info(f"🤗 Uploading to HF (attempt {attempt}/{retries})")
                    api = self.api()
                    temp_dir = Path(tempfile.mkdtemp(prefix="hf_upload_", dir=str(self.work_dir)))
                    if self._upload_once(api, temp_dir): return True
                except Exception as e:
                    log.error(f"❌ HF upload failed (attempt {attempt}): {e}")
                    if attempt < retries: time.sleep(5 * attempt)
                finally:
                    if temp_dir is not None and temp_dir.exists():
                        shutil.rmtree(temp_dir, ignore_errors=True)
            return False

    def sync(self) -> None:
        """At startup: offer the newest commit if it holds the current step, or upload if it is behind."""
        if not self.repo.enabled: return
        try:
            files = set(self.api().list_repo_files(self.repo.repo_id, repo_type="model"))
            missing = [f for f in WEIGHT_FILES + ["training_state.json"] if f not in files]
            if missing:
                log.warning(f"⚠️ Missing HF files: {missing}"); self.upload(); return
            rev = self.repo.latest_revision()
            if not rev: return
            step = self.repo.step_at(rev)
            if step is None: return
            if step == self.model.step:
                if self.downloads.announce(rev, self.model.step) and self.published.last_upload == 0:
                    self.published.last_upload = time.time()
            elif step < self.model.step and self.latest_checkpoint.exists(): self.upload()
        except Exception as e: log.error(f"❌ HF sync failed: {e}")

    def _upload_once(self, api, folder: Path) -> bool:
        now = time.time()
        want_fp32 = self._is_time("fp32", self.fp32_hours, now)
        fp32 = want_fp32 and self.available_gb() > 4.5 and self.free_disk() > 25 * 1024**3
        if want_fp32 and not fp32:
            log.info("⚠️ Skipping FP32 HF uploads to preserve RAM/disk")
        ema = (self.average.decay() > 0.0 and self.average.updates > 0 and self.average.path.exists()
               and self._is_time("ema", self.average_hours, now) and self.free_disk() > 15 * 1024**3)
        files = self._files(fp32, ema)
        # Snapshot under the queue's lock so online updates cannot tear the checkpoint
        # mid-serialization or desync model_bf16, engram_bf16, and globalStep.
        with self.queue_lock:
            step = int(self.model.step)
            round_no = int(self.round_state["current_round"])
            for name, dtype, source in files:
                if not self._export(folder / name, dtype, source): continue
                self.drop_cache(folder / name, sync=True)
                gc.collect(); self.trim_heap()
        with open(folder / "training_state.json", 'w', encoding='utf-8') as f: json.dump(self._describe(step), f, indent=2)
        for source, name in (("public_rounds.jsonl", "rounds.jsonl"), ("nutrition.json", "nutrition.json")):
            if (self.data_dir / source).exists(): shutil.copy2(self.data_dir / source, folder / name)
        commit = api.upload_folder(folder_path=str(folder), repo_id=self.repo.repo_id, repo_type="model",
                                   commit_message=f"Update step {step} round {round_no}")
        rev = _commit_sha(commit) or self.repo.latest_revision()
        if not rev or not self.downloads.announce(rev, step): return False
        self.published.last_upload = time.time()
        if fp32: self.uploaded_at["fp32"] = self.published.last_upload
        if ema: self.uploaded_at["ema"] = self.published.last_upload
        self.publog.event("hf_upload", step=step, fp32=fp32, ema=ema)
        log.info(f"✅ Uploaded to HF at step {step} (fp32={fp32}, ema={ema})")
        return True

    def _is_time(self, kind: str, hours: float, now: float) -> bool:
        if hours < 0.0: return False
        last = self.uploaded_at[kind]
        return hours == 0.0 or last == 0.0 or (now - last) >= hours * 3600.0

    def _files(self, fp32: bool, ema: bool) -> List[Tuple[str, torch.dtype, str]]:
        files = [("model_bf16.safetensors", torch.bfloat16, "model"), ("engram_bf16.safetensors", torch.bfloat16, "engram")]
        if fp32:
            files += [("model_fp32.safetensors", torch.float32, "model"), ("engram_fp32.safetensors", torch.float32, "engram")]
        if ema:
            files.append(("model_ema_bf16.safetensors", torch.bfloat16, "ema_model"))
            if self.average.engram_path.exists(): files.append(("engram_ema_bf16.safetensors", torch.bfloat16, "ema_engram"))
        return files

    def _export(self, path: Path, dtype: torch.dtype, source: str) -> bool:
        """Write one file. False if the model has no engram to write."""
        engram = self.model.engram_weights
        if source in ("engram", "ema_engram") and engram is None: return False
        if source == "model": export_tensor(path, self.model.weights.cpu(), dtype)
        elif source == "engram": export_tensor(path, engram.cpu(), dtype)
        elif source == "ema_model": export_f32_file(path, self.average.path, self.spec.size, dtype, drop_cache=self.drop_cache)
        else: export_f32_file(path, self.average.engram_path, int(engram.numel()), dtype, drop_cache=self.drop_cache)
        return True

    def _describe(self, step: int) -> dict:
        config = self.spec.config
        return {"modelVersion": self.spec.version, **{k: config[k] for k in CONFIG_FIELDS},
                "engramBuckets": self.engram_buckets, "engramDim": self.spec.engram_dim,
                **({k: config[k] for k in LOOPED_FIELDS} if self.looped else {}),
                "globalStep": step, "modelSize": self.spec.size, "engramParams": self.spec.engram_size,
                "weightEmaUpdates": self.average.updates,
                "uploadedAt": datetime.now(timezone.utc).isoformat()}
