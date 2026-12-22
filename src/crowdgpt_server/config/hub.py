"""Which Hugging Face repositories are used, and how often the weights are uploaded."""
import os
from dataclasses import dataclass

from .env import env_float, env_int

HF_UPLOAD_INTERVAL_HOURS = 2


def hub_repo_id(model_version: str) -> str:
    return os.getenv("CROWDGPT_HF_REPO_ID") or ("CrowdGPT/Crowd-v1.7" if model_version == "v1.7" else "Vxtzq/Crowd-v1.6")


def dataset_repo_id(model_version: str) -> str:
    return os.getenv("CROWDGPT_DATASET_REPO_ID") or ("CrowdGPT/CrowdGPT-v2-600B" if model_version == "v1.7" else "Vxtzq/CrowdGPT")


@dataclass(frozen=True)
class HubSettings:
    # Allow serving HF weights across multi-step online intervals (default 128 gives ample margin
    # above 40-step HF uploads so clients never fall back to 2 GB coordinator streams during upload).
    stale_steps: int
    # Routine HF uploads push only bf16 (2 GB, 3x faster & smaller); fp32 (4 GB) archives every 24h
    # by default (0 = every upload, <0 = never).
    fp32_hours: float
    average_hours: float
    # Periodic lightweight bf16 HF sync in online mode so clients never train 60-107 steps behind
    # live weights between 3h round boundaries. Cooldown (default 25 min) caps commit rate.
    upload_steps: int
    min_interval_s: float
    block_weight_streams: bool      # clients get the weights from Hugging Face only


def hub_settings() -> HubSettings:
    return HubSettings(
        stale_steps=max(0, env_int("CROWDGPT_HF_STALE_STEPS", 128)),
        fp32_hours=env_float("CROWDGPT_HF_FP32_UPLOAD_HOURS", 24.0),
        average_hours=env_float("CROWDGPT_WEIGHT_EMA_UPLOAD_HOURS", 6.0),
        upload_steps=max(0, env_int("CROWDGPT_HF_UPLOAD_STEPS", 20)),
        min_interval_s=max(60.0, env_float("CROWDGPT_HF_UPLOAD_MIN_MINUTES", 25.0) * 60.0),
        block_weight_streams=os.getenv("CROWDGPT_BLOCK_COORDINATOR_WEIGHT_STREAMS", "0") == "1")
