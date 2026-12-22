"""Settings for the training data."""
import os
from typing import Any, Dict


def dataset_settings(model_version: str, *, repo_id: str, max_seq_len: int) -> Dict[str, Any]:
    raw = (os.getenv("CROWDGPT_FALLBACK_CHUNKS", "") or "").strip()
    fallback = int(raw) if raw.isdigit() else (0 if model_version == "v1.7" else 5659)
    return {
        "repoId": repo_id,
        # Offline fallback only when HF discovery, local chunks/, and cached DATASET.info.json are all
        # unavailable. For v1.7 (growing dataset), defaults to 0 so the server never fabricates guessed
        # chunk IDs unless CROWDGPT_FALLBACK_CHUNKS is explicitly configured; v1.6 keeps 5659 unchanged.
        "totalChunks": fallback,
        "subChunkMB": 10,
        "tokensPerSample": max_seq_len + 1,
        "tokenBytes": 2 if model_version == "v1.7" else 4,
    }


def refresh_interval_s() -> int:
    """How often a growing dataset is checked for new chunks. 0 turns it off."""
    return int(os.getenv("CROWDGPT_DATASET_REFRESH_S", "1800") or "1800")
