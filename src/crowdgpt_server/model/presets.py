"""The model versions the server can train."""
import os
from typing import Optional

MODEL_PRESETS = {
    "v1.6": {
        "vocabSize": 151669, "dim": 1536, "nLayers": 24, "nHeads": 16,
        "nKvHeads": 4, "headDim": 96, "maxSeqLen": 2048, "mlpHidden": 2560,
        "weightTying": True, "architecture": "SotaGPT",
        "features": {"groupedQueryAttention": True, "rotaryPositionEmbedding": True,
                     "swiGLU": True, "weightTying": True, "chunkedAttention": True},
    },
    "v1.7": {
        "modelVersion": "v1.7",
        "architecture": "CrowdV17",
        "vocabSize": 65536, "dim": 1536, "nLayers": 20,
        "numEntryLayers": 6, "numCoreLayers": 8, "numExitLayers": 6,
        "numLoops": 2, "maxLoops": 3, "effectiveLayers": 28,
        "nHeads": 16, "nKvHeads": 4, "headDim": 96,
        "maxSeqLen": 4096, "mlpHidden": 4352,
        "ropeTheta": 50000.0, "rmsNormEps": 1e-6,
        "qkNorm": True, "useLoopFilm": True, "useValueResidual": True,
        "useDeltanet": True, "deltanetFullEvery": 4, "deltanetChunkSize": 64,
        "mtpWeight": 0.2, "zLossWeight": 1e-4, "chunkedCeTokens": 1024,
        "engramBuckets": 683593, "engramDim": 512, "engramLayer": 2,
        "embShared": float(os.getenv("CROWDGPT_EMB_SHARED", "0.1")),
        "weightTying": True,
        "features": {
            "groupedQueryAttention": True, "rotaryPositionEmbedding": True,
            "swiGLU": True, "weightTying": True, "chunkedAttention": True,
            "gatedDeltaNet": True, "loopedTransformer": True,
            "multiTokenPrediction": True, "valueResidual": True,
            "engram23Gram": True,
        },
    },
}


def normalize_model_version(raw: Optional[str]) -> str:
    """Normalize CROWDGPT_MODEL_VERSION ('v1.6' default, or 'v1.7')."""
    v = (raw or "v1.6").strip().lower()
    if v in ("1.6", "v1.6"):
        return "v1.6"
    if v in ("1.7", "v1.7"):
        return "v1.7"
    raise ValueError(f"Unsupported CROWDGPT_MODEL_VERSION={raw!r} (expected 'v1.6' or 'v1.7')")


def is_v17_config(cfg: Optional[dict]) -> bool:
    if not cfg:
        return False
    return str(cfg.get("architecture") or "") == "CrowdV17" or str(cfg.get("modelVersion") or "").lower() == "v1.7"
