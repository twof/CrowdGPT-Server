"""The weights a new run starts from."""
import logging
import math
from typing import Any, Dict

import torch

from crowdgpt_server.model.layout import calculate_model_size, flat_extra_scaled_slices, flat_ln_slices, flat_residual_out_slices, residual_init_gain
from crowdgpt_server.model.norm import flat_norm
from crowdgpt_server.model.presets import is_v17_config
from crowdgpt_server.model.state import ModelState

log = logging.getLogger(__name__)


def expected_init_norm(cfg: dict, mode: str) -> float:
    """‖W‖ a fresh run should report from its initialisation (G0)."""
    total = calculate_model_size(cfg)
    if mode == "flat":
        return math.sqrt(4e-4 * total)
    slices = flat_ln_slices(cfg)
    const_n = sum(n for _o, n, _f in slices)
    const_sq = sum(n * (float(f) * float(f)) for _o, n, f in slices)
    var = 4e-4 * (total - const_n)
    if mode == "ln_identity":
        # the residual out-projections no longer carry the full 4e-4 variance
        g = residual_init_gain(cfg)
        scaled = sum(n for _o, n in flat_residual_out_slices(cfg))
        var += 4e-4 * (g * g - 1.0) * scaled
        for _o, n, eg in flat_extra_scaled_slices(cfg):
            var += 4e-4 * (eg * eg - 1.0) * n
    return math.sqrt(var + const_sq)


def build_init_weights(cfg: dict, mode: str) -> torch.Tensor:
    """The exact buffer a fresh run starts from (seeded, so it is reproducible)."""
    total = calculate_model_size(cfg)
    torch.manual_seed(42)
    w = (torch.randn(total) * 0.02).float()
    if mode == "ln_identity":
        g = residual_init_gain(cfg)
        for off, n in flat_residual_out_slices(cfg):
            w[off:off + n] *= g
        for off, n, eg in flat_extra_scaled_slices(cfg):
            w[off:off + n] *= eg
        for off, n, fill in flat_ln_slices(cfg):
            w[off:off + n] = fill
    return w


class FreshWeights:
    def __init__(self, model: ModelState, *, config: Dict[str, Any], engram_size: int, mode: str):
        self.model = model
        self.config = config
        self.engram_size = engram_size
        self.mode = mode                # "ln_identity" or "flat"

    def base_weights(self) -> torch.Tensor:
        return build_init_weights(self.config, self.mode)

    def fill(self) -> None:
        """Give the model its starting weights, and check their norm."""
        model = self.model
        model.weights = self.base_weights()
        # Deterministic: a fresh run must reproduce the published engram checksum.
        # Without this the table was a different draw on every cold start, so the
        # "verify against the SHA-256" promise in the README could never hold, and two
        # servers booted from the same empty state disagreed on the engram base its
        # clients compute their sparse deltas against.
        # NOTE: this only affects a cold start. Checkpoints.load_engram() replaces it from
        # the checkpoint right after, so a live run is untouched.
        # Distinct seed from build_init_weights() (seed 42) so the first 151,669 engram
        # rows do not start bit-for-bit identical to wte.weight.
        torch.manual_seed(43)
        engram_std = 0.01 if is_v17_config(self.config) else 0.02
        model.engram_weights = (torch.randn(self.engram_size) * engram_std).float()
        norm = flat_norm(model.weights)
        expected = expected_init_norm(self.config, self.mode)
        log.info(f"🎲 initialized {model.weights.numel():,} base + {self.engram_size:,} engram weights (FP32 master), "
                 f"mode={self.mode}, ‖W‖={norm:.2f} (expected ≈{expected:.2f})")
        if abs(norm - expected) > 0.5:
            log.warning(f"⚠️ G0 init check failed: ‖W‖={norm:.2f}, expected ≈{expected:.2f} for mode={self.mode}")
