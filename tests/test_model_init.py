"""The weights a new run starts from."""
import logging

import pytest
import torch

from crowdgpt_server.model.init import FreshWeights, build_init_weights
from crowdgpt_server.model.layout import calculate_model_size
from crowdgpt_server.model.presets import MODEL_PRESETS, is_v17_config
from crowdgpt_server.model.state import ModelState

SMALL = {"v1.6": {"vocabSize": 64, "dim": 16, "nLayers": 2, "nHeads": 2, "nKvHeads": 1, "headDim": 8, "mlpHidden": 32},
         "v1.7": {"vocabSize": 64, "dim": 16, "mlpHidden": 32, "nHeads": 2, "nKvHeads": 1, "headDim": 8, "engramBuckets": 50, "engramDim": 8}}


def fresh(version, mode="ln_identity"):
    config = {**MODEL_PRESETS[version], **SMALL[version]}
    return FreshWeights(ModelState(), config=config, engram_size=4000, mode=mode)


@pytest.mark.parametrize("version, engram_std", [("v1.6", 0.02), ("v1.7", 0.01)])
def test_a_new_run_always_starts_from_the_same_weights(version, engram_std, caplog):
    caplog.set_level(logging.INFO)
    init = fresh(version)
    init.fill()
    weights, engram = init.model.weights, init.model.engram_weights
    assert weights.dtype == engram.dtype == torch.float32
    assert weights.numel() == calculate_model_size(init.config) and engram.numel() == 4000
    assert float(engram.std()) == pytest.approx(engram_std, rel=0.05)
    assert not torch.equal(weights[:100], engram[:100])             # its own seed
    torch.manual_seed(7)
    init.fill()
    assert torch.equal(init.model.weights, weights) and torch.equal(init.model.engram_weights, engram)
    assert torch.equal(init.base_weights(), weights)
    assert "initialized" in caplog.text and "G0 init check failed" not in caplog.text


def test_a_norm_that_is_off_is_reported(caplog, monkeypatch):
    monkeypatch.setattr("crowdgpt_server.model.init.flat_norm", lambda w: 99.0)
    fresh("v1.6").fill()
    assert "G0 init check failed" in caplog.text


def test_flat_mode_draws_the_layer_norms_too():
    init = fresh("v1.6", mode="flat")
    assert torch.equal(init.base_weights(), build_init_weights(init.config, "flat")) and not bool((init.base_weights() == 1.0).any())


def test_which_configs_are_v17():
    assert not is_v17_config(None) and not is_v17_config(MODEL_PRESETS["v1.6"])
    assert is_v17_config({"architecture": "CrowdV17"}) and is_v17_config({"modelVersion": "V1.7"})
