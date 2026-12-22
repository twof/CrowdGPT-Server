"""Aggregation, delta codec and Hugging Face upload settings."""
import os

import pytest

from crowdgpt_server.config import aggregation
from crowdgpt_server.config.codecs import delta_codecs
from crowdgpt_server.config.hub import dataset_repo_id, hub_repo_id, hub_settings


@pytest.fixture(autouse=True)
def no_settings(monkeypatch):
    for name in list(os.environ):
        if name.startswith("CROWDGPT_"): monkeypatch.delenv(name)


def test_aggregation_defaults():
    assert (aggregation.CROWDGPT_OUTER_MOMENTUM, aggregation.CROWDGPT_WTE_OUTER_MOMENTUM) == (0.5, 0.0)
    assert aggregation.online_step_tokens() == 50_000_000
    assert (aggregation.online_max_batch(), aggregation.evict_below_gb(), aggregation.stale_damp_half_steps()) == (8, 3.5, 32.0)


@pytest.mark.parametrize("value, tokens", [("", 0), ("0", 0), ("1000", 1000)])
def test_tokens_in_an_online_step(monkeypatch, value, tokens):
    monkeypatch.setenv("CROWDGPT_ONLINE_STEP_TOKENS", value)
    assert aggregation.online_step_tokens() == tokens


def test_a_batch_holds_at_least_one_pool(monkeypatch):
    monkeypatch.setenv("CROWDGPT_ONLINE_AGG_MAX_BATCH", "0")
    assert aggregation.online_max_batch() == 1


def test_clients_send_sparse_deltas_and_q4_engrams_by_default():
    codecs = delta_codecs()
    assert (codecs.base, codecs.sparse_frac, codecs.dense_policy, codecs.engram, codecs.engram_policy) == ("sparse", 0.0625, "deprecated", "q4", "prefer")


@pytest.mark.parametrize("name, value, field, expected", [
    ("SPARSE_FRAC", "0.25", "sparse_frac", 0.25), ("SPARSE_FRAC", "1", "sparse_frac", 1.0),
    *[("SPARSE_FRAC", bad, "sparse_frac", 0.0625) for bad in ("0", "-1", "1.5", "nan", "inf", "x", "")],
    ("DENSE_DELTA_POLICY", " Reject ", "dense_policy", "reject"), ("DENSE_DELTA_POLICY", "no", "dense_policy", "deprecated"),
    ("ENGRAM_CODEC", "BF16", "engram", "bf16"), ("ENGRAM_CODEC", "q8", "engram", "q4"),
    ("ENGRAM_CODEC_POLICY", "reject", "engram_policy", "reject"), ("ENGRAM_CODEC_POLICY", "no", "engram_policy", "prefer"),
])
def test_codecs_from_the_environment(monkeypatch, name, value, field, expected):
    monkeypatch.setenv(f"CROWDGPT_{name}", value)
    assert getattr(delta_codecs(), field) == expected


def test_uploads_to_the_hub_are_spaced_out_by_default():
    hub = hub_settings()
    assert (hub.stale_steps, hub.fp32_hours, hub.average_hours) == (128, 24.0, 6.0)
    assert (hub.upload_steps, hub.min_interval_s, hub.block_weight_streams) == (20, 1500.0, False)


def test_hub_settings_from_the_environment(monkeypatch):
    for name, value in (("HF_UPLOAD_MIN_MINUTES", "0"), ("HF_STALE_STEPS", "-3"), ("HF_UPLOAD_STEPS", "-1"), ("BLOCK_COORDINATOR_WEIGHT_STREAMS", "1")):
        monkeypatch.setenv(f"CROWDGPT_{name}", value)
    hub = hub_settings()
    assert (hub.min_interval_s, hub.stale_steps, hub.upload_steps, hub.block_weight_streams) == (60.0, 0, 0, True)


def test_each_model_version_has_its_repositories(monkeypatch):
    assert (hub_repo_id("v1.6"), dataset_repo_id("v1.6")) == ("Vxtzq/Crowd-v1.6", "Vxtzq/CrowdGPT")
    assert (hub_repo_id("v1.7"), dataset_repo_id("v1.7")) == ("CrowdGPT/Crowd-v1.7", "CrowdGPT/CrowdGPT-v2-600B")
    monkeypatch.setenv("CROWDGPT_HF_REPO_ID", "me/model"); monkeypatch.setenv("CROWDGPT_DATASET_REPO_ID", "me/data")
    assert (hub_repo_id("v1.7"), dataset_repo_id("v1.6")) == ("me/model", "me/data")
