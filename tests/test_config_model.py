"""Model and dataset settings that depend on the model version."""
import os

import pytest

from crowdgpt_server.config.dataset import dataset_settings, refresh_interval_s
from crowdgpt_server.config.model import init_mode, lora_settings, snapshot_ring


@pytest.fixture(autouse=True)
def no_settings(monkeypatch):
    for name in list(os.environ):
        if name.startswith("CROWDGPT_"): monkeypatch.delenv(name)


@pytest.mark.parametrize("version, raw, chunks", [("v1.6", None, 5659), ("v1.7", None, 0), ("v1.7", " 12 ", 12), ("v1.6", "0", 0), ("v1.6", "-3", 5659), ("v1.7", "x", 0)])
def test_chunks_assumed_when_none_can_be_found(monkeypatch, version, raw, chunks):
    if raw is not None: monkeypatch.setenv("CROWDGPT_FALLBACK_CHUNKS", raw)
    assert dataset_settings(version, repo_id="me/data", max_seq_len=2048)["totalChunks"] == chunks


def test_the_dataset_a_client_is_told_about():
    settings = dataset_settings("v1.7", repo_id="me/data", max_seq_len=4096)
    assert (settings["repoId"], settings["tokensPerSample"], settings["tokenBytes"], settings["subChunkMB"]) == ("me/data", 4097, 2, 10)
    assert dataset_settings("v1.6", repo_id="me/data", max_seq_len=2048)["tokenBytes"] == 4


@pytest.mark.parametrize("raw, seconds", [(None, 1800), ("", 1800), ("0", 0), ("60", 60)])
def test_how_often_a_growing_dataset_is_checked(monkeypatch, raw, seconds):
    if raw is not None: monkeypatch.setenv("CROWDGPT_DATASET_REFRESH_S", raw)
    assert refresh_interval_s() == seconds


def test_full_rank_is_the_width_of_the_model():
    settings = lora_settings(1536)
    assert settings["FULL_RANK"] == settings["DEFAULT_RANK"] == settings["RANK_TIERS"]["full"] == 1536


@pytest.mark.parametrize("raw, mode", [(None, "ln_identity"), ("", "ln_identity"), (" Flat ", "flat"), ("zeros", "ln_identity")])
def test_how_fresh_weights_are_drawn(monkeypatch, raw, mode):
    if raw is not None: monkeypatch.setenv("CROWDGPT_INIT_MODE", raw)
    assert init_mode() == mode


def test_at_least_one_snapshot_is_kept(monkeypatch):
    assert snapshot_ring() == 1
    monkeypatch.setenv("CROWDGPT_SNAPSHOT_RING", "0")
    assert snapshot_ring() == 1
