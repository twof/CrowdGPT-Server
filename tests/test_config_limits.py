"""Limits on what clients may send, and the training and round settings."""
import os

import pytest

from crowdgpt_server.config import limits
from crowdgpt_server.config.limits import client_limits, upload_ttl_s
from crowdgpt_server.config.training import round_settings, training_settings


@pytest.fixture(autouse=True)
def no_settings(monkeypatch):
    for name in list(os.environ):
        if name.startswith("CROWDGPT_"): monkeypatch.delenv(name)


def settings(**kwargs):
    return client_limits(**{"tokens_per_sample": 2049, "public_url": "", **kwargs})


def test_defaults():
    s = settings()
    assert (s["MAX_CONCURRENT_UPLOADS"], s["KRUM_RAM_BYTES"], s["MAX_TOKENS_PER_STEP"]) == (6, 1536 * 1024**2, int(128 * 2049 * 1.25))
    assert (s["REQUIRE_TASK_TICKET"], s["LOSS_FAIL_OPEN"], s["LOSS_CHECK_MODE"]) == (False, True, "off")
    assert s["PUBLIC_URL"] == "https://server.crowdgpt.net"
    assert limits.MAX_CHUNK_BYTES < limits.MAX_DIRECT_BODY_BYTES < limits.MAX_TOTAL_UPLOAD_BYTES


def test_the_public_url_has_no_slash_at_the_end():
    assert settings(public_url="https://me/")["PUBLIC_URL"] == "https://me"


@pytest.mark.parametrize("name, value, key, expected", [
    ("LOSS_CHECK_MODE", " LOG ", "LOSS_CHECK_MODE", "log"), ("LOSS_CHECK_MODE", "maybe", "LOSS_CHECK_MODE", "off"),
    ("LOSS_CHECK_URL", " http://e ", "LOSS_CHECK_URL", "http://e"), ("LOSS_FAIL_OPEN", "0", "LOSS_FAIL_OPEN", False),
    ("REQUIRE_TASK_TICKET", "1", "REQUIRE_TASK_TICKET", True), ("MAX_TOKENS_PER_STEP", "7", "MAX_TOKENS_PER_STEP", 7), ("KRUM_F", "x", "KRUM_F", 1),
])
def test_limits_from_the_environment(monkeypatch, name, value, key, expected):
    monkeypatch.setenv(f"CROWDGPT_{name}", value)
    assert settings()[key] == expected


def test_an_idle_upload_expires_after_half_an_hour_unless_set(monkeypatch):
    assert upload_ttl_s() == 1800
    monkeypatch.setenv("CROWDGPT_UPLOAD_TTL_S", "60")
    assert upload_ttl_s() == 60


def test_training_settings(monkeypatch):
    defaults = training_settings()
    assert (defaults["SERVER_LR"], defaults["MAX_DELTA_APPLY_NORM"], defaults["MAX_CHECKPOINTS"]) == (0.7, 12000.0, 1)
    assert "TARGET_LR" not in defaults         # the clients' rate is a cross-check setting
    for name, value in (("SERVER_LR", "0.4"), ("MAX_DELTA_APPLY_NORM", "x"), ("MAX_CHECKPOINTS", "3")): monkeypatch.setenv(f"CROWDGPT_{name}", value)
    changed = training_settings()
    assert (changed["SERVER_LR"], changed["MAX_DELTA_APPLY_NORM"], changed["MAX_CHECKPOINTS"]) == (0.4, 12000.0, 3)


def test_each_call_returns_its_own_dict():
    training_settings()["SERVER_LR"] = 0
    round_settings()["MAX_ROUND_HOURS"] = 0
    assert training_settings()["SERVER_LR"] == 0.7 and round_settings()["MAX_ROUND_HOURS"] == 3.0
