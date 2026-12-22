"""Cross-check, matchmaking and power-user settings: their defaults, and what a value out of range becomes."""
import os

import pytest

from crowdgpt_server.config import env
from crowdgpt_server.config.crosschecks import cross_check_settings, pool_bf16, two_delta_limits
from crowdgpt_server.config.matchmaking import matchmaking_settings, power_settings, round_end


@pytest.fixture(autouse=True)
def no_settings(monkeypatch):
    for name in list(os.environ):
        if name.startswith("CROWDGPT_"): monkeypatch.delenv(name)


@pytest.mark.parametrize("raw, whole, real", [("7", 7, 7.0), ("1.5", 3, 1.5), ("junk", 3, 0.5), ("", 3, 0.5), (None, 3, 0.5)])
def test_a_number_that_cannot_be_read_becomes_the_default(monkeypatch, raw, whole, real):
    if raw is not None: monkeypatch.setenv("CROWDGPT_X", raw)
    assert (env.env_int("CROWDGPT_X", 3), env.env_float("CROWDGPT_X", 0.5)) == (whole, real)


def test_a_pool_is_two_clients_and_is_cross_checked_by_default():
    assert matchmaking_settings()["POOL_SIZE"] == 2
    cross_check = cross_check_settings()
    assert cross_check["ENABLED"] is True and cross_check["COHORT_SIZE"] == 3
    assert (cross_check["TARGET_LR"], cross_check["TARGET_WARMUP_STEPS"]) == (1e-4, 10)


@pytest.mark.parametrize("name, value, key, expected", [
    ("COHORT_SIZE", "1", "COHORT_SIZE", 3), ("COHORT_MAX_OVERFLOW", "-1", "MAX_OVERFLOW", 0), ("COHORT_MAX_OVERFLOW", "9", "MAX_OVERFLOW", 2),
    ("TARGET_BATCH_SIZE", "-4", "TARGET_BATCH_SIZE", 0), ("CROSS_CHECK_THRESHOLD", "0.5", "DISTANCE_THRESHOLD_RATIO", 1.01),
    ("TARGET_AUTOCAST", " FP32 ", "TARGET_AUTOCAST", "fp32"), ("TARGET_AUTOCAST", "fp8", "TARGET_AUTOCAST", "bf16"),
    ("TARGET_OPTIMIZER", "AdamW8bit", "TARGET_OPTIMIZER", "adamw8bit"), ("TARGET_OPTIMIZER", "sgd", "TARGET_OPTIMIZER", "any"),
    ("TARGET_LR", "2e-4", "TARGET_LR", 2e-4), ("TARGET_LR", "0", "TARGET_LR", 1e-4), ("TARGET_LR", "nan", "TARGET_LR", 1e-4), ("TARGET_LR", "0.5", "TARGET_LR", 1e-4),
    ("TARGET_WARMUP_STEPS", "32", "TARGET_WARMUP_STEPS", 32), ("TARGET_WARMUP_STEPS", "33", "TARGET_WARMUP_STEPS", 10), ("TARGET_WARMUP_STEPS", "-1", "TARGET_WARMUP_STEPS", 10),
    ("CROSS_CHECK_ENABLED", "0", "ENABLED", False),
])
def test_cross_check_values(monkeypatch, name, value, key, expected):
    monkeypatch.setenv(f"CROWDGPT_{name}", value)
    assert cross_check_settings()[key] == expected


@pytest.mark.parametrize("value, expected", [(None, "arch"), ("", "arch"), (" Strict ", "strict"), ("off", "off"), ("on", "on"), ("yes", "arch")])
def test_bf16_in_pools(monkeypatch, value, expected):
    if value is not None: monkeypatch.setenv("CROWDGPT_POOL_BF16", value)
    assert pool_bf16() == expected


def test_limits_for_a_pair_of_deltas(monkeypatch):
    assert two_delta_limits() == (4.0, 0.5)
    monkeypatch.setenv("CROWDGPT_N2_MIN_COS", "0.7")
    assert two_delta_limits().min_cos == 0.7


@pytest.mark.parametrize("name, value, key, expected", [
    ("MATCH_FALLBACK_S", "-5", "FALLBACK_WAIT_S", 0), ("POOL_SIZE", "1", "POOL_SIZE", 2), ("BF16_SOLO_DISSOLVE_S", "5", "BF16_SOLO_DISSOLVE_S", 60),
    ("STEP_BUDGET_FRACTION", "4", "STEP_BUDGET_FRACTION", 1.0), ("STEP_BUDGET_FRACTION", "-1", "STEP_BUDGET_FRACTION", 0.0), ("STEP_BUDGET_FRACTION", "nan", "STEP_BUDGET_FRACTION", 0.6),
    ("UNMEASURED_TOK_S", "-1", "UNMEASURED_TOK_S", 450.0), ("UNMEASURED_TOK_S", "0", "UNMEASURED_TOK_S", 0.0), ("UNMEASURED_CPU_TOK_S", "inf", "UNMEASURED_CPU_TOK_S", 150.0),
    ("FP32_SOLO_DISSOLVE_S", "1800", "FP32_SOLO_DISSOLVE_S", 3600),      # must outlast bf16: 1800 + FORMING_TIMEOUT_S
    ("POOL_RESCUE", "0", "RESCUE_ENABLED", False),
])
def test_matchmaking_values(monkeypatch, name, value, key, expected):
    monkeypatch.setenv(f"CROWDGPT_{name}", value)
    assert matchmaking_settings()[key] == expected


def test_time_reserved_at_the_end_of_a_round(monkeypatch):
    assert round_end() == (300, 600)
    monkeypatch.setenv("CROWDGPT_ROUND_END_MARGIN_S", "60")
    assert round_end().margin_s == 60


def test_power_users_train_alone_unless_turned_off(monkeypatch):
    assert power_settings() == {"SOLO_WEIGHT": 1.0, "SOLO_ENABLED": True, "JOIN_ANY_POOL": False}
    monkeypatch.setenv("CROWDGPT_POWER_SOLO_ENABLED", "0"); monkeypatch.setenv("CROWDGPT_POWER_SOLO_WEIGHT", "0")
    assert power_settings()["SOLO_ENABLED"] is False and power_settings()["SOLO_WEIGHT"] == 0.05
