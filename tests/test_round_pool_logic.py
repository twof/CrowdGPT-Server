"""Pool activation must follow the operator's CROWDGPT_TARGET_LOCAL_STEPS setting."""
import threading
from types import SimpleNamespace

import pytest

from pool_services import activator


@pytest.mark.parametrize("base, vram, expected", [
    (500, 8.0, 500), (500, 1.0, 125), (500, 100.0, 2500), (4, 12.0, 6), (4, 1.0, 1)])
def test_steps_scale_with_the_configured_target_and_the_card(base, vram, expected):
    pool = {"pool_id": "p", "clients": ["a"], "status": "forming", "deltas": {}}
    activator({
        "client_hardware": {"a": {"vram_gb": vram}}, "round_state": {"current_round": 1}, "db": {"tasks": {}},
        "CHUNKS": SimpleNamespace(take=lambda: 0, lock=threading.Lock()),
        "CROSS_CHECK": {"TARGET_LOCAL_STEPS": base, "TARGET_BATCH_SIZE": 2, "TARGET_ACCUM_STEPS": 8},
        "COMPAT": SimpleNamespace(target_autocast=lambda pool: "bf16", target_optimizer=lambda pool: "adamw8bit",
                                  target_deltanet_kernel=lambda pool, autocast: None),
        "SIZER": SimpleNamespace(throughput_step_cap=lambda pid, clients, steps, precision: (steps, None, False, ""),
                                 round_step_cap=lambda pid, clients, steps, precision: (steps, ""),
                                 target_warmup_steps=lambda pool: 0, target_lr=lambda pool: 1e-4),
    }).activate(pool)
    assert pool["target_steps"] == expected
