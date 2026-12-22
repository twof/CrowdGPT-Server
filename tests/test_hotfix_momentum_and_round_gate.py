"""Pool sizing without a round clock, and the rollback when a pool's activation is declined."""

import time
import unittest

from crowdgpt_server.pools.compat import Compatibility
from crowdgpt_server.pools.sizing import TaskSizer
from pool_services import matchmaker


class RoundEndGateTests(unittest.TestCase):
    def test_round_time_left_returns_inf_when_round_clock_absent(self):
        sizer = TaskSizer({}, round_state={"current_round": 1}, matchmaking={}, max_seq_len=2048, round_end_margin_s=300,
                          cross_check={"TARGET_BATCH_SIZE": 2, "TARGET_ACCUM_STEPS": 8})
        self.assertEqual(sizer.round_time_left_s(), float("inf"))
        steps, note = sizer.round_step_cap("p1", ["c1"], 500)
        self.assertEqual((steps, note), (500, ""))

    def test_match_rolls_back_the_join_when_activation_is_declined(self):
        sig = ("CUDA", 2, "bf16", "adamw8bit", "ada", "4090", "sm_89", True)
        now = time.time()
        p_a = {
            "pool_id": "pool_a", "clients": ["user:a"], "hardware_sig": sig,
            "status": "forming", "created_at": now - 10, "last_activity": now,
            "round": 1, "deltas": {},
        }
        ns = {
            "pools": {"pool_a": p_a},
            "client_pool_map": {"user:a": "pool_a"},
            "client_hardware": {
                "user:a": {"backend": "CUDA", "bs": 2, "autocast": "bf16", "optim": "adamw8bit",
                           "gpu": "RTX 4090", "compute_cap": "sm_89", "engram": True},
                "user:b": {"backend": "CUDA", "bs": 2, "autocast": "bf16", "optim": "adamw8bit",
                           "gpu": "RTX 4090", "compute_cap": "sm_89", "engram": True},
            },
            "round_state": {"current_round": 1},
            "db": {"tasks": {}},
            "MATCHMAKING": {
                "POOL_SIZE": 2, "POOL_OVERFLOW_MAX": 0,
                "STARVED_ADMIT_S": 600, "FORMING_TIMEOUT_S": 1800,
            },
            "POWER": {"JOIN_ANY_POOL": False},
        }
        ns["COMPAT"] = Compatibility(ns["client_hardware"], bf16="arch", model_version="v1.6")
        declines = lambda pool: False    # the round ends too soon

        res = matchmaker(ns, activate=declines).match("user:b")
        # pool_a must NOT be left jammed with 2/2 clients in status='forming'
        self.assertEqual(p_a["clients"], ["user:a"])
        self.assertEqual(p_a["status"], "forming")
        self.assertNotIn("user:b", ns["client_pool_map"])
        self.assertEqual(res["status"], "forming")


if __name__ == "__main__":
    unittest.main()
