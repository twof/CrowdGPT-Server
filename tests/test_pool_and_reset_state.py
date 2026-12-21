"""Pool matching and reset state: who may share a pool, and what a reset must clear."""

import ast
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from crowdgpt_server.model.norm import WeightNorm
from crowdgpt_server.model.state import ModelState
from crowdgpt_server.model.stats import RunStats, no_lora, no_totals
from crowdgpt_server.pools.waiting import WaitingClients
from crowdgpt_server.pools.compat import Compatibility
from server_source import SERVER_PY as SERVER
TREE = ast.parse(SERVER.read_text(encoding="utf-8"))


def _function(name):
    for node in TREE.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            node.decorator_list = []
            return node
    raise AssertionError(f"{name} not found in server.py")


def _load(names, ns):
    module = ast.Module(body=[_function(n) for n in names], type_ignores=[])
    exec(compile(module, str(SERVER), "exec"), ns)
    return ns


def _sig(engram):
    return ("CUDA", 16, "fp32", "adamw", "ada", "4090", "8.9", engram)


class EngramPoolTest(unittest.TestCase):
    def setUp(self):
        self.hardware = {}
        self.compat = Compatibility(self.hardware, bf16="off", model_version="v1.6")

    def test_engram_and_no_engram_clients_do_not_share_a_pool(self):
        ok = self.compat.compatible
        self.assertTrue(ok(_sig(True), _sig(True)))
        self.assertTrue(ok(_sig(False), _sig(False)))
        self.assertFalse(ok(_sig(False), _sig(True)))
        self.assertFalse(ok(_sig(True), _sig(False)))

    def test_pools_saved_without_the_flag_count_as_engram_pools(self):
        ok = self.compat.compatible
        old = _sig(True)[:7]
        self.assertTrue(ok(_sig(True), old))
        self.assertFalse(ok(_sig(False), old))

    def test_signature_carries_the_engram_header(self):
        self.hardware.update({
            "ip:a": {"backend": "cuda", "bs": 16, "gpu": "RTX 4090", "engram": False},
            "ip:b": {"backend": "cuda", "bs": 16, "gpu": "RTX 4090"},
        })
        self.assertFalse(self.compat.signature("ip:a")[7])
        self.assertTrue(self.compat.signature("ip:b")[7])


class StarvedWaiterTest(unittest.TestCase):
    def setUp(self):
        self.now = time.time()
        self.ns = _load(("_starved_peer_waiting",), {
            "time": time, "MATCHMAKING": {"STARVED_ADMIT_S": 10}, "FL_CONFIG": {"IP_TIMEOUT_S": 900},
            "WAITING": WaitingClients({"ip:w": {"since": self.now - 100, "hw": _sig(True)}}), "client_hardware": {},
            "active_clients": {},
            "COMPAT": SimpleNamespace(compatible=lambda a, b: True), "has_same_actor": lambda p, k, hardware: False,
        })
        self.pool = {"clients": ["ip:a"], "hardware_sig": _sig(True)}

    def test_waiter_that_stopped_polling_does_not_hold_the_pool(self):
        self.ns["active_clients"]["ip:w"] = self.now - 2000
        self.assertFalse(self.ns["_starved_peer_waiting"](self.pool))

    def test_live_waiter_still_holds_the_pool(self):
        self.ns["active_clients"]["ip:w"] = self.now
        self.assertTrue(self.ns["_starved_peer_waiting"](self.pool))


class ResetClearsMomentumTest(unittest.TestCase):
    def test_reset_drops_outer_momentum(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        buffer = Path(scratch.name) / "outer_momentum.f32"
        buffer.write_bytes(b"prior gradient")
        outer = {"grad": object(), "momentum": None, "rounds": 3}
        round_tokens_file = Path(scratch.name) / "round_tokens.json"
        round_tokens_file.write_text("{}")
        round_tokens, round_weight = {"est": 1.0, "seen": 7}, {"applied": 0.6}
        model, stats = ModelState(step=9), RunStats(totals={"totalTokens": 5}, lora={"total_submissions": 5})
        ns = _load(("_reset_weights_to_init",), {
            "MODEL": model, "RUN_STATS": stats, "no_totals": no_totals, "no_lora": no_lora,
            "build_init_weights": lambda: "init",
            "torch": SimpleNamespace(manual_seed=lambda seed: None, randn=lambda n: _Scalable()),
            "ENG_PARAMS": 4, "loss_ratchet_state": {}, "_save_loss_state": lambda: None,
            "WEIGHT_NORM": WeightNorm(), "_OUTER": outer, "OUTER_MOMENTUM_FILE": buffer,
            "os": __import__("os"), "log": __import__("logging").getLogger(__name__),
            "TARGET_TOKENS_PER_ROUND": 4_000_000, "_ROUND_TOKENS": round_tokens,
            "_ROUND_WEIGHT": round_weight, "_ROUND_TOKENS_FILE": round_tokens_file,
        })
        ns["_reset_weights_to_init"]()
        self.assertEqual((model.step, model.weights), (0, "init"))
        self.assertEqual((stats.totals["totalTokens"], stats.lora["total_submissions"]), (0, 0))
        self.assertIsNone(outer["grad"])
        self.assertEqual(outer["rounds"], 0)
        self.assertFalse(buffer.exists())
        # the round's token estimate and spent weight start over with the weights
        self.assertEqual(round_tokens, {"est": 4_000_000.0, "seen": 0})
        self.assertEqual(round_weight["applied"], 0.0)
        self.assertFalse(round_tokens_file.exists())

    def test_reload_drops_outer_momentum(self):
        source = ast.unparse(_function("reload_checkpoint"))
        self.assertIn("_OUTER.update(grad=None, rounds=0)", source)


class _Scalable:
    def __mul__(self, other):
        return self

    def float(self):
        return self


class BanFreesPoolSeatTest(unittest.TestCase):
    def test_banned_user_leaves_forming_pools(self):
        removed, joined = [], []
        pools = {
            "solo": {"status": "forming", "clients": ["user:u1"], "deltas": {}},
            "pair": {"status": "forming", "clients": ["user:u2", "user:u1"], "deltas": {}},
            "busy": {"status": "training", "clients": ["user:u3"], "deltas": {}},
        }
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        mine, other, in_pool = tmp / "mine", tmp / "other", tmp / "in_pool"
        for f in (mine, other, in_pool): f.write_text("delta")
        pools["busy"]["deltas"]["user:u1"] = str(in_pool)
        round_state = {"pending_deltas": [str(mine), str(other)]}
        ns = {
            "os": os, "shard_lock": threading.Lock(), "pool_lock": threading.Lock(),
            "round_state": round_state,
            "_delta_metadata": lambda p: {"nodeKey": "user:u1" if p == str(mine) else "user:u2"},
            "pools": pools, "client_pool_map": {"user:u1": "pair", "user:u2": "pair"},
            "user_id_from_key": lambda k: k.split(":", 1)[1],
            "POOL_STORE": SimpleNamespace(removed=removed.append, joined=lambda pool, c: joined.append(c)),
        }
        _load(("_purge_user_work",), ns)
        self.assertEqual(ns["_purge_user_work"]("u1"), 2)
        self.assertEqual(round_state["pending_deltas"], [str(other)])
        self.assertEqual([f.exists() for f in (mine, other, in_pool)], [False, True, False])
        self.assertEqual(pools["busy"]["deltas"], {})
        self.assertNotIn("solo", pools)
        self.assertEqual(removed, ["solo"])
        self.assertEqual(pools["pair"]["clients"], ["user:u2"])
        self.assertEqual(joined, ["user:u2"])
        self.assertEqual(ns["client_pool_map"], {"user:u2": "pair"})
        self.assertEqual(pools["busy"]["clients"], ["user:u3"])


if __name__ == "__main__":
    unittest.main()
