"""Pool matching: who may share a pool, and what a ban or a restart leaves of it."""

import json
import struct
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from crowdgpt_server.pools.waiting import WaitingClients
from crowdgpt_server.admin.purge import WorkPurge
from crowdgpt_server.pools.compat import Compatibility
from crowdgpt_server.pools.state import PoolState
from pool_services import matchmaker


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
        self.active = {}
        self.matchmaker = matchmaker({
            "MATCHMAKING": {"STARVED_ADMIT_S": 10}, "active_clients": self.active,
            "WAITING": WaitingClients({"ip:w": {"since": self.now - 100, "hw": _sig(True)}}),
            "COMPAT": SimpleNamespace(compatible=lambda a, b: True),
        })
        self.pool = {"clients": ["ip:a"], "hardware_sig": _sig(True)}

    def test_waiter_that_stopped_polling_does_not_hold_the_pool(self):
        self.active["ip:w"] = self.now - 2000
        self.assertFalse(self.matchmaker.starved_peer_waiting(self.pool))

    def test_live_waiter_still_holds_the_pool(self):
        self.active["ip:w"] = self.now
        self.assertTrue(self.matchmaker.starved_peer_waiting(self.pool))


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
        in_pool.write_text("delta")
        pools["busy"]["deltas"]["user:u1"] = str(in_pool)
        round_state = {"pending_deltas": [str(mine), str(other)]}
        for f, key in ((mine, "user:u1:dev:laptop"), (other, "user:u2")):
            header = json.dumps({"nodeKey": key}).encode()
            f.write_bytes(struct.pack("<I", len(header)) + header)
        state = PoolState(by_id=pools, by_client={"user:u1": "pair", "user:u2": "pair"})
        purge = WorkPurge(state, round_state, store=SimpleNamespace(removed=removed.append, joined=lambda pool, c: joined.append(c)), lock=threading.RLock())
        self.assertEqual(purge.purge("u1"), 2)
        self.assertEqual(round_state["pending_deltas"], [str(other)])
        self.assertEqual([f.exists() for f in (mine, other, in_pool)], [False, True, False])
        self.assertEqual(pools["busy"]["deltas"], {})
        self.assertNotIn("solo", pools)
        self.assertEqual(removed, ["solo"])
        self.assertEqual(pools["pair"]["clients"], ["user:u2"])
        self.assertEqual(joined, ["user:u2"])
        self.assertEqual(state.by_client, {"user:u2": "pair"})
        self.assertEqual(pools["busy"]["clients"], ["user:u3"])


if __name__ == "__main__":
    unittest.main()
