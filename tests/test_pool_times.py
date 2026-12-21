"""Pool times: how long clients wait for a task, how long pool members take to deliver, how pools end.

`_complete_pool_sync` comes from server.py (extracted with ast, side effects stubbed).
"""

import ast
import os
import threading
import time
import unittest
from unittest import mock

from crowdgpt_server.pools import times as pool_times
from crowdgpt_server.pools.times import PoolTimes
from server_source import SERVER_PY as SERVER
TREE = ast.parse(SERVER.read_text(encoding="utf-8"))


class _Log:
    def __getattr__(self, name):
        return lambda *a, **k: None


def _extract(names):
    body = []
    for node in TREE.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            node.decorator_list = []
            body.append(node)
    found = {n.name for n in body if isinstance(n, ast.FunctionDef)}
    missing = set(names) - found
    if missing:
        raise AssertionError(f"not found in server.py: {sorted(missing)}")
    return ast.Module(body=body, type_ignores=[])


class TaskWaits(unittest.TestCase):
    def setUp(self):
        self.times = PoolTimes(quiet_s=300)

    def ask(self, c, t):
        self.times.asked(c, now=t)

    def test_wait_runs_from_first_ask_to_the_task(self):
        for t in (100.0, 160.0, 220.0, 280.0):
            self.ask("c", t)
        self.times.issued("c", {"pool_id": "p"}, now=300.0)
        self.assertEqual(self.times.rows["waits"], [(300.0, 200.0)])
        self.assertNotIn("c", self.times.waiting)

    def test_refetching_the_same_task_is_not_a_new_wait(self):
        pool = {"pool_id": "p"}
        self.ask("c", 100.0)
        self.times.issued("c", pool, now=700.0)
        self.ask("c", 710.0)                                # asked again after a failed download
        self.times.issued("c", pool, now=712.0)
        self.assertEqual(len(self.times.rows["waits"]), 1)
        self.assertNotIn("c", self.times.waiting)
        self.ask("c", 4000.0)                               # next task, from another pool
        self.times.issued("c", {"pool_id": "q"}, now=4300.0)
        self.assertEqual(self.times.rows["waits"][-1], (4300.0, 300.0))

    def test_a_client_that_went_quiet_starts_a_new_wait(self):
        self.ask("c", 0.0)
        self.ask("c", 10_000.0)                             # gone longer than IP_TIMEOUT_S
        self.times.issued("c", {"pool_id": "p"}, now=10_060.0)
        self.assertEqual(self.times.rows["waits"], [(10_060.0, 60.0)])

    def test_no_ask_records_nothing(self):
        self.times.issued("c", {"pool_id": "p"}, now=5.0)
        self.assertEqual(self.times.rows["waits"], [])

    def test_stamps_of_clients_that_left_are_pruned(self):
        self.enterContext(mock.patch.object(pool_times, "MAX_ROWS", 3))
        for i in range(4):
            self.ask(f"gone{i}", 0.0)
        self.ask("here", 1000.0)
        self.assertEqual(set(self.times.waiting), {"here"})


class PoolEnds(unittest.TestCase):
    def setUp(self):
        self.times = PoolTimes(quiet_s=300)

    def test_member_times_spread_and_completion(self):
        pool = {"pool_id": "p", "activated_at": 1000.0, "submitted_at": {"a": 2200.0, "b": 1600.0},
                "completing_at": 2200.0}
        self.times.ended(pool, "complete", now=2260.0)
        self.assertEqual(sorted(s for _t, s in self.times.rows["members"]), [600.0, 1200.0])
        self.assertEqual(self.times.rows["pools"], [(2260.0, "complete", 600.0, 60.0)])

    def test_pool_that_never_started_only_counts_its_outcome(self):
        self.times.ended({"pool_id": "p", "created_at": 0.0}, "dissolved", now=3600.0)
        self.assertEqual(self.times.rows["members"], [])
        self.assertEqual(self.times.rows["pools"], [(3600.0, "dissolved", None, None)])

    def test_bad_record_does_not_raise(self):
        self.times.ended({"pool_id": "p", "activated_at": "?", "submitted_at": {"a": 1.0}}, "complete")

    def test_lists_are_capped(self):
        cap = pool_times.MAX_ROWS
        for i in range(cap + 10):
            self.times.append("waits", (float(i), 1.0))
        self.assertEqual(len(self.times.rows["waits"]), cap)
        self.assertEqual(self.times.rows["waits"][0][0], 10.0)


class MissingDeltas(unittest.TestCase):
    """Members that were handed the task but never delivered, and why."""

    def setUp(self):
        self.times = PoolTimes(quiet_s=300)

    def reasons(self):
        return sorted(r for _t, r in self.times.rows["missing"])

    def test_member_still_there_at_the_close_missed_the_deadline(self):
        pool = {"pool_id": "p", "activated_at": 0.0, "issued_to": ["a", "b"], "submitted_at": {"a": 600.0}}
        self.times.ended(pool, "partial", now=4600.0)
        self.assertEqual(self.times.rows["missing"], [(4600.0, "deadline")])

    def test_members_that_left_keep_their_reason(self):
        pool = {"pool_id": "p", "activated_at": 0.0, "issued_to": ["a", "b", "c"], "submitted_at": {},
                "left_why": {"b": "silent", "c": "released"}}
        self.times.ended(pool, "released", now=4600.0)
        self.assertEqual(self.reasons(), ["deadline", "released", "silent"])

    def test_round_end_replaces_the_deadline_but_not_a_leave_reason(self):
        pool = {"pool_id": "p", "activated_at": 0.0, "issued_to": ["a", "b", "c"], "submitted_at": {"a": 60.0},
                "left_why": {"c": "silent"}}
        self.times.ended(pool, "partial", now=900.0, missing="roundEnded")
        self.assertEqual(self.reasons(), ["roundEnded", "silent"])

    def test_nobody_handed_the_task_records_nothing(self):
        self.times.ended({"pool_id": "p", "created_at": 0.0}, "dissolved", now=3600.0)
        pool = {"pool_id": "q", "activated_at": 0.0, "issued_to": ["a"], "submitted_at": {"a": 60.0}}
        self.times.ended(pool, "complete", now=120.0)
        self.assertEqual(self.times.rows["missing"], [])

class Summary(unittest.TestCase):
    def setUp(self):
        self.times = PoolTimes(quiet_s=300)

    def test_empty(self):
        s = self.times.summary(now=0.0)
        self.assertEqual((s["tasks"], s["deltas"], s["pools"], s["waitShare"]), (0, 0, 0, None))
        self.assertIsNone(s["waitForTaskMinutes"])
        self.assertEqual(s["missingDeltas"], {})

    def test_values(self):
        now = 100_000.0
        for m in range(1, 11):                                   # waits of 1..10 min
            self.times.append("waits", (now, 60.0 * m))
        for _ in range(4):                                       # 4 deltas, 60 min each
            self.times.append("members", (now, 3600.0))
        self.times.append("pools", (now, "complete", 300.0, 30.0))
        self.times.append("pools", (now, "partial", None, 90.0))
        self.times.append("pools", (now, "dissolved", None, None))
        self.times.append("waits", (now - 25 * 3600, 99999.0))   # older than the window
        for reason in ("deadline", "silent", "deadline", "released"):
            self.times.append("missing", (now, reason))
        self.times.append("missing", (now - 25 * 3600, "silent"))
        s = self.times.summary(now=now)
        self.assertEqual(s["tasks"], 10)
        self.assertEqual(s["waitForTaskMinutes"], {"p50": 6.0, "p90": 10.0, "max": 10.0})
        self.assertEqual(s["activationToDeltaMinutes"], {"p50": 60.0, "p90": 60.0, "max": 60.0})
        self.assertEqual(s["deltaSpreadMinutes"], {"p50": 5.0, "p90": 5.0, "max": 5.0})
        self.assertEqual(s["completionMinutes"], {"p50": 1.5, "p90": 1.5, "max": 1.5})
        self.assertEqual(s["outcomes"], {"complete": 1, "partial": 1, "dissolved": 1})
        self.assertEqual(s["missingDeltas"], {"deadline": 2, "silent": 1, "released": 1})
        # 55 min waiting against 240 min holding a task
        self.assertAlmostEqual(s["waitShare"], round(55 / 295, 3))


class CompletePoolOutcome(unittest.TestCase):
    """_complete_pool_sync records how each completion ended."""

    def _run(self, survivors=None, deltas=2, clients=2, explode=False):
        times = PoolTimes(quiet_s=300)
        ns = {"time": time, "log": _Log(), "POOL_TIMES": times}
        applied = []

        def cross_check(pool):
            if explode:
                raise RuntimeError("disk full")
            return survivors

        ns.update({
            "os": os, "PUB": _Log(), "CROWDGPT_AGG_MODE": "online",
            "CROSS_CHECK": {"TARGET_BATCH_SIZE": 2}, "POWER_POOL_ID": "power", "POWER": {"SOLO_WEIGHT": 1.0},
            "pool_lock": threading.Lock(), "_apply_lock": threading.Lock(), "pools": {}, "ready_pools": [],
            "_persist_pool_status": lambda pool, status: None, "_persist_pool_removed": lambda pid: None,
            "_run_pool_cross_check": cross_check, "_pub_pool_result": lambda pool, s: None,
            "_pool_delta_stats": lambda s: {"tokens": 100, "optimizerSteps": 500},
            "_any_sparse": lambda s: False, "_merge_pool_deltas": lambda pid, s: "/tmp/merged.delta",
            "_merge_power_solo": lambda pool, s: None, "_wait_no_serving": lambda: None,
            "apply_round_aggregation": lambda entries: applied.extend(entries),
            "_protect_agg_deltas": lambda entries: None, "_release_agg_deltas": lambda entries: None,
            "_persist_agg_queued": lambda entry: None, "_persist_agg_started": lambda batch: None,
            "_persist_agg_finished": lambda batch: None,
            "_online_agg_queue": [], "ONLINE_AGG_MAX_BATCH": 8,
        })
        exec(compile(_extract(("_complete_pool_sync", "_complete_pool_async", "_drain_online_agg_queue")),
                     str(SERVER), "exec"), ns)
        names = ["x", "y", "z"][:clients]
        pool = {"pool_id": "p1", "chunk_idx": 7, "clients": names, "hardware_sig": ("sig", 2),
                "target_steps": 500, "activated_at": time.time() - 3600,
                "deltas": {c: f"/tmp/{c}.delta" for c in names[:deltas]},
                "submitted_at": {c: time.time() - 60 for c in names[:deltas]}}
        ns["pools"]["p1"] = pool
        ns["_complete_pool_async"](pool)
        (_t, outcome, _spread, completion), = times.rows["pools"]
        self.assertIsNotNone(completion)
        self.assertEqual(pool["outcome"], outcome)
        return outcome, ns, applied

    def test_complete(self):
        outcome, ns, applied = self._run(survivors=[("/tmp/x.delta", 0.5), ("/tmp/y.delta", 0.5)])
        self.assertEqual(outcome, "complete")
        self.assertEqual(len(applied), 1)
        self.assertEqual(len(ns["POOL_TIMES"].rows["members"]), 2)

    def test_partial(self):
        outcome, _ns, _a = self._run(survivors=[("/tmp/x.delta", 1.0)], deltas=1)
        self.assertEqual(outcome, "partial")

    def test_discarded(self):
        outcome, _ns, applied = self._run(survivors=[])
        self.assertEqual(outcome, "discarded")
        self.assertEqual(applied, [])

    def test_failed(self):
        outcome, ns, _a = self._run(explode=True)
        self.assertEqual(outcome, "failed")
        self.assertNotIn("p1", ns["pools"])


if __name__ == "__main__":
    unittest.main()
