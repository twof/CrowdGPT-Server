"""`/fl/round_status` reports the gate a pool actually goes through.

With no replay evaluator, `CROWDGPT_GATE_FALLBACK = "legacy"` sends pools through
the geometric cross-check, but `objectiveGate` used to say every delta is accepted
without being measured.
"""
import os
import unittest
from unittest import mock

from crowdgpt_server.crosschecks.gate import CrossCheckGate


class GateStateFallbackTest(unittest.TestCase):
    def setUp(self):
        environment = mock.patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop("CROWDGPT_CROSS_CHECK", None)

    def _gate(self, fallback):
        return CrossCheckGate(mock.Mock(), publog=mock.Mock(), fallback=fallback)

    def test_legacy_fallback(self):
        state = self._gate("legacy").state()
        self.assertEqual(state["level"], "unmeasured")
        self.assertEqual(state["crossCheck"], "legacy")
        self.assertNotIn("ACCEPTED", state["warning"])

    def test_accept_fallback(self):
        state = self._gate("accept").state()
        self.assertEqual(state["crossCheck"], "objective")
        self.assertIn("ACCEPTED without being measured", state["warning"])

    def test_forced_legacy_mode(self):
        os.environ["CROWDGPT_CROSS_CHECK"] = "legacy"
        state = self._gate("accept").state()
        self.assertEqual(state["crossCheck"], "legacy")
        self.assertNotIn("ACCEPTED", state["warning"])

    def test_dispatch_matches_reported_path(self):
        for fallback, geometric in (("legacy", True), ("accept", False)):
            gate = self._gate(fallback)
            gate.check([], 0)
            self.assertEqual(gate.geometric.check.called, geometric)
            self.assertEqual(gate.state()["crossCheck"], "legacy" if geometric else "objective")


if __name__ == "__main__":
    unittest.main()
