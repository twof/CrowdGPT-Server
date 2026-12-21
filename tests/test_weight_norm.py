"""The cached weight norm /api/stats shows: recomputed rarely, and never while aggregating."""
import unittest
from unittest import mock

import torch

from crowdgpt_server.model import norm
from crowdgpt_server.model.state import ModelState


class WeightNormTest(unittest.TestCase):
    def setUp(self):
        self.model, self.norm = ModelState(step=1, weights=torch.full((4,), 2.0)), norm.WeightNorm()

    def test_no_weights_is_zero(self):
        self.assertEqual(self.norm.value(ModelState(), aggregating=False), 0.0)

    def test_computed_once_per_step(self):
        with mock.patch.object(norm, "flat_norm", wraps=norm.flat_norm) as measured:
            self.assertEqual([self.norm.value(self.model, aggregating=False) for _ in range(3)], [4.0] * 3)
            self.assertEqual(measured.call_count, 1)
            self.model.step = 2
            self.norm.value(self.model, aggregating=False)
            self.assertEqual(measured.call_count, 2)

    def test_last_value_while_aggregating_or_on_error(self):
        self.norm.value(self.model, aggregating=False)
        self.model.step, self.model.weights = 2, torch.zeros(4)
        self.assertEqual(self.norm.value(self.model, aggregating=True), 4.0)
        with mock.patch.object(norm, "flat_norm", side_effect=RuntimeError("unknown parameter type")):
            self.assertEqual(self.norm.value(self.model, aggregating=False), 4.0)

    def test_reset_forgets_the_value(self):
        self.norm.value(self.model, aggregating=False)
        self.norm.reset()
        self.assertEqual(self.norm.value(self.model, aggregating=True), 0.0)


if __name__ == "__main__":
    unittest.main()
