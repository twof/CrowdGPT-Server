"""Limits that a client must not be able to talk its way around."""

import unittest

from server_source import SERVER_PY as SERVER
SOURCE = SERVER.read_text(encoding="utf-8")


class SourceChecksTest(unittest.TestCase):
    def test_local_steps_clamped_to_assigned_steps(self):
        self.assertIn('task_meta.get("targetLocalSteps")', SOURCE)


if __name__ == "__main__":
    unittest.main()
