"""Power-solo training is enabled by default. tests/test_pool_cross_check.py covers how its delta is checked."""

import ast
import os
import typing
import unittest
from unittest import mock

from server_source import SERVER_PY as SERVER
TREE = ast.parse(SERVER.read_text(encoding="utf-8"))


class _Log:
    def __getattr__(self, name):
        return lambda *a, **k: None


def _definition(name):
    for node in TREE.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            node.decorator_list = []
            mod = ast.Module(body=[node], type_ignores=[])
            return compile(mod, str(SERVER), "exec")
        if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id == name:
            mod = ast.Module(body=[node], type_ignores=[])
            return compile(mod, str(SERVER), "exec")
    raise AssertionError(f"not found in server.py: {name}")


def _load(name, extra=None):
    ns = {"os": os, "Optional": typing.Optional, "log": _Log(),
          "_env_float": lambda key, default: float(os.getenv(key, default))}
    ns.update(extra or {})
    exec(_definition(name), ns)
    return ns


class PowerSolo(unittest.TestCase):
    def test_solo_is_enabled_by_default(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            ns = _load("POWER")
        self.assertTrue(ns["POWER"]["SOLO_ENABLED"])

    def test_solo_can_still_be_disabled(self):
        with mock.patch.dict(os.environ, {"CROWDGPT_POWER_SOLO_ENABLED": "0"}, clear=True):
            ns = _load("POWER")
        self.assertFalse(ns["POWER"]["SOLO_ENABLED"])


if __name__ == "__main__":
    unittest.main()
