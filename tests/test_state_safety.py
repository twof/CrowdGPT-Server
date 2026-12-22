"""State-safety regressions: importing server.py must not overwrite state, users.json
writes are atomic, and the cleanup thread survives races.

Like test_reload_checkpoint.py, these tests do not import server.py (importing it
used to overwrite users.json and global_state.json). They extract the real
functions with ``ast`` and run them in a namespace that stands in for the module.

Run:  python3 -m unittest discover -s tests -v
"""
import ast
import logging
import threading
import time
import unittest
from types import SimpleNamespace

from crowdgpt_server.pools.waiting import WaitingClients
from server_source import SERVER_PY
TREE = ast.parse(SERVER_PY.read_text(encoding="utf-8"))


def _function(name):
    for node in TREE.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    raise AssertionError(f"{name} not found in server.py")


def _load(names, ns):
    funcs = []
    for name in names:
        fn = _function(name)
        fn.decorator_list = []
        funcs.append(fn)
    exec(compile(ast.Module(body=funcs, type_ignores=[]), str(SERVER_PY), "exec"), ns)
    return ns


def _calls_atexit_register(node):
    return any(
        isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "register"
        and isinstance(n.func.value, ast.Name)
        and n.func.value.id == "atexit"
        for n in ast.walk(node)
    )


class ExitHookTest(unittest.TestCase):
    def test_import_does_not_register_exit_save(self):
        top_level = [n for n in TREE.body if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
        self.assertFalse(any(_calls_atexit_register(n) for n in top_level))

    def test_startup_registers_exit_save(self):
        self.assertTrue(_calls_atexit_register(_function("startup")))

    def test_shutdown_saves_once(self):
        # uvicorn re-raises SIGTERM after shutdown, so atexit hooks never run; shutdown() must save.
        calls = []
        atexit_stub = type("A", (), {"unregister": staticmethod(lambda fn: calls.append(("unregister", fn)))})
        save = lambda: calls.append("save")
        ns = _load(("shutdown",), {"atexit": atexit_stub, "emergency_save": save})
        ns["shutdown"]()
        self.assertEqual(calls, [("unregister", save), "save"])


class _VanishingFile:
    def stat(self):
        raise FileNotFoundError("removed by aggregation")

    def unlink(self):
        raise AssertionError("must not unlink a file it could not stat")


class _DeltaDir:
    def glob(self, _pattern):
        return [_VanishingFile()]


class CleanupTest(unittest.TestCase):
    def _ns(self):
        self.expired = []
        noop = lambda *a, **k: None  # noqa: E731
        return _load(("cleanup_loop", "_cleanup_tick"), {
            "time": time, "_trim_heap": noop, "gc": type("G", (), {"collect": staticmethod(noop)}),
            "log": logging.getLogger("test"), "AUTH_LIMITS": SimpleNamespace(prune=lambda now: None),
            "active_clients": {}, "WAITING": WaitingClients(),
            "client_hardware": {}, "client_last_submit": {},
            "expire_bans": lambda now: self.expired.append(now),
            "db": {"tasks": {}, "shardMeta": {}, "pendingSubmissions": {}},
            "FL_CONFIG": {"IP_TIMEOUT_S": 60, "SHARD_TIMEOUT_S": 60, "CLEANUP_INTERVAL_S": 0},
            "DELTA_TEMP_DIR": _DeltaDir(), "UPLOADS": SimpleNamespace(expire=noop),
            "_sweep_orphans": noop, "LIFECYCLE": SimpleNamespace(tick=noop),
            "STREAMS": SimpleNamespace(forget_absent=noop),
            # _cleanup_tick sweeps orphans under pool_lock against live pools/deltas
            "pool_lock": threading.Lock(), "pools": {}, "ready_pools": [], "AGG_QUEUE": SimpleNamespace(in_use={}),
        })

    def test_tick_survives_delta_file_vanishing_and_expires_bans(self):
        ns = self._ns()
        ns["_cleanup_tick"]()
        self.assertEqual(len(self.expired), 1)

    def test_loop_keeps_running_after_a_failed_tick(self):
        ns = self._ns()
        calls = []

        def tick():
            calls.append(1)
            if len(calls) == 1:
                raise KeyError("raced")
            raise SystemExit  # stop the infinite loop after the second pass

        ns["_cleanup_tick"] = tick
        with self.assertLogs("test", level="ERROR"):
            with self.assertRaises(SystemExit):
                ns["cleanup_loop"]()
        self.assertEqual(len(calls), 2)


if __name__ == "__main__":
    unittest.main()
