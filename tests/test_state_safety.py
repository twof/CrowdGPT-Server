"""State-safety regressions: importing server.py must not overwrite state, and a
shutdown saves it once.

Like test_reload_checkpoint.py, these tests do not import server.py (importing it
used to overwrite users.json and global_state.json). They extract the real
functions with ``ast`` and run them in a namespace that stands in for the module.

Run:  python3 -m unittest discover -s tests -v
"""
import ast
import unittest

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


if __name__ == "__main__":
    unittest.main()
