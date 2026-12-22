"""Importing server.py must not overwrite saved state with defaults, so only startup registers the save at exit
(test_lifespan.py). Read from the source, because the import would already have done it."""
import ast

from server_source import SERVER_PY


def test_the_import_registers_no_exit_save():
    tree = ast.parse(SERVER_PY.read_text(encoding="utf-8"))
    calls = [ast.unparse(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)]
    assert calls and "atexit.register" not in calls
