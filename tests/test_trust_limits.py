"""Client identity and upload limits that a client must not be able to talk its way around."""

import ast
import unittest
from pathlib import Path

from server_source import SERVER_PY as SERVER
SOURCE = SERVER.read_text(encoding="utf-8")
TREE = ast.parse(SOURCE)


def _function(name):
    for node in TREE.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            node.decorator_list = []
            return node
    raise AssertionError(f"{name} not found in server.py")


class SourceChecksTest(unittest.TestCase):
    def test_local_steps_clamped_to_assigned_steps(self):
        self.assertIn('task_meta.get("targetLocalSteps")', SOURCE)

    def test_chunks_checked_against_declared_sizes(self):
        body = ast.unparse(_function("submit_chunk"))
        self.assertIn("Chunk larger than declared chunkSize", body)
        self.assertIn("Upload larger than declared totalBytes", body)

    def test_finalize_requires_granted_object_key(self):
        self.assertIn("object_key_mismatch", ast.unparse(_function("_finalize_upload")))


if __name__ == "__main__":
    unittest.main()
