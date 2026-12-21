"""The minimum client version: where it comes from, and who it refuses."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from crowdgpt_server.client_version import ClientVersionGate, version_tuple


def _request(**headers):
    return SimpleNamespace(headers={k.replace("_", "-"): v for k, v in headers.items()})


class ClientVersionTest(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "min_client_version.json"

    def gate(self, env="", saved=None, **kw):
        if saved is not None: self.path.write_text(json.dumps({"min": saved}))
        return ClientVersionGate(self.path, env, **kw)

    def test_the_newer_of_file_and_environment_wins(self):
        self.assertEqual(self.gate().minimum, "")
        self.assertEqual(self.gate(env="4.24").minimum, "4.24")
        self.assertEqual(self.gate(env="4.24", saved="4.9").minimum, "4.24")   # compared as numbers
        self.assertEqual(self.gate(env="4.24", saved="4.25").minimum, "4.25")
        self.assertEqual(self.gate(saved="junk").minimum, "")
        self.path.write_text("{")
        self.assertEqual(self.gate(env="4.24").minimum, "4.24")

    def test_old_clients_are_told_to_update(self):
        gate = self.gate(env="4.24")
        for version in ("4.24", "4.25", "4.24.1-beta"):
            self.assertIsNone(gate.check(_request(X_Client_Version=version)), version)
        for version in ("4.9", "4.23", "junk"):
            response = gate.check(_request(X_Client_Version=version))
            self.assertEqual((response.status_code, response.headers["x-status"]), (426, "update"), version)
        self.assertEqual(json.loads(response.body)["minVersion"], "4.24")

    def test_clients_without_a_version(self):
        self.assertEqual(self.gate(env="4.24").check(_request()).status_code, 426)
        self.assertIsNone(self.gate(env="4.24", block_unversioned=False).check(_request()))
        self.assertIsNone(self.gate().check(_request()))   # no minimum, nobody refused

    def test_set_survives_a_restart_and_can_be_cleared(self):
        self.gate().set("4.30")
        self.assertEqual(self.gate().minimum, "4.30")
        self.gate().set("")
        self.assertEqual(self.gate().minimum, "")

    def test_version_tuple(self):
        self.assertEqual(version_tuple("4.24.1-rc1"), (4, 24, 1))
        self.assertEqual(version_tuple("x"), ())


if __name__ == "__main__":
    unittest.main()
