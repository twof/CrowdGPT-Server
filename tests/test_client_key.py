"""The client key: which training client a request belongs to."""
import tempfile
import unittest
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from crowdgpt_server.auth.dependencies import ClientKey, sanitize_device_id, user_id_from_key
from crowdgpt_server.auth.store import UserStore


def make_app(users):
    app = FastAPI()
    app.state.users = users

    @app.get("/key")
    def key(client_key: ClientKey):
        return {"key": client_key}

    return app


class ClientKeyTest(unittest.TestCase):
    def setUp(self):
        self.users = UserStore(Path(self.enterContext(tempfile.TemporaryDirectory())) / "users.json")
        self.users.add_session("tok", "u1")
        self.client = TestClient(make_app(self.users))

    def key(self, **headers):
        return self.client.get("/key", headers=headers).json()["key"]

    def test_anonymous_is_ip_keyed(self):
        self.assertEqual(self.key(), "ip:testclient")
        self.assertEqual(self.key(**{"X-Client-Device": "phone"}), "ip:testclient")

    def test_unknown_token_is_ip_keyed(self):
        self.assertEqual(self.key(Authorization="Bearer nope"), "ip:testclient")

    def test_session_is_user_keyed_per_device(self):
        self.assertEqual(self.key(Authorization="Bearer tok"), "user:u1")
        self.assertEqual(self.key(Authorization="Bearer tok", **{"X-Client-Device": "ph one!"}), "user:u1:dev:phone")

    def test_sanitize_device_id(self):
        self.assertIsNone(sanitize_device_id(None))
        self.assertIsNone(sanitize_device_id("!!!"))
        self.assertEqual(sanitize_device_id("a" * 40), "a" * 32)

    def test_user_id_from_key(self):
        self.assertEqual(user_id_from_key("user:u1"), "u1")
        self.assertEqual(user_id_from_key("user:u1:dev:phone"), "u1")
        self.assertIsNone(user_id_from_key("ip:1.2.3.4"))
        self.assertIsNone(user_id_from_key(""))


if __name__ == "__main__":
    unittest.main()
