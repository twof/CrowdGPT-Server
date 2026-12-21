"""PUT /fl/object on a bare app: the local stand-in for presigned object storage."""
import hashlib
import tempfile
import unittest
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI
from fastapi.testclient import TestClient

from crowdgpt_server.orchestrator.objects import LocalObjectStore
from crowdgpt_server.uploads import objects
from crowdgpt_server.uploads.dependencies import ObjectUploads

KEY = "deltas/r1/a.bin"


class ObjectUploadTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.tmp = root / "tmp"
        self.tmp.mkdir()
        self.store = LocalObjectStore(root / "objects", secret=b"s" * 32, url_base="http://testserver/fl/object")
        self.app = FastAPI()
        self.app.state.object_uploads = ObjectUploads(store=self.store, tmp_dir=self.tmp, max_bytes=100)
        self.app.include_router(objects.router)
        self.client = TestClient(self.app)

    def put(self, body, promised=None):
        """PUT body on a grant for `promised` (the body itself unless given)."""
        sha = hashlib.sha256(body if promised is None else promised).hexdigest()
        url = urlsplit(self.store.grant_put(KEY, sha).url)
        return self.client.put(f"{url.path}?{url.query}", content=body)

    def tearDown(self):
        self.assertEqual(list(self.tmp.iterdir()), [])   # no partial file is ever left behind

    def test_stores_the_object(self):
        response = self.put(b"delta")
        self.assertEqual((response.status_code, response.json()["ok"]), (200, True))
        self.assertEqual(self.store.path_for(KEY).read_bytes(), b"delta")

    def test_refuses_a_bad_signature(self):
        response = self.client.put(f"/fl/object/{KEY}", params={"exp": 9999999999, "sha256": "a" * 64, "sig": "x"})
        self.assertEqual((response.status_code, response.json()["detail"]), (403, {"reason": "bad_or_expired_grant"}))

    def test_refuses_other_content_than_was_granted(self):
        response = self.put(b"delta", promised=b"something else")
        self.assertEqual((response.status_code, response.json()["detail"]), (400, {"reason": "object_hash_mismatch"}))

    def test_refuses_empty_and_oversized_objects(self):
        self.assertEqual(self.put(b"").status_code, 400)
        self.assertEqual(self.put(b"x" * 101).status_code, 413)

    def test_404_without_an_object_store(self):
        self.app.state.object_uploads = ObjectUploads(store=None, tmp_dir=self.tmp, max_bytes=100)
        self.assertEqual(self.put(b"delta").status_code, 404)


if __name__ == "__main__":
    unittest.main()
