"""The admin geo routes on a bare app."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from crowdgpt_server.admin import geo as geo_admin
from crowdgpt_server.geo import router as geo_router
from crowdgpt_server.geo.dependencies import LiveClients
from crowdgpt_server.geo.store import CountryStore

SECRET = "unit-test-admin-secret"


class GeoAdminTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch("crowdgpt_server.geo.store.threading.Timer"))
        app = FastAPI()
        app.state.admin_secret = SECRET
        app.state.countries = CountryStore(Path(self.enterContext(tempfile.TemporaryDirectory())) / "c.json")
        app.state.country_lookup = mock.Mock(backend=None, for_request=mock.Mock(return_value="US"))
        app.state.live_clients = LiveClients(active={}, hardware={}, round_state={}, config={"IP_TIMEOUT_S": 900})
        app.include_router(geo_admin.router)
        app.include_router(geo_router.router)
        self.app = app
        self.client = TestClient(app, headers={"X-Admin-Secret": SECRET})

    def test_the_router_guards_every_route(self):
        anonymous = TestClient(self.app)
        self.assertEqual(anonymous.get("/api/admin/geo_debug").status_code, 403)
        self.assertEqual(anonymous.post("/api/admin/test_country").status_code, 403)

    def test_a_test_country_reaches_the_map_and_the_debug_page(self):
        out = self.client.post("/api/admin/test_country", params={"client_key": "user:x", "country": "fr"})
        self.assertEqual(out.json(), {"ok": True, "client_key": "user:x", "country": "FR"})
        for mode in ("active", "registered", "all_time"):
            self.assertEqual(self.client.get("/api/geo", params={"mode": mode}).json()["by_alpha2"], {"FR": 1}, mode)
        debug = self.client.get("/api/admin/geo_debug").json()
        self.assertEqual((debug["backend"], debug["self"]["resolved_country"]), ("disabled", "US"))
        self.assertEqual(debug["counts"], {"active_clients": 1, "client_hardware": 1, "hardware_with_country": 1,
                                           "user_countries_persisted": 1})

    def test_test_country_validates(self):
        for params in ({"client_key": "x", "country": "FRA"}, {"country": "FR"}):
            self.assertEqual(self.client.post("/api/admin/test_country", params=params).status_code, 400)


if __name__ == "__main__":
    unittest.main()
