"""Country tracking: the lookup, the per-user store and /api/geo on a bare app."""
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.requests import Request

from crowdgpt_server.auth.store import UserStore
from crowdgpt_server.geo import lookup as lookup_module
from crowdgpt_server.geo import router as geo_router
from crowdgpt_server.geo.dependencies import LiveClients
from crowdgpt_server.geo.lookup import CountryLookup, alpha2_to_numeric
from crowdgpt_server.geo.service import stamp_client_country
from crowdgpt_server.geo.store import CountryStore


def _request(app=None, **headers):
    return Request({"type": "http", "method": "GET", "path": "/", "query_string": b"",
                    "headers": [(k.replace("_", "-").encode(), v.encode()) for k, v in headers.items()],
                    "client": ("198.51.100.4", 40000), "app": app})


class _Case(unittest.TestCase):
    def setUp(self):
        self.dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        # A record schedules a save 60 s later; no test should leave that timer behind.
        self.timer = self.enterContext(mock.patch("crowdgpt_server.geo.store.threading.Timer"))
        self.countries = CountryStore(self.dir / "user_countries.json")


class LookupTest(_Case):
    def setUp(self):
        super().setUp()
        self.lookup = CountryLookup(self.dir / "missing.mmdb")
        self.by_ip = self.enterContext(mock.patch.object(self.lookup, "by_ip", return_value="FR"))

    def test_cloudflare_header_counts_only_from_a_trusted_proxy(self):
        request = _request(cf_ipcountry="us")
        with mock.patch.object(lookup_module, "peer_in_trusted", return_value=True):
            self.assertEqual(self.lookup.for_request(request), "US")
        with mock.patch.object(lookup_module, "peer_in_trusted", return_value=False):
            self.assertEqual(self.lookup.for_request(request), "FR")

    def test_unknown_country_falls_back_to_the_ip(self):
        with mock.patch.object(lookup_module, "peer_in_trusted", return_value=True):
            self.assertEqual(self.lookup.for_request(_request(cf_ipcountry="XX")), "FR")

    def test_alpha2_to_numeric(self):
        self.assertEqual(alpha2_to_numeric("us"), "840")
        self.assertIsNone(alpha2_to_numeric("??"))


class StoreTest(_Case):
    def test_devices_of_one_user_share_an_entry(self):
        self.countries.record("user:u1:dev:a", "US", "198.51.100.4")
        self.countries.record("user:u1:dev:b", "FR")
        self.countries.record("ip:198.51.100.9", "DE")
        self.assertEqual(set(self.countries.entries), {"user:u1", "ip:198.51.100.9"})
        self.assertEqual(self.countries.entries["user:u1"]["country"], "FR")
        self.assertEqual(self.countries.entries["user:u1"]["last_ip"], "198.51.100.4")

    def test_saves_are_debounced_and_reload(self):
        self.countries.record("user:u1", "US")
        self.countries.record("user:u2", "US")
        self.assertEqual(self.timer.call_count, 1)
        self.countries.save()
        self.countries.record("user:u3", "US")
        self.assertEqual(self.timer.call_count, 2)
        again = CountryStore(self.countries.path)
        again.load()
        self.assertEqual(set(again.entries), {"user:u1", "user:u2"})

    def test_an_unreadable_file_starts_empty(self):
        self.countries.path.write_text("{")
        self.countries.load()
        self.assertEqual(self.countries.entries, {})


class GeoRouteTest(_Case):
    def setUp(self):
        super().setUp()
        now = time.time()
        self.live = LiveClients(
            active={"user:u1": now, "user:u2": now - 1000},
            hardware={"user:u1": {"country": "US"}, "user:u2": {"country": "FR"}, "user:u3": {"country": "US"}},
            round_state={"participating_clients": {"user:u2": 1}}, config={"IP_TIMEOUT_S": 900})
        self.app = FastAPI()
        self.app.state.countries = self.countries
        self.app.state.live_clients = self.live
        self.app.state.users = UserStore(self.dir / "users.json")
        self.app.include_router(geo_router.router)
        self.client = TestClient(self.app)

    def geo(self, mode):
        return self.client.get("/api/geo", params={"mode": mode}).json()

    def test_modes(self):
        self.countries.record("user:u9", "JP")
        self.assertEqual(self.geo("active")["by_alpha2"], {"US": 1})
        self.assertEqual(self.geo("active")["window_s"], 900)
        self.assertEqual(self.geo("round")["by_alpha2"], {"FR": 1})
        self.assertEqual(self.geo("registered")["by_numeric"], {"840": 2, "250": 1})
        self.assertEqual(self.geo("all_time")["by_alpha2"], {"JP": 1})
        self.assertIsNone(self.geo("all_time")["window_s"])
        self.assertEqual(self.geo("bogus")["mode"], "active")

    def test_stamp_updates_hardware_and_store(self):
        self.live.hardware["ip:198.51.100.4"] = {}
        lookup = mock.Mock(for_request=mock.Mock(return_value="DE"))
        self.assertEqual(stamp_client_country(_request(self.app), lookup, self.countries, self.live.hardware), "DE")
        self.assertEqual(self.live.hardware["ip:198.51.100.4"]["country"], "DE")
        self.assertEqual(self.countries.entries["ip:198.51.100.4"]["last_ip"], "198.51.100.4")

    def test_stamp_never_fails_the_request(self):
        lookup = mock.Mock(for_request=mock.Mock(side_effect=RuntimeError))
        self.assertIsNone(stamp_client_country(_request(self.app), lookup, self.countries, {}))


if __name__ == "__main__":
    unittest.main()
