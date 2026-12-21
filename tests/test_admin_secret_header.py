"""The admin secret: read from a header, and required on every admin route.

`?secret=` puts the coordinator's admin credential into every proxy access log,
the operator's browser history, any `Referer` the admin page emits, and shell
history. A header is the supported form, and the query parameter stays as a
deprecated fallback:

    X-Admin-Secret: <secret>
    Authorization: Bearer <secret>
"""
import unittest

from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from crowdgpt_server.admin.dependencies import admin_ok, admin_secret, require_admin

try:  # only the coverage test needs the whole server
    import torch  # noqa: F401
    from crowdgpt_server import server
except ImportError:  # pragma: no cover
    server = None

SECRET = "unit-test-admin-secret"


class _Headers(dict):
    """Case-insensitive mapping, like Starlette's Headers."""

    def __init__(self, **items):
        super().__init__({k.lower(): v for k, v in items.items()})

    def get(self, key, default=None):
        return super().get(key.lower(), default)


class _Request:
    def __init__(self, **headers):
        self.headers = _Headers(**headers)


class AdminSecretResolutionTests(unittest.TestCase):
    def admin_secret(self, request, secret=""):
        return admin_secret(request, secret)

    def admin_ok(self, secret):
        return admin_ok(secret, SECRET)

    def test_header_secret_is_used(self):
        request = _Request(**{"X-Admin-Secret": SECRET})
        self.assertEqual(self.admin_secret(request), SECRET)
        self.assertTrue(self.admin_ok(self.admin_secret(request)))

    def test_header_secret_is_case_insensitive(self):
        request = _Request(**{"x-adMIN-sEcret": SECRET})
        self.assertEqual(self.admin_secret(request), SECRET)

    def test_header_wins_over_a_stale_query_parameter(self):
        request = _Request(**{"X-Admin-Secret": SECRET})
        self.assertEqual(self.admin_secret(request, "stale-bookmark"), SECRET)

    def test_bearer_token_is_accepted(self):
        request = _Request(Authorization=f"Bearer {SECRET}")
        self.assertEqual(self.admin_secret(request), SECRET)
        request = _Request(Authorization=f"bearer   {SECRET}  ")
        self.assertEqual(self.admin_secret(request), SECRET)

    def test_non_bearer_authorization_is_ignored(self):
        request = _Request(Authorization=f"Basic {SECRET}")
        self.assertEqual(self.admin_secret(request, ""), "")

    def test_query_parameter_still_works(self):
        self.assertEqual(self.admin_secret(_Request(), SECRET), SECRET)
        self.assertTrue(self.admin_ok(self.admin_secret(_Request(), SECRET)))

    def test_empty_header_falls_back_to_the_query_parameter(self):
        request = _Request(**{"X-Admin-Secret": "   "})
        self.assertEqual(self.admin_secret(request, SECRET), SECRET)

    def test_no_credential_anywhere_is_falsy(self):
        self.assertEqual(self.admin_secret(_Request()), "")
        self.assertFalse(self.admin_ok(self.admin_secret(_Request())))

    def test_wrong_secret_is_rejected(self):
        request = _Request(**{"X-Admin-Secret": "not-the-secret"})
        self.assertFalse(self.admin_ok(self.admin_secret(request)))

    def test_an_unset_secret_admits_nobody(self):
        self.assertFalse(admin_ok("", ""))
        self.assertFalse(admin_ok("anything", ""))


class RequireAdminTests(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        app.state.admin_secret = SECRET

        @app.get("/probe", dependencies=[Depends(require_admin)])
        def probe(n: int = 0):
            return {"n": n}

        self.app, self.client = app, TestClient(app)

    def test_header_bearer_and_query_are_accepted(self):
        for kw in ({"headers": {"X-Admin-Secret": SECRET}}, {"headers": {"Authorization": f"Bearer {SECRET}"}},
                   {"params": {"secret": SECRET}}):
            self.assertEqual(self.client.get("/probe", **kw).status_code, 200, kw)

    def test_missing_or_wrong_secret_is_refused(self):
        for kw in ({}, {"headers": {"X-Admin-Secret": "wrong"}}, {"params": {"secret": "wrong"}},
                   {"headers": {"X-Admin-Secret": "wrong"}, "params": {"secret": SECRET}}):
            response = self.client.get("/probe", **kw)
            self.assertEqual((response.status_code, response.json()), (403, {"detail": "Invalid secret"}), kw)

    def test_refused_before_parameters_are_validated(self):
        self.assertEqual(self.client.get("/probe", params={"n": "x"}).status_code, 403)

    def test_an_unset_secret_refuses_everyone(self):
        self.app.state.admin_secret = ""
        self.assertEqual(self.client.get("/probe").status_code, 403)
        self.assertEqual(self.client.get("/probe", headers={"X-Admin-Secret": "x"}).status_code, 403)


def _flat_routes(routes):
    """Routes, including those of included routers: newer FastAPI versions keep those nested."""
    for route in routes:
        inner = getattr(route, "original_router", None)
        if inner is not None:
            yield from _flat_routes(inner.routes)
        else:
            yield route


@unittest.skipIf(server is None, "needs torch and server")
class AdminRouteCoverageTests(unittest.TestCase):
    """Every admin route on the real app declares the guard."""

    # The loss evaluator downloads candidates with a one-off token instead.
    OWN_TOKEN = {"/api/admin/candidate/{part}"}
    OUTSIDE_ADMIN_PREFIX = {"/api/checkpoints", "/api/chunk_state"}

    def test_every_admin_route_requires_the_secret(self):
        # Reads the declared dependencies and sends no request: an unguarded /api/admin/reset would run.
        def is_admin(path):
            return path.startswith("/api/admin/") or path in self.OUTSIDE_ADMIN_PREFIX

        routes = [r for r in _flat_routes(server.app.routes) if is_admin(r.path)]
        # The schema lists every route however FastAPI nests them, so none can be missed here.
        self.assertEqual({r.path for r in routes}, {p for p in server.app.openapi()["paths"] if is_admin(p)})
        self.assertGreaterEqual(len(routes), 28)
        unguarded = {r.path for r in routes
                     if not any(d.call is require_admin for d in r.dependant.dependencies)}
        self.assertEqual(unguarded, self.OWN_TOKEN)

    def test_the_configured_secret_reaches_the_app(self):
        self.assertEqual(server.app.state.admin_secret, server.ADMIN_SECRET)


if __name__ == "__main__":
    unittest.main()
