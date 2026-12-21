"""Slow work and threading locks must stay off the event loop, or one upload stalls every client."""

import ast
import threading
import unittest
from unittest import mock
from pathlib import Path
from types import SimpleNamespace

from fastapi import HTTPException

from crowdgpt_server.auth import service
from crowdgpt_server.auth.store import hash_password
from crowdgpt_server.pools.state import PoolState

from pool_services import aggregation_queue, completion
from server_source import PACKAGE_DIR, SERVER_PY as SERVER
TREE = ast.parse(SERVER.read_text(encoding="utf-8"))
# Modules with route handlers. Each one is held to the same rules as server.py.
HANDLER_TREES = [TREE] + [ast.parse((PACKAGE_DIR / path).read_text(encoding="utf-8"))
                          for path in ("auth/router.py", "auth/dependencies.py", "leaderboards/router.py",
                                       "proposals/router.py", "geo/router.py", "admin/moderation.py", "admin/accounts.py", "admin/rounds.py", "admin/pools.py", "status/router.py", "uploads/objects.py", "uploads/router.py")]
THREAD_LOCKS = {"pool_lock", "pools.lock", "coordinator.round_lock", "UPLOADS.lock", "uploads.lock", "USERS.lock", "users.lock", "COUNTRIES.lock", "countries.lock", "shard_lock", "stats_lock"}
# submit_chunk only updates byte counters under uploads.lock, and no holder of that lock does large IO.
# startup runs once before the server accepts requests.
ALLOWED = {"submit_chunk": {"uploads.lock"}, "startup": THREAD_LOCKS}


def _function(name):
    for tree in HANDLER_TREES:
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
                return node
    raise AssertionError(f"{name} not found in server.py or a router")


def _locks_taken(node):
    return {ast.unparse(item.context_expr) for w in ast.walk(node) if isinstance(w, ast.With)
            for item in w.items} & THREAD_LOCKS


def _calls(node, name):
    return [c for c in ast.walk(node) if isinstance(c, ast.Call)
            and getattr(c.func, "id", getattr(c.func, "attr", None)) == name]


def _handed_to_lane(node):
    return [ast.unparse(c.args[0]) for c in _calls(node, "run") if ast.unparse(c.func) == "lane.run"]


def _load(names, ns):
    funcs = []
    for n in names:
        f = _function(n)
        f.decorator_list = []
        funcs.append(f)
    exec(compile(ast.Module(body=funcs, type_ignores=[]), str(SERVER), "exec"), ns)
    return ns


class AsyncHandlerTest(unittest.TestCase):
    def test_no_threading_lock_inside_async_handlers(self):
        for node in (n for tree in HANDLER_TREES for n in tree.body):
            if isinstance(node, ast.AsyncFunctionDef):
                self.assertEqual(_locks_taken(node) - ALLOWED.get(node.name, set()), set(), node.name)

    def test_app_state_providers_stay_on_the_event_loop(self):
        """FastAPI runs a plain `def` provider on the worker threads, so an async route that uses one
        waits for a free thread. Providers that only read app.state have no reason to."""
        found, blocking = 0, []
        for path in sorted(PACKAGE_DIR.rglob("dependencies.py")):
            for node in ast.parse(path.read_text(encoding="utf-8")).body:
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)): continue
                last = node.body[-1]
                if isinstance(last, ast.Return) and ast.unparse(last).startswith("return request.app.state."):
                    found += 1
                    if isinstance(node, ast.FunctionDef): blocking.append(node.name)
        self.assertGreater(found, 20)
        self.assertEqual(blocking, [])

    def test_heavy_handlers_hand_off_to_a_worker_thread(self):
        for name in ("submit_init", "submit_finalize"):
            self.assertTrue(_handed_to_lane(_function(name)), name)
        for name in ("object_put", "register", "auth_login"):
            self.assertTrue(_calls(_function(name), "run_in_threadpool"), name)

    def test_delta_uploads_never_use_the_request_pool(self):
        """A 1.3 GB decode on the shared pool starves every heartbeat queued behind it.

        `UploadLane.run` dispatches to a dedicated ThreadPoolExecutor sized to the disk
        concurrency the coordinator allows, so waiting for an upload slot costs a queue entry
        instead of a held request-pool thread.
        """
        for name in ("submit_delta", "submit_init"):
            self.assertFalse(_calls(_function(name), "run_in_threadpool"), name)
            self.assertTrue(_handed_to_lane(_function(name)), name)
        # submit_finalize's async branch may use the request pool ONLY to dispatch
        # finalizer.start (register + spawn a thread; the delta work runs on
        # that spawned thread, never on the pool thread, and the 202 must not queue
        # behind whole-delta processing on the upload executor). The sync branch —
        # which does the assembling/processing itself — stays on the upload lane.
        _fin = _function("submit_finalize")
        for _call in _calls(_fin, "run_in_threadpool"):
            self.assertEqual(ast.unparse(_call.args[0]), "finalizer.start")
        self.assertEqual(_handed_to_lane(_fin), ["finalizer.finalize"])

    def test_weight_streams_do_not_pin_a_request_thread(self):
        """`iterate_in_threadpool` holds one thread for the whole 1.3 GB response.

        The stream is an async generator that yields through the bulk lane, so the thread is
        released between 8 MB chunks and 100 concurrent downloads cannot exhaust the pool.
        """
        self.assertTrue(_calls(_function("_stream_task_weights"), "_run_bulk"))
        gen = [n for n in ast.walk(_function("_stream_task_weights"))
               if isinstance(n, ast.AsyncFunctionDef)]
        self.assertTrue(gen, "the stream generator must be async")
        self.assertTrue(_calls(gen[0], "_run_bulk"))

    def test_client_key_lookup_takes_no_lock(self):
        # get_client_key runs in the country middleware on the event loop for every request.
        self.assertEqual(_locks_taken(_function("get_client_key")), set())


class PoolMergeTest(unittest.TestCase):
    def test_merge_runs_outside_pool_lock(self):
        pools = PoolState()
        free = []

        def merge(pool_id, survivors):
            def try_lock():
                free.append(pools.lock.acquire(blocking=False))
                if free[-1]: pools.lock.release()
            t = threading.Thread(target=try_lock)       # another thread, because the lock is reentrant
            t.start(); t.join()
            return "merged"

        pool = {"pool_id": "p1", "chunk_idx": 1, "clients": ["a", "b"], "deltas": {"a": "x", "b": "y"}}
        done = completion(pools, aggregation_queue(pools, None), lambda p: [("x", 0.5), ("y", 0.5)], online=False, merger=mock.Mock(merge=merge))
        with mock.patch("crowdgpt_server.pools.completion.any_sparse", return_value=False):
            done.complete(pool)
        self.assertEqual(free, [True])
        self.assertEqual(pools.ready[0]["deltas"], [("merged", 1.0)])



class LoginTest(unittest.TestCase):
    def setUp(self):
        salt = "ab" * 8
        self.saves = []
        self.users = SimpleNamespace(lock=threading.Lock(), save=lambda: self.saves.append(1), db={
            "tokens": {}, "users": {"u1": {
                "uuid": "u1", "username": "Ann", "username_lower": "ann", "salt": salt,
                "password_hash": hash_password("pw123456", salt)}}})
        self.users.add_session = lambda token, uid: self.users.db["tokens"].__setitem__(token, uid)
        p = mock.patch.object(service, "generate_token", lambda: "tok"); p.start(); self.addCleanup(p.stop)

    def test_good_password_issues_token(self):
        out = service.login_user(self.users, {"username": "ann", "password": "pw123456"})
        self.assertEqual(out["token"], "tok")
        self.assertEqual(self.users.db["tokens"], {"tok": "u1"})
        self.assertEqual(self.saves, [1])

    def test_bad_password_rejected_without_save(self):
        with self.assertRaises(HTTPException) as cm:
            service.login_user(self.users, {"username": "ann", "password": "wrong"})
        self.assertEqual(cm.exception.status_code, 401)
        self.assertEqual(self.saves, [])


class RoundStatusTest(unittest.TestCase):
    def test_known_client_does_not_wait_for_shard_lock(self):
        node = _function("get_round_status")
        guarded = [w for w in ast.walk(node) if isinstance(w, ast.If)
                   and any(getattr(i.context_expr, "id", None) == "shard_lock"
                           for b in w.body if isinstance(b, ast.With) for i in b.items)]
        self.assertTrue(guarded, "shard_lock should only be taken inside a 'client not in round' check")


if __name__ == "__main__":
    unittest.main()
