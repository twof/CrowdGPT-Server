"""Who is waiting for a pool, and whether two clients are the same person."""
import pytest

from crowdgpt_server.pools import waiting as waiting_module
from crowdgpt_server.pools.actors import actor_ip, has_same_actor
from crowdgpt_server.pools.waiting import WaitingClients


@pytest.fixture
def clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(waiting_module.time, "time", lambda: now[0])
    return now


def test_waiting_is_counted_from_the_first_poll(clock):
    waiting = WaitingClients()
    assert waiting.waited_s("a") == 0.0
    waiting.mark("a", ("CUDA",)); clock[0] += 30
    waiting.mark("a", ("ROCM",)); clock[0] += 30
    assert waiting.waited_s("a") == 60.0
    assert waiting.entries["a"]["hw"] == ("CUDA",)


def test_waiting_ends_with_a_task_or_when_the_client_goes_quiet(clock):
    waiting = WaitingClients()
    for key in ("got a task", "quiet", "still here"): waiting.mark(key, ())
    waiting.clear("got a task"); waiting.clear("never waited")
    waiting.prune({"still here": 1000.0})
    assert list(waiting.entries) == ["still here"]


HARDWARE = {"user:u1:dev:a": {"client_ip": "1.1.1.1"}, "user:u2:dev:a": {"client_ip": "2.2.2.2"}}


def test_ip_comes_from_the_key_or_the_reported_hardware():
    assert actor_ip(HARDWARE, "ip:9.9.9.9") == "9.9.9.9"
    assert actor_ip(HARDWARE, "user:u1:dev:a") == "1.1.1.1"
    assert actor_ip(HARDWARE, "user:gone") == ""


@pytest.mark.parametrize("key, same", [
    ("user:u1:dev:b", True),     # same account, another device
    ("ip:2.2.2.2", True),        # same address as a logged-in member
    ("user:u1:dev:a", False),    # the member itself
    ("user:u3:dev:a", False),
    ("ip:3.3.3.3", False),
])
def test_one_person_cannot_hold_two_seats(key, same):
    members = {"clients": ["user:u1:dev:a"] if key == "user:u1:dev:a" else ["user:u1:dev:a", "user:u2:dev:a"]}
    assert has_same_actor(members, key, HARDWARE) is same
