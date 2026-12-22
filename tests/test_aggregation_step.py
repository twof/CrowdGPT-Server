"""One aggregation: how pools are weighted, what is refused, and what is held while the weights move."""
import json
import struct
import threading
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from crowdgpt_server.aggregation.anchor import Anchor
from crowdgpt_server.aggregation.budget import RoundBudget
from crowdgpt_server.aggregation.momentum import OuterMomentum
from crowdgpt_server.aggregation.step import AggregationStep
from crowdgpt_server.aggregation.weighting import (round_ref_steps, server_lr, stale_pool_scale, step_scale,
                                                   verified_tokens)
from crowdgpt_server.model.state import ModelState
from crowdgpt_server.pools.lag import PoolLag

SIZE = 8


# ---- weighting ---------------------------------------------------------------------

def test_the_learning_rate_decays_to_its_floor():
    config = {"SERVER_LR": 2.0, "MIN_LR_MULT": 0.1, "LR_DECAY_STEPS": 100}
    assert server_lr(0, config) == pytest.approx(2.0)
    assert server_lr(50, config) == pytest.approx(1.1)
    assert server_lr(100, config) == server_lr(900, config) == pytest.approx(0.2)
    assert server_lr(900, {**config, "LR_DECAY_STEPS": 0}) == 2.0


@pytest.mark.parametrize("weight_step, now, scale", [
    (None, 3100, 1.0), (3100, 3100, 1.0), (3105, 3100, 1.0), ("x", 3100, 1.0),
    (3068, 3100, 0.5), (3036, 3100, 1 / 3), (3004, 3100, 0.25)])
def test_a_stale_pool_counts_for_less(weight_step, now, scale):
    assert stale_pool_scale(weight_step, now, 32.0) == pytest.approx(scale)
    assert stale_pool_scale(weight_step, now, 0.0) == 1.0


@pytest.mark.parametrize("local, accum, steps", [(500, 32, 16), (2000, 32, 63), (500, 8, 63), (500, None, 16),
                                                 (0, 32, 0), (None, 32, 0), ("x", 32, 0), (500, "x", 16)])
def test_steps_in_a_round(local, accum, steps):
    assert round_ref_steps(local, {"TARGET_ACCUM_STEPS": accum}) == steps


@pytest.mark.parametrize("n_ref, md, scale", [(16, {"optimizerSteps": 8}, 2.0), (16, {"optimizerSteps": 1}, 2.0),
                                              (16, {"optimizerSteps": 99}, 0.5), (16, {}, 1.0), (0, {"optimizerSteps": 1}, 1.0)])
def test_the_step_scale_is_clamped(n_ref, md, scale):
    assert step_scale(n_ref, md) == scale


@pytest.mark.parametrize("tokens, steps, bs, peers, counted", [
    (200_000_000, 500, 2, 2, 2_048_000),    # inflated: bounded by the assigned work
    (4_096_000, 500, 2, 2, 2_048_000),      # two peers did the same tokens
    (2_048_000, 500, 2, 2, 1_024_000),      # stopped halfway
    (16_384_000, 1000, 8, 1, 16_384_000),
    (0, 500, 2, 1, 0),                      # nothing reported is not credited
    (99_000_000, None, None, 1, 2_048_000)])
def test_reported_tokens_are_bounded_by_the_assigned_work(tokens, steps, bs, peers, counted):
    pool = {"tokens": tokens, "target_steps": steps, "target_bs": bs, "deltas": [("d", 1.0)] * peers}
    assert verified_tokens(pool, cross_check={"TARGET_BATCH_SIZE": 2, "TARGET_LOCAL_STEPS": 500}, max_seq_len=2048) == counted


# ---- the step ----------------------------------------------------------------------

class Lock:
    """A re-entrant lock that knows whether it is held."""

    def __init__(self):
        self.lock, self.depth = threading.RLock(), 0

    def acquire(self): self.lock.acquire(); self.depth += 1
    def release(self): self.depth -= 1; self.lock.release()
    def __enter__(self): self.acquire()
    def __exit__(self, *exc): self.release()


class Rig:
    def __init__(self, tmp_path, *, momentum=0.0, **overrides):
        self.tmp, self.events, self.held = tmp_path, [], {}
        self.weights_lock, self.shard_lock = Lock(), Lock()
        self.model = ModelState(weights=torch.ones(SIZE), engram_weights=None, step=5)
        self.average = mock.Mock(update=mock.Mock(side_effect=self._note("average")))
        self.checkpoints = mock.Mock(saved_step=None, save_state=mock.Mock(side_effect=self._note("state")),
                                     save_step=mock.Mock(side_effect=self._note("checkpoint")))
        self.snapshots = mock.Mock(release=mock.Mock(side_effect=self._note("release")))
        cross_check = {"TARGET_LOCAL_STEPS": 500, "TARGET_ACCUM_STEPS": 32, "TARGET_BATCH_SIZE": 2}
        config = {"dim": 2, "maxSeqLen": 2048, "vocabSize": 1}
        self.momentum = OuterMomentum(tmp_path / "momentum.f32", model_size=SIZE, config=config, default=momentum, wte_default=momentum,
                                      cross_check=cross_check, step_tokens=1000, mem_guard=lambda *a: True,
                                      free_disk=lambda: 1 << 40, disk_reserve=0, drop_cache=lambda *a: None)
        self.budget = RoundBudget(tmp_path / "round_tokens.json", target=1000)
        self.step = AggregationStep(**{**dict(
            model=self.model, model_size=SIZE, config=config, engram_buckets=4,
            fl_config={"SERVER_LR": 1.0, "MIN_LR_MULT": 1.0, "WEIGHT_DECAY": 0.0, "MAX_DELTA_APPLY_NORM": 1e4, "MAX_WEIGHT_NORM": 1e6},
            cross_check=cross_check, harden={"ENGRAM_ROW_NORM_MAX": 1.0, "ENGRAM_FULL_TRUST_WEIGHT": 0.2, "LOSS_CHECK_MODE": "off"},
            momentum=self.momentum, budget=self.budget, anchor=Anchor(), lag=PoolLag(64), snapshots=self.snapshots,
            checkpoints=self.checkpoints, average=self.average,
            publog=SimpleNamespace(event=lambda name, **kw: self.events.append((name, kw))),
            shard_lock=self.shard_lock, weights_lock=self.weights_lock, stats_lock=threading.Lock(),
            online=True, step_tokens=1000, stale_half_steps=32.0, checkpoint_every=10, evict_below_gb=3.5,
            mem_guard=lambda *a: True, available_gb=lambda: 99.0, trim_heap=lambda: 0.0), **overrides})

    def _note(self, name):
        def record(*_a, **_k): self.held[name] = (self.shard_lock.depth, self.weights_lock.depth)
        return record

    def pool(self, name, value=0.01, *, tokens=1000, norm=None, **extra):
        path = str(self.tmp / f"{name}.bin")
        base = torch.full((SIZE,), value).to(torch.bfloat16)
        header = json.dumps({"tokensProcessed": tokens, "delta_norm": float(base.float().norm()) if norm is None else norm}).encode()
        with open(path, "wb") as f:
            f.write(struct.pack("<I", len(header)) + header + base.view(torch.int16).numpy().tobytes() + struct.pack("<I", 0))
        return {"pool_id": name, "chunk_idx": 0, "deltas": [(path, 1.0)], "tokens": tokens, "target_steps": 500, **extra}

    def event(self, name): return next((kw for ev, kw in self.events if ev == name), None)
    def files(self): return sorted(p.name for p in self.tmp.glob("*.bin"))


def test_a_step_moves_the_weights_and_spends_the_budget(tmp_path):
    rig = Rig(tmp_path)
    rig.step.run([rig.pool("a", tokens=500)])
    assert torch.allclose(rig.model.weights, torch.full((SIZE,), 1.005), atol=1e-4)
    assert rig.model.step == 6 and rig.files() == []
    assert (rig.budget.spent, rig.budget.seen) == (0.5, 500)
    rig.average.update.assert_called_once_with(0.5, 6)
    assert rig.event("aggregation")["stepFraction"] == 0.5


def test_nothing_slow_runs_under_a_lock(tmp_path):
    rig = Rig(tmp_path, checkpoint_every=1)
    with mock.patch("crowdgpt_server.aggregation.step.apply_base_deltas",
                    side_effect=lambda *a, **k: rig._note("weights")() or (1.0, 1.0, 1, 1, [])) as applied:
        rig.step.run([rig.pool("a")])
    assert applied.call_args.kwargs["lock"] is rig.weights_lock     # it takes the lock per band
    assert rig.held == {"weights": (0, 0), "release": (1, 0), "state": (0, 0), "average": (0, 0), "checkpoint": (0, 0)}


def test_the_engram_update_leaves_the_shard_lock_free(tmp_path):
    rig = Rig(tmp_path)
    rig.model.engram_weights = torch.zeros(8)
    with mock.patch("crowdgpt_server.aggregation.step.apply_engram_tails", side_effect=rig._note("engram")):
        rig.step.run([rig.pool("a")])
    assert rig.held["engram"] == (0, 1)


def test_momentum_decays_by_the_size_of_the_step(tmp_path):
    rig = Rig(tmp_path, momentum=0.5)
    rig.step.run([rig.pool("a", tokens=500)])
    event = rig.event("aggregation")
    assert event["outerMomentum"] == 0.5 and event["stepFraction"] == 0.5
    assert event["outerDecay"] == pytest.approx(0.5 ** 0.5, abs=1e-5)


@pytest.mark.parametrize("online, free_gb, evicted", [(True, 99.0, False), (True, 1.0, True), (False, 99.0, True)])
def test_the_momentum_buffer_leaves_memory_only_when_it_is_short(tmp_path, online, free_gb, evicted):
    rig = Rig(tmp_path, momentum=0.5, online=online, available_gb=lambda: free_gb)
    with mock.patch.object(rig.momentum, "evict") as evict:
        rig.step.run([rig.pool("a")])
    assert evict.called is evicted


def test_an_untrusted_delta_is_refused_and_the_rest_applied(tmp_path):
    rig = Rig(tmp_path)
    rig.step.run([rig.pool("lies", norm=99.0), rig.pool("nan", norm=float("nan")), rig.pool("good")])
    event = rig.event("aggregation")
    assert (event["applied"], event["rejected"], rig.model.step) == (1, 2, 6)
    assert rig.files() == []


def test_a_step_without_a_usable_delta_changes_nothing(tmp_path):
    rig = Rig(tmp_path)
    rig.step.run([rig.pool("lies", norm=99.0)])
    assert rig.event("agg_skipped") == {"reason": "all_rejected", "rejected": 1}
    assert rig.model.step == 5 and torch.equal(rig.model.weights, torch.ones(SIZE)) and rig.files() == []


def test_without_memory_the_deltas_are_dropped(tmp_path):
    rig = Rig(tmp_path, mem_guard=lambda *a: False)
    rig.step.run([rig.pool("a")])
    assert rig.event("agg_skipped")["reason"] == "memory"
    assert rig.model.step == 5 and rig.files() == []


def test_a_spent_round_budget_drops_the_deltas(tmp_path):
    rig = Rig(tmp_path, step_tokens=0)
    rig.budget.spent = 1.0
    rig.step.run([rig.pool("a")])
    assert rig.events == [] and rig.model.step == 5 and rig.files() == []


def test_a_step_that_blows_up_the_norm_is_undone(tmp_path):
    rig = Rig(tmp_path, momentum=0.5)
    rig.snapshots.restore.return_value = True
    rig.step.run([rig.pool("a", 5.0)])
    rig.snapshots.restore.assert_called_once_with(5)
    assert rig.event("aggregation_reverted")["step"] == 5 and rig.event("aggregation") is None
    assert rig.model.step == 5 and rig.budget.spent == 0.0 and not rig.momentum.velocity.any() and rig.files() == []


def test_undoing_from_an_older_checkpoint_takes_its_step(tmp_path):
    rig = Rig(tmp_path)
    rig.snapshots.restore.return_value = False
    rig.checkpoints.saved_step = 3
    rig.step.run([rig.pool("a", 5.0)])
    assert rig.model.step == 3


@pytest.mark.parametrize("online, step, saved", [(True, 5, False), (True, 9, True), (False, 5, True)])
def test_how_often_a_checkpoint_is_written(tmp_path, online, step, saved):
    rig = Rig(tmp_path, online=online)
    rig.model.step = step
    rig.step.run([rig.pool("a")])
    assert rig.checkpoints.save_step.called is saved
