"""Decides which of a pool's deltas are kept: by replaying each one on held-out data, or by comparing them with each other."""
import logging
import os
from typing import Any, Dict, List

from crowdgpt_server.crosschecks.geometric import GeometricCheck
from crowdgpt_server.krum_stream import open_delta
from crowdgpt_server.public_log import PublicLog
from crowdgpt_server.solo_check import DEFAULT_FLOOR, gate_state, select_by_objective, summarise

log = logging.getLogger(__name__)


class CrossCheckGate:
    def __init__(self, geometric: GeometricCheck, *, publog: PublicLog, fallback: str):
        self.geometric = geometric
        self.publog = publog
        self.fallback = fallback            # without a replay evaluator: "legacy" compares geometry, "accept" keeps all
        self.replay: Dict[str, Any] = {"evaluate": None, "base_loss": None, "margin": None,
                                       "base_windows": None, "bf16_band": 0.0}
        self.last: Dict[str, Any] = {}      # the last pool's verdicts, for the round record

    def _mode(self) -> str:
        return (os.environ.get("CROWDGPT_CROSS_CHECK", "objective") or "objective").strip().lower()

    def path(self) -> str:
        """The gate ``check`` runs for the next pool: "legacy" or "objective"."""
        if self._mode() == "legacy":
            return "legacy"
        if self.replay.get("evaluate") is None and self.fallback == "legacy":
            return "legacy"
        return "objective"

    def state(self) -> dict:
        """What the objective gate can prove right now (see ``solo_check.gate_state``), plus
        ``crossCheck``: the gate the next pool actually goes through."""
        path = self.path()
        state = gate_state(evaluate=self.replay.get("evaluate"),
                           base_windows=self.replay.get("base_windows"),
                           bf16_band=self.replay.get("bf16_band", 0.0),
                           fallback="legacy" if path == "legacy" else "accept")
        state["crossCheck"] = path
        return state

    def _announce(self) -> dict:
        """Log the gate's capability loudly enough that it cannot be missed.

        A gate with no evaluator accepts every delta, so a misconfigured production
        server looks exactly like a healthy one from the outside — the round fills
        with "accepted" and nobody learns that nothing was measured. This runs at
        configuration time and again every round.
        """
        state = self.state()
        level = state["level"]
        if level == "unmeasured" and state.get("fallback") == "legacy":
            log.warning(f"⚠️ OBJECTIVE GATE UNMEASURED — {state['warning']}")
        elif level == "unmeasured":
            log.error("🚨 OBJECTIVE GATE UNMEASURED — no replay evaluator is registered, so "
                      "every delta in every round is ACCEPTED without being measured. "
                      "Call set_replay_evaluator(evaluate, base_windows=[...], bf16_band=...) "
                      "before running a production round.")
        elif level == "degraded":
            log.warning(f"⚠️ OBJECTIVE GATE DEGRADED — {state['warning']}")
        else:
            log.info(f"✅ Objective gate: paired on {state['windows']} windows, "
                     f"bf16 band {state['bf16Band']:.2e}")
        try:
            self.publog.event("objective_gate", level=level, windows=state["windows"],
                      measured=state["measured"], paired=state["paired"],
                      bf16Band=state["bf16Band"])
        except Exception:
            pass
        return state

    def set_replay_evaluator(self, evaluate=None, *, base_loss=None, margin=None,
                             base_windows=None, bf16_band=0.0):
        """Register the held-out replay used to accept or reject a round's deltas.

        ``evaluate(path)`` applies that delta to the base weights and returns the
        held-out loss; if it returns a **sequence of per-window losses** and
        ``base_windows`` holds the same number of base-weight losses, the gate judges
        with the paired rule (``solo_check.judge_paired``). That is the fix for the
        false positives the author reported from v1: a fixed 1e-4 floor has no
        notion of window noise (measured 3-sigma is exactly 1e-4 at one window,
        2.1e-3 at four, 3.9e-3 at eight), so honest peers were rejected for
        variation that is indistinguishable from a regression.

        ``bf16_band`` is the measured cost of shipping the delta as bf16
        (``solo_check.bf16_band_from_replay``); it widens the margin instead of
        silently deciding the verdict. Left unset, the gate still accepts what it
        cannot measure (``accept_unmeasured``) — a server that cannot replay must not
        reject, which is what made the old distance gate invent false positives.
        """
        self.replay["evaluate"] = evaluate
        self.replay["base_loss"] = base_loss
        self.replay["margin"] = margin
        self.replay["base_windows"] = list(base_windows) if base_windows else None
        self.replay["bf16_band"] = float(bf16_band)
        self._announce()

    def summary(self) -> dict:
        """The last round's per-delta verdicts, advisory for the round record."""
        return dict(self.last)

    def check(self, paths: List[str], model_size: int):
        """Dispatch: objective acceptance, the legacy geometry gate, or the configured fallback.

        ``CROWDGPT_GATE_FALLBACK`` decides what an *unmeasured* round does. "accept" keeps the
        historical behaviour (every delta in, nothing rejected) and only renames the log line;
        "legacy" runs the geometric Krum-style gate instead, which rejects no-op / colluding
        deltas without needing a model. It is a constant in server.py, not an env var: this deployment
        has no shell, so the file is the configuration.
        """
        if self.path() == "legacy":
            if self._mode() != "legacy":
                log.info("🔍 Objective gate has no evaluator → using the geometric gate for this pool")
            return self.geometric.check(paths, model_size)
        return self._replay_check(paths, model_size)

    def _replay_check(self, paths: List[str], model_size: int):
        """Accept deltas unless they measurably raise held-out loss.

        The decision lives in ``solo_check.select_by_objective`` so it can be tested
        without a gate. The old Krum gate judged
        the *geometry* of stochastic deltas, which differs between honest clients
        that trained on different shards or for different token counts; at n=2 it
        discarded both of them on a 10% disagreement. Accepting on the objective
        means the only way to be rejected is to be measured as harmful, and a server
        with no replay evaluator accepts what it cannot measure.
        """
        if not paths:
            self.last = {}
            return [], [], [], []
        evaluate = self.replay["evaluate"]; base_loss = self.replay["base_loss"]
        margin = self.replay["margin"] if self.replay["margin"] is not None else DEFAULT_FLOOR
        kept, weights, rejected, unreadable, verdicts = select_by_objective(
            paths, open_delta=open_delta, model_size=model_size,
            evaluate=evaluate, base_loss=base_loss, margin=margin,
            base_windows=self.replay.get("base_windows"),
            bf16_band=self.replay.get("bf16_band", 0.0))
        summary = summarise(verdicts)
        summary["gate"] = self._announce()
        self.last = summary
        if summary["gate"]["level"] == "unmeasured" and summary["accepted"]:
            log.error(f"🚨 {summary['accepted']} delta(s) ACCEPTED WITHOUT MEASUREMENT this round "
                      f"(gate level '{summary['gate']['level']}'). Any peer can submit any delta.")
        for p in unreadable:
            log.error(f"Cannot open delta {p}")
        if rejected:
            log.warning(f"⚠️ Cross-check: {len(rejected)} delta(s) rejected on a measured "
                        f"held-out regression (max {summary['max_regression']}, margin {margin})")
        if kept:
            if evaluate is None:
                # "PASSED" used to be printed here even though nothing was measured, which made a
                # no-op gate look exactly like a healthy one in the operator's log. Say what happened.
                log.warning(f"⚠️ Cross-check: {summary['accepted']}/{summary['submissions']} kept — "
                            f"UNVERIFIED, no replay evaluator is wired, nothing was measured "
                            f"(CROWDGPT_GATE_FALLBACK={self.fallback})")
            else:
                log.info(f"✅ Cross-check: {summary['accepted']}/{summary['submissions']} accepted by replay"
                         f", margin {margin}")
        return kept, weights, rejected, unreadable
