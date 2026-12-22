"""Aggregator anchoring: an ordinary gradient step on the whole model, every few aggregations.

The one participant that holds the whole model can take a step on the true terminal loss, which is
what a MOSAIC slice can never do (it only ever sees a local surrogate). The step itself is supplied
by the deployment -- only it knows where the data and the optimizer live -- so this holds a
callable, not a training loop. When to anchor is worked out in anchor_step.py.
"""
import logging
import os
from typing import Callable, Optional

from crowdgpt_server.anchor_step import anchor_state, resolve_every, should_anchor

log = logging.getLogger(__name__)


class Anchor:
    def __init__(self):
        self.step: Optional[Callable[[], float]] = None
        self.default_every = 0
        self.rounds = 0                             # steps taken
        self.last_loss: Optional[float] = None

    def register(self, step_fn=None, *, every: int = 0) -> dict:
        """Register the aggregator's full-model step, and how often to take it.

        ``step_fn()`` must take one gradient step of the *whole* model on the true
        terminal loss and return the loss it saw. It is called after the round's deltas
        are merged and the norm sanity check has passed, so the anchored weights are what
        the next round starts from. Anchoring is off by default (``every=0``).
        """
        self.step = step_fn
        self.default_every = resolve_every(every)
        state = self.state()
        if state["level"] == "misconfigured":
            log.error("🚨 ANCHOR MISCONFIGURED — %s", state["warning"])
        elif state["level"] == "ok":
            log.info("⚓ Aggregator anchoring: one full-model step every %d round(s)", state["every"])
        else:
            log.info("Aggregator anchoring disabled (no cadence configured)")
        return state

    def every(self) -> int:
        """Anchor cadence for this round: ``CROWDGPT_ANCHOR_EVERY`` wins over `register`."""
        return resolve_every(os.getenv("CROWDGPT_ANCHOR_EVERY"), default=self.default_every)

    def state(self) -> dict:
        """Machine-readable anchor state, for the round status and the pool log."""
        return anchor_state(every=self.every(), has_step=self.step is not None,
                            rounds=self.rounds, last_loss=self.last_loss)

    def take(self, completed_step: int) -> int:
        """Take the step if it is due. Returns the cadence if it was taken, else 0."""
        every = self.every()
        if self.step is None or not should_anchor(completed_step, every): return 0
        # Measured at 65 M: this is the only change that closes MOSAIC's gap
        # to backprop (5.5854 vs 5.8121-5.8516 without, both at 488 rounds).
        try:
            self.last_loss = float(self.step())
            self.rounds += 1
            return every
        except Exception as exc:                      # a broken deployment hook
            log.error("❌ Anchor step failed at round %d: %s", completed_step, exc)
            return 0
