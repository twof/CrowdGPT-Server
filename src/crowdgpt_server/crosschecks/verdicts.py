"""Records what the cross-check decided about a pool, for the orchestrator and the public log."""
import logging
from typing import Any, Dict, Optional

from crowdgpt_server.deltas.files import read_metadata
from crowdgpt_server.model.state import ModelState
from crowdgpt_server.public_log import PublicLog

log = logging.getLogger(__name__)


class PoolVerdicts:
    def __init__(self, orch: Optional[Any], *, publog: PublicLog, round_state: Dict[str, Any], model: ModelState):
        self.orch = orch                    # the Orchestrator, or None without one
        self.publog = publog
        self.round_state = round_state
        self.model = model

    def publish(self, pool: dict, survivors) -> None:
        """Called right after the cross-check, BEFORE the early merge (merged files lose per-client loss)."""
        try:
            self._record(pool, survivors)
            pid = pool["pool_id"]; n_cl = len(pool["clients"]); n_sub = len(pool.get("deltas", {}))
            if not survivors:
                self.publog.event("pool_discarded", pool=pid, clients=n_cl, submitted=n_sub, power_solo=bool(pool.get("power")),
                          rescued=bool(pool.get("rescue")))
                return
            samples = []
            for item in survivors:
                md = read_metadata(item[0]) or {}
                samples.append((md.get("loss"), md.get("tokensProcessed") or md.get("tokens") or 1))
            self.publog.note_pool_losses(self.round_state["current_round"], pid, samples, self.model.step)
            self.publog.event("pool_passed", pool=pid, clients=n_cl, submitted=n_sub, survivors=len(survivors),
                      power_solo=bool(pool.get("power")), rescued=bool(pool.get("rescue")))
        except Exception: pass

    def _record(self, pool: dict, survivors) -> None:
        """Attach the cross-check outcome to each persisted submission."""
        if self.orch is None: return
        try:
            kept_paths = {item[0] for item in (survivors or [])}
            known = {s.delta_path: s for s in self.orch.submission.load_submissions(pool_id=pool["pool_id"])}
            for client_key, path in pool.get("deltas", {}).items():
                sub = known.get(path)
                if sub is None:
                    continue
                if path in kept_paths:
                    self.orch.verification.record(sub.submission_id, "accepted", reason="cross_check_passed",
                                             evidence={"pool": pool["pool_id"], "survivors": len(kept_paths)})
                else:
                    self.orch.verification.record(sub.submission_id, "rejected", reason="cross_check_outlier",
                                             evidence={"pool": pool["pool_id"], "survivors": len(kept_paths)})
        except Exception as e:
            log.warning(f"⚠️ verification persist failed: {e}")
