"""Runs the cross-check on a finished pool: keeps the deltas that pass, flags the outliers and deletes the rest."""
import json
import logging
import os
import struct
import threading
from typing import Callable, Dict, Optional

from crowdgpt_server.auth.dependencies import user_id_from_key
from crowdgpt_server.auth.store import UserStore
from crowdgpt_server.crosschecks.flags import ByzantineFlags
from crowdgpt_server.crosschecks.gate import CrossCheckGate
from crowdgpt_server.deltas.files import stored_norm
from crowdgpt_server.krum_stream import open_delta
from crowdgpt_server.solo_check import check_round_modules, check_round_paradigms

log = logging.getLogger(__name__)


class PoolCrossCheck:
    def __init__(self, gate: CrossCheckGate, *, flags: ByzantineFlags, users: UserStore, model_size: int,
                 mem_guard: Callable[[float, str], bool]):
        self.gate = gate
        self.flags = flags
        self.users = users
        self.model_size = model_size
        self.mem_guard = mem_guard          # whether that many GB are free for this work
        self.lock = threading.Lock()        # one pool at a time
        # SOLO module declarations per client, so a round can be checked as a whole
        # ("every module covered exactly once, one shared split"). Advisory only: a delta
        # is a single flat vector, so the server cannot prove which module a peer trained.
        self.solo_modules: Dict[str, dict] = {}
        # Advisory per-client record of the training rule and DiLoCo inner steps declared
        # in submit_extra; a delta is one flat vector, so the server can only check that
        # the round agrees (solo_check.check_round_paradigms), not verify the claim. That
        # function returns verified=False on purpose: a peer-chosen string is not proof,
        # and the round record carries the caveat so nobody reads agreement as assurance.
        self.paradigms: Dict[str, dict] = {}

    def run(self, pool: dict) -> Optional[list]:
        """MANDATORY cross-check. Pools that can't be verified are DISCARDED."""
        pool_id = pool["pool_id"]
        client_paths = list(pool["deltas"].items())

        if pool.get("power") and len(pool["clients"]) == 1:
            return self._run_power_solo(pool)
        # ── Mandatory: a single delta has no second opinion and is never merged ──
        if len(client_paths) < 2:
            log.error(f"🚫 Pool {pool_id}: {len(client_paths)} delta(s) — a single delta is never "
                      f"merged, DISCARDING")
            for _, p in client_paths:
                try: os.remove(p)
                except Exception: pass
            return None

        paths = [p for _, p in client_paths]

        decls = [self.solo_modules[k] for k, _ in client_paths if k in self.solo_modules]
        if decls:
            modules = check_round_modules(decls)
            self.gate.last["modules"] = modules
            if modules["problems"]:
                log.warning("🧩 Pool %s: SOLO module declarations inconsistent — %s",
                            pool_id, "; ".join(modules["problems"]))
            if modules["missing"]:
                log.info("🧩 Pool %s: modules nobody trained: %s", pool_id, modules["missing"])

        pdecls = [self.paradigms[k] for k, _ in client_paths if k in self.paradigms]
        if pdecls:
            paradigms = check_round_paradigms(pdecls)
            self.gate.last["paradigms"] = paradigms
            if paradigms["problems"]:
                log.warning("🧠 Pool %s: training declarations inconsistent — %s",
                            pool_id, "; ".join(paradigms["problems"]))
            elif len(paradigms["paradigms"]) == 1:
                name = next(iter(paradigms["paradigms"]))
                log.info("🧠 Pool %s: %d peer(s) declared paradigm %s "
                         "(declaration, not verified: the wire is one flat vector)", pool_id, len(pdecls), name)

        with self.lock:
            # A sparse cohort is compared through its index arrays (~150 MB per 13 M entries),
            # not through a 2.6 GB fp32 vector per peer, so it does not need the dense budget.
            # Demanding it anyway makes a small VPS discard every pool it could have measured.
            try:
                _cc_all_sparse = all(
                    getattr(open_delta(p, self.model_size), "base_codec", "dense") == "sparse" for p in paths)
            except Exception:
                _cc_all_sparse = False
            if not self.mem_guard(0.4 if _cc_all_sparse else 0.8, f"pool {pool_id} cross-check"):
                log.error(f"❌ Pool {pool_id}: memory pressure — cross-check MANDATORY, DISCARDING all")
                for p in paths:
                    try: os.remove(p)
                    except Exception: pass
                return None
            kept, weights, flagged, discarded = self.gate.check(paths, self.model_size)

        for fp in flagged:
            self.flags.flag_delta(fp, f"cross-check outlier in pool {pool_id}")
            try: os.remove(fp)
            except Exception: pass
        for dp in discarded:
            try: os.remove(dp)
            except Exception: pass

        # ── Mandatory: need 2+ survivors ──
        if len(kept) < 2:
            log.error(f"❌ Pool {pool_id}: {len(paths)}→{len(kept)} survivors — cross-check FAILED, DISCARDING")
            for kp in kept:
                try: os.remove(kp)
                except Exception: pass
            return None

        for kp in kept:
            try:
                with open(kp, 'rb') as f:
                    ml = struct.unpack('<I', f.read(4))[0]
                    md = json.loads(f.read(ml).decode('utf-8'))
                nk = md.get("nodeKey", "")
                uid = user_id_from_key(nk)
                if uid:
                    with self.users.lock:
                        u = self.users.db["users"].get(uid)
                        if u:
                            u["stats"]["contributions"] = u["stats"].get("contributions", 0) + 1
                            self.users.save()
                    log.info(f"✅ trust credited to {nk} (pool {pool_id})")
            except Exception as e: log.error(f"credit failed for {kp}: {e}")

        log.info(f"✅ Pool {pool_id}: {len(paths)}→{len(kept)} survivor(s), cross-check PASSED")
        return list(zip(kept, weights))

    def _run_power_solo(self, pool: dict) -> Optional[list]:
        """Solo pool of a power user: no cohort to compare with, so only sanity checks."""
        pool_id = pool["pool_id"]
        items = list(pool["deltas"].items())
        survivors = []
        for ck, path in items:
            if stored_norm(path, self.model_size) <= 0:      # 0.0 == unreadable / NaN / Inf
                log.warning(f"🚫 Power solo {ck}: delta unreadable or non-finite — discarded")
                try: os.remove(path)
                except Exception: pass
                continue
            survivors.append((ck, path))
            uid = user_id_from_key(ck)
            if uid:
                with self.users.lock:
                    u = self.users.db["users"].get(uid)
                    if u:
                        u["stats"]["contributions"] = u["stats"].get("contributions", 0) + 1
                        self.users.save()
        if not survivors: return None
        log.info(f"⚡ Pool {pool_id}: power solo delta accepted (no cohort cross-check)")
        return [(p, 1.0) for _, p in survivors]
