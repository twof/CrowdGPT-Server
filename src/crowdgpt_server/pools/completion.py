"""What happens when a pool is finished: its deltas are cross-checked, and what passes goes on to the aggregation."""
import logging
import os
import threading
import time
import traceback
from typing import Any, Dict

from crowdgpt_server.aggregation.queue import AggregationQueue
from crowdgpt_server.crosschecks.pools import PoolCrossCheck
from crowdgpt_server.crosschecks.verdicts import PoolVerdicts
from crowdgpt_server.deltas.files import any_sparse, pool_delta_stats
from crowdgpt_server.deltas.merge import DeltaMerger
from crowdgpt_server.krum_stream import open_delta
from crowdgpt_server.pools.state import PoolState
from crowdgpt_server.pools.store import PoolStore
from crowdgpt_server.pools.times import PoolTimes
from crowdgpt_server.public_log import PublicLog

log = logging.getLogger(__name__)

POWER_POOL_ID = "power_solo"        # the deltas of all power users who trained alone share one entry


class PoolCompletion:
    def __init__(self, pools: PoolState, *, cross_checks: PoolCrossCheck, verdicts: PoolVerdicts, merger: DeltaMerger,
                 queue: AggregationQueue, store: PoolStore, times: PoolTimes, publog: PublicLog, online: bool, model_size: int,
                 cross_check: Dict[str, Any], power: Dict[str, Any]):
        self.pools = pools
        self.cross_checks = cross_checks
        self.verdicts = verdicts
        self.merger = merger
        self.queue = queue
        self.store = store
        self.times = times
        self.publog = publog
        self.online = online            # aggregate each pool as it finishes, not all of them when the round ends
        self.model_size = model_size
        self.cross_check = cross_check
        self.power = power

    def spawn(self, pool: dict):
        threading.Thread(target=self.run, args=(pool,), daemon=True).start()

    def run(self, pool: dict):
        self.complete(pool)
        self.times.ended(pool, pool.get("outcome") or "failed")

    def complete(self, pool: dict):
        pool_id = pool["pool_id"]
        out_entry = None
        pool["completing_at"] = time.time()
        survivors = None; failed = False
        try:
            self.store.status(pool, "completing")
            survivors = self.cross_checks.run(pool)
            self.verdicts.publish(pool, survivors)
            # read the A3 metadata before taking the pool lock (it touches the delta headers on disk)
            stats = pool_delta_stats(survivors) if survivors else {"tokens": 0, "optimizerSteps": None}
            power_solo = bool(survivors) and pool.get("power") and len(pool["clients"]) == 1
            online = self.online
            # The merge reads and writes several GB; do it before taking pools.lock so
            # matchmaking, heartbeats and round status are not stalled behind it.
            # Online mode never merges: the aggregation already applies each delta with its
            # own weight, so averaging first is the same arithmetic for a third of the I/O.
            merged = None
            # Sparse pools are never merged: `DeltaMerger` reads each delta densely
            # and would produce a file larger than the blocks it consumes. Keeping them separate
            # is the same arithmetic — `eff = pool_w * weight` over deltas whose weights sum to 1.
            sparse_pool = (bool(survivors) and not online and len(survivors) > 1
                           and any_sparse(survivors, self.model_size))
            if survivors and not power_solo and len(survivors) > 1 and not online and not sparse_pool:
                merged = self.merger.merge(pool_id, survivors)
            with self.pools.lock:
                _sig = pool.get("hardware_sig")
                _pool_bs = (
                    int(_sig[1])
                    if isinstance(_sig, (tuple, list)) and len(_sig) > 1 and _sig[1]
                    else self.cross_check["TARGET_BATCH_SIZE"]
                )
                _pool_weight_step = pool.get("weight_step") if pool.get("weight_step") is not None else pool.get("base_step")
                if power_solo:
                    if online:
                        out_entry = {"pool_id": POWER_POOL_ID, "chunk_idx": pool.get("chunk_idx"),
                                     "deltas": [(p, self.power["SOLO_WEIGHT"]) for p, _w in survivors],
                                     "target_steps": pool.get("target_steps"),
                                     "target_bs": _pool_bs, "weight_step": _pool_weight_step, **stats}
                    else:
                        self._merge_power_solo(pool, survivors)
                elif survivors:
                    if online:
                        out_entry = {"pool_id": pool_id, "chunk_idx": pool["chunk_idx"],
                                     "deltas": survivors,
                                     "target_steps": pool.get("target_steps"),
                                     "target_bs": _pool_bs, "weight_step": _pool_weight_step, **stats}
                    elif len(survivors) > 1:
                        if merged:
                            out_entry = {"pool_id": pool_id, "chunk_idx": pool["chunk_idx"],
                                         "deltas": [(merged, 1.0)],
                                         "target_steps": pool.get("target_steps"),
                                         "target_bs": _pool_bs, **stats}
                            log.info(f"📦 Pool {pool_id}: merged {len(survivors)} deltas into 1 "
                                     f"(tokens={stats['tokens']:,}, optSteps={stats['optimizerSteps'] or 'legacy'})")
                        else:
                            if sparse_pool:
                                log.info(f"📦 Pool {pool_id}: {len(survivors)} sparse blocks kept separate "
                                         f"— same weighted mean as a merge, at "
                                         f"{sum(os.path.getsize(p) for p, _w in survivors) / 2**20:.0f} MB of disk")
                            else:
                                log.warning(f"⚠️ Pool {pool_id}: merge failed, keeping {len(survivors)} deltas")
                            out_entry = {"pool_id": pool_id, "chunk_idx": pool["chunk_idx"],
                                         "deltas": survivors,
                                         "target_steps": pool.get("target_steps"),
                                         "target_bs": _pool_bs, **stats}
                    else:
                        out_entry = {"pool_id": pool_id, "chunk_idx": pool["chunk_idx"],
                                     "deltas": survivors,
                                     "target_steps": pool.get("target_steps"),
                                     "target_bs": _pool_bs, **stats}
                if out_entry is not None:
                    # For the pool lag the aggregation records. Set before queueing: another
                    # pool's thread may apply the entry as soon as pools.lock is released.
                    out_entry["base_step"] = _pool_weight_step
                    out_entry["activated_at"] = pool.get("activated_at")
                if out_entry is not None and online:
                    self.queue.add(out_entry)
                self.pools.by_id.pop(pool_id, None)
                self.store.removed(pool_id)
            if out_entry is not None:
                if online:
                    self.queue.drain()
                else:
                    with self.pools.lock:
                        self.pools.ready.append(out_entry)
        except Exception as e:
            failed = True
            self.publog.event("pool_completion_failed", pool=pool_id, error=str(e)[:180], kind=type(e).__name__)
            log.error(f"❌ Pool {pool_id} completion failed: {e}")
            traceback.print_exc()
            with self.pools.lock: self.pools.by_id.pop(pool_id, None)
            self.store.removed(pool_id)
        pool["outcome"] = ("failed" if failed else "discarded" if not survivors
                           else "complete" if len(pool.get("deltas", {})) >= len(pool.get("clients", [])) else "partial")

    def _merge_power_solo(self, pool: dict, survivors: list):
        entry = next((e for e in self.pools.ready if e.get("pool_id") == POWER_POOL_ID), None)
        if entry is None:
            entry = {"pool_id": POWER_POOL_ID, "chunk_idx": pool.get("chunk_idx"), "deltas": [],
                     "_tokens": {}, "tokens": 0, "optimizerSteps": None}
            self.pools.ready.append(entry)
        for path, _w in survivors:
            try: tok = max(1, int(open_delta(path, self.model_size).tokens))
            except Exception: tok = 1
            entry["_tokens"][path] = tok
        total = sum(entry["_tokens"].values()) or 1
        entry["tokens"] = total
        _stats = pool_delta_stats(survivors)
        if _stats.get("optimizerSteps") is not None:
            entry["optimizerSteps"] = _stats["optimizerSteps"]
        paths_weights = [(p, self.power["SOLO_WEIGHT"] * t / total) for p, t in entry["_tokens"].items()]
        total_w = sum(w for _, w in paths_weights)
        if len(paths_weights) > 1:
            merged = self.merger.merge(POWER_POOL_ID, paths_weights)
            if merged:
                entry["deltas"] = [(merged, total_w)]
                entry["_tokens"] = {merged: total}
                log.info(f"📦 Power solo: merged {len(paths_weights)} deltas into 1")
            else:
                entry["deltas"] = paths_weights
        else:
            entry["deltas"] = paths_weights
