"""Which chunks the dataset has, and which one the next pool trains on."""
import json
import logging
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from crowdgpt_server.auth.store import write_json_atomic
from crowdgpt_server.dataset.state import DatasetState

log = logging.getLogger(__name__)


def find_hf_chunks(api: Any, repo_id: str) -> Optional[List[int]]:
    try:
        files = api.list_repo_files(repo_id, repo_type="dataset")
        indices = set()
        for f in files:
            m = re.search(r'(?:^|/)chunk_(\d+)\.bin$', f)
            if m: indices.add(int(m.group(1)))
        if indices: return sorted(indices)
        log.warning(f"⚠️ No chunk_*.bin files in HF dataset {repo_id}")
        return None
    except Exception as e:
        log.warning(f"⚠️ Could not query HF dataset: {e}"); return None


def find_local_chunks(chunks_dir: Path) -> Optional[List[int]]:
    if not chunks_dir.exists(): return None
    indices = []
    for f in chunks_dir.iterdir():
        m = re.match(r'^chunk_(\d+)\.bin$', f.name)
        if m: indices.append(int(m.group(1)))
    return sorted(indices) if indices else None


class ChunkSchedule:
    """Hands out every chunk once per epoch, in shuffled order, and saves its place."""

    def __init__(self, state: DatasetState, *, lock: Any, cache_file: Path, config: Dict[str, Any], fallback_total: int,
                 find_hf: Callable[[], Optional[List[int]]], find_local: Callable[[], Optional[List[int]]]):
        self.state = state
        self.lock = lock                        # guards state; shared with the round state in server.py
        self.cache_file = cache_file
        self.config = config                    # SHUFFLE_CHUNKS
        self.fallback_total = fallback_total    # how many chunks to assume when none can be found; 0 for none
        self.find_hf = find_hf                  # both can be slow: call them without the lock
        self.find_local = find_local

    def save(self):
        try:
            write_json_atomic(self.cache_file, {"datasetInfo": self.state.info, "dataPosition": self.state.position,
                                                "datasetStats": self.state.stats})
        except Exception as e: log.error(f"❌ save_dataset_state: {e}")

    def load(self):
        try:
            if self.cache_file.exists():
                with open(self.cache_file, 'r', encoding='utf-8') as f: state = json.load(f)
                self.state.info.update(state.get("datasetInfo", {}))
                self.state.position.update(state.get("dataPosition", {}))
                self.state.stats.update(state.get("datasetStats", {}))
                log.info(f"📂 dataset state: epoch={self.state.position.get('epoch')} pos={self.state.position.get('permutationPos')} chunk={self.state.position.get('currentChunkIdx')}")
        except Exception as e: log.error(f"❌ load_dataset_state: {e}")

    def reconcile(self, hf_indices=None, local_indices=None, *, pre_fetched: bool = False):
        if not pre_fetched:
            hf_indices = self.find_hf()
            local_indices = self.find_local()
        old_total = int(self.state.info.get("totalChunks", 0) or 0)
        old_indices = list(self.state.info.get("validChunkIndices") or [])
        if hf_indices is not None:
            source, indices = "HF", hf_indices
        elif local_indices is not None:
            source, indices = "local", local_indices
        elif old_indices:
            source, indices = "cached", sorted(set(int(i) for i in old_indices))
            log.warning(f"⚠️ Live chunk discovery unavailable; preserving {len(indices)} cached chunk indices")
        else:
            fallback_total = self.fallback_total
            if fallback_total > 0:
                source = "config"
                indices = list(range(fallback_total))
                log.warning(f"⚠️ Chunk discovery failed; fallback to config range(0..{fallback_total-1})")
            else:
                source = "unavailable"
                indices = []
                log.warning("⚠️ Chunk discovery failed and no cached/local chunks are available; "
                            "refusing to fabricate chunk indices until HF discovery succeeds "
                            "(set CROWDGPT_FALLBACK_CHUNKS to override)")
        self.state.info["validChunkIndices"] = indices
        self.state.info["totalChunks"] = len(indices)
        if not indices:
            self.state.info["initialized"] = False
            self.state.info["lastChecked"] = datetime.now(timezone.utc).isoformat()
            self.save()
            return
        changed = old_total != len(indices) or (bool(old_indices) and old_indices != indices)
        if changed:
            old_perm = list(self.state.position.get("permutation") or [])
            pos = int(self.state.position.get("permutationPos", 0) or 0)
            new_set = set(indices)
            # Growing-dataset merge: if all existing chunks in the active permutation still exist,
            # keep already-consumed progress untouched and splice newly uploaded chunks into the
            # remaining unconsumed tail (shuffled when SHUFFLE_CHUNKS is enabled).
            if old_perm and 0 <= pos < len(old_perm) and all(c in new_set for c in old_perm):
                old_set = set(old_perm)
                added = [c for c in indices if c not in old_set]
                if added:
                    prefix = old_perm[:pos + 1]
                    tail = old_perm[pos + 1:] + added
                    if self.config.get("SHUFFLE_CHUNKS", True):
                        random.shuffle(tail)
                    self.state.position["permutation"] = prefix + tail
                    self.state.position["currentChunkIdx"] = self.state.position["permutation"][pos]
                    log.info(f"📈 Growing dataset reconciled ({source}): {old_total} → {len(indices)} "
                             f"(+{len(added)} new chunks spliced into unconsumed tail; preserved pos={pos})")
            else:
                log.warning(f"🔧 Chunk indices reconciled ({source}): {old_total} → {len(indices)}")
                self.state.position["permutation"] = []; self.state.position["permutationPos"] = 0
                self.state.position["consumed_through_pos"] = -1
                self.state.position["currentChunkIdx"] = indices[0]
        else:
            log.info(f"✅ Chunk indices verified ({source}): count={len(indices)}")
        self.state.info["initialized"] = True
        self.state.info["lastChecked"] = datetime.now(timezone.utc).isoformat()
        self.save()

    def ensure_initialized(self) -> bool:
        """Initialize dataset chunk indices without holding ``self.lock`` during
        HF network or disk discovery."""
        with self.lock:
            if self.state.info["initialized"]:
                return True
        hf_indices = self.find_hf()
        local_indices = self.find_local()
        with self.lock:
            if not self.state.info["initialized"]:
                self.reconcile(
                    hf_indices=hf_indices,
                    local_indices=local_indices,
                    pre_fetched=True,
                )
            return bool(self.state.info["initialized"])

    def refresh_forever(self, interval: int):
        """Periodically poll HF for newly uploaded chunks on growing datasets (v1.7+)
        without restarting or resetting epoch progress.

        Network/disk discovery runs outside ``self.lock`` so ``/fl/task`` and pool
        activation never block while waiting on Hugging Face; the lock is only held
        briefly to apply the discovered list.
        """
        while True:
            time.sleep(max(60, interval))
            try:
                hf_indices = self.find_hf()
                local_indices = self.find_local()
                with self.lock:
                    self.reconcile(hf_indices=hf_indices, local_indices=local_indices, pre_fetched=True)
            except Exception as e:
                log.warning(f"⚠️ Periodic dataset refresh failed: {e}")

    def _new_permutation(self, n: int) -> List[int]:
        valid = self.state.info.get("validChunkIndices") or []
        perm = list(valid) if valid else list(range(n))
        if self.config.get("SHUFFLE_CHUNKS", True): random.shuffle(perm)
        return perm

    def ensure_permutation(self) -> bool:
        valid = self.state.info.get("validChunkIndices") or []
        expected_len = len(valid) if valid else self.state.info.get("totalChunks", 0)
        if expected_len <= 0: return False
        perm = self.state.position.get("permutation") or []
        needs_regen = len(perm) != expected_len
        if not needs_regen and valid:
            valid_set = set(valid)
            needs_regen = any(idx not in valid_set for idx in perm)
        if not needs_regen: return False
        self.state.position["permutation"] = self._new_permutation(expected_len)
        self.state.position["permutationPos"] = 0
        self.state.position["consumed_through_pos"] = -1
        self.state.position["currentChunkIdx"] = self.state.position["permutation"][0]
        log.info(f"🎲 New epoch permutation ({expected_len} chunks) → first chunk {self.state.position['currentChunkIdx']}")
        return True

    def _advance(self):
        if self.ensure_permutation():
            self.state.stats["totalShardsProcessed"] += 1
            self.state.stats["lastUpdate"] = datetime.now(timezone.utc).isoformat()
            return
        total = len(self.state.position.get("permutation", []))
        if total <= 0: return
        self.state.position["permutationPos"] += 1
        if self.state.position["permutationPos"] >= total:
            self.state.position["epoch"] += 1
            self.state.stats["epochsCompleted"] += 1
            self.state.position["permutation"] = self._new_permutation(total)
            self.state.position["permutationPos"] = 0
            self.state.position["consumed_through_pos"] = -1
            log.info(f"🔄 epoch {self.state.position['epoch']} started")
        self.state.position["currentChunkIdx"] = self.state.position["permutation"][self.state.position["permutationPos"]]
        self.state.stats["totalShardsProcessed"] += 1
        self.state.stats["lastUpdate"] = datetime.now(timezone.utc).isoformat()

    def take(self) -> Optional[int]:
        """The chunk for the next pool, or None while the dataset's chunks are not known yet."""
        with self.lock:
            if not self.state.info["initialized"]: return None
            self.ensure_permutation()
            chunk_idx = self.state.position["currentChunkIdx"]
            self._advance()
            self.save()
            return chunk_idx

    def recover(self):
        perm = self.state.position.get("permutation", [])
        if not perm: return
        pos = self.state.position.get("permutationPos", 0)
        consumed = self.state.position.get("consumed_through_pos", -1)
        if consumed < pos: return
        old_pos = pos
        self.state.position["permutationPos"] = pos + 1
        if self.state.position["permutationPos"] >= len(perm):
            self.state.position["epoch"] += 1
            self.state.position["permutation"] = self._new_permutation(len(perm))
            self.state.position["permutationPos"] = 0
            self.state.position["consumed_through_pos"] = -1
        self.state.position["currentChunkIdx"] = self.state.position["permutation"][self.state.position["permutationPos"]]
        log.info(f"🔄 Crash recovery: pos {old_pos} → {self.state.position['permutationPos']}")
        self.save()
