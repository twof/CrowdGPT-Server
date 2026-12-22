"""Which published commit a client should download its weights from, instead of streaming 2 GB from this server."""
import logging
from typing import Optional

from crowdgpt_server.model.publication import PublicationState
from crowdgpt_server.model.snapshots import WeightSnapshots
from crowdgpt_server.model.state import ModelState
from crowdgpt_server.publishing.repository import WEIGHT_FILES, HubRepository

log = logging.getLogger(__name__)


class WeightDownloads:
    def __init__(self, repo: HubRepository, *, published: PublicationState, model: ModelState, snapshots: WeightSnapshots,
                 max_lag: int, keep: int = 8):
        self.repo = repo
        self.published = published
        self.model = model
        self.snapshots = snapshots
        self.max_lag = max_lag      # steps a commit may be behind the weights a client asks for
        self.keep = keep            # commits remembered for pools in flight

    def announce(self, revision: Optional[str], step: int) -> bool:
        """Offer a commit to clients from now on. False if its weight files are not all there."""
        if not revision: return False
        info = self.repo.weight_files(revision)
        if len(info) < len(WEIGHT_FILES):
            log.warning("HF file info incomplete; HF direct downloads disabled"); return False
        pub = self.published
        entry = {"revision": revision, "step": int(step), "files": dict(info)}
        with pub.lock:
            pub.files = info
            pub.recent[:] = [entry] + [r for r in pub.recent if r.get("revision") != revision][:self.keep - 1]
        pub.revision = revision; pub.step = int(step)
        log.info(f"🤗 HF direct weights enabled: revision={revision[:12]} step={pub.step} (ring={len(pub.recent)})")
        return True

    def metadata(self, target_step: Optional[int] = None) -> Optional[dict]:
        """The commit to use for the weights of `target_step` (default: the live ones), or None to stream them."""
        if not self.repo.enabled: return None
        pub = self.published
        ref_step = int(self.model.step if target_step is None else target_step)
        with pub.lock:
            candidates = list(pub.recent)
            if not candidates and pub.revision:
                candidates = [{"revision": pub.revision, "step": int(pub.step), "files": dict(pub.files)}]
        if not candidates:
            return None
        # Pass 1: newest cached immutable HF commit at or before ref_step within max_lag.
        # Fixes the lag < 0 miss where a new HF commit landing invalidated all pools opened right
        # before it and forced Peer 2 to stream 2.0 GB straight from the coordinator.
        for entry in candidates:
            lag = ref_step - int(entry["step"])
            if 0 <= lag <= self.max_lag:
                md = self._describe(entry)
                if md is not None:
                    return md
        # Pass 2: post-restart fallback when a restored pool's base_step slightly predates the only
        # known HF commit and no local snapshot exists for target_step (streaming would serve live
        # weights anyway, so serving the closest HF revision avoids a pointless 2.0 GB stream).
        if target_step is not None and not self.snapshots.holds(target_step):
            closest = min(candidates, key=lambda e: abs(ref_step - int(e["step"])))
            if abs(ref_step - int(closest["step"])) <= self.max_lag:
                return self._describe(closest)
        return None

    def _describe(self, entry: dict) -> Optional[dict]:
        rev = entry.get("revision")
        info = entry.get("files") or {}
        if not rev:
            return None
        files = {}
        for role, fn in (("model", "model_bf16.safetensors"), ("engram", "engram_bf16.safetensors")):
            fi = info.get(fn)
            if not fi or not fi.get("size"):
                return None
            files[role] = {"path": fn, "url": self.repo.url(rev, fn),
                           "size": int(fi["size"]), "dtype": "bf16", "layout": "flat",
                           "tensorKey": "weights", "sha256": fi.get("sha256")}
        return {"source": "huggingface", "repo": self.repo.repo_id, "revision": rev,
                "step": int(entry["step"]), "format": "bf16", "files": files}
