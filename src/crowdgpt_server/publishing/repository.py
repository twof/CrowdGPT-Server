"""Reads the model's repository on Hugging Face. When it cannot be reached the answer is "unknown", never an error."""
import logging
from typing import Dict, Optional

import requests

log = logging.getLogger(__name__)

WEIGHT_FILES = ["model_bf16.safetensors", "engram_bf16.safetensors"]    # what every published commit must have


class HubRepository:
    def __init__(self, repo_id: str, *, enabled: bool):
        self.repo_id = repo_id
        self.enabled = enabled

    def url(self, revision: str, filename: str) -> str:
        return f"https://huggingface.co/{self.repo_id}/resolve/{revision}/{filename}"

    def latest_revision(self) -> Optional[str]:
        if not self.enabled: return None
        try:
            r = requests.head(self.url("main", "training_state.json"), allow_redirects=False, timeout=15)
            sha = r.headers.get("x-repo-commit")
            if sha and len(sha) >= 12: return sha
            loc = r.headers.get("location", "")
            for part in loc.split("/"):
                if len(part) == 40 and all(c in "0123456789abcdef" for c in part): return part
        except Exception as e: log.warning(f"Could not determine latest HF revision: {e}")
        return None

    def step_at(self, revision: Optional[str]) -> Optional[int]:
        """The model step a commit holds."""
        if not revision: return None
        try:
            r = requests.get(self.url(revision, "training_state.json"), timeout=20, allow_redirects=True)
            if r.ok:
                step = r.json().get("globalStep")
                if step is not None: return int(step)
        except Exception as e: log.warning(f"Could not read HF training_state.json: {e}")
        return None

    def weight_files(self, revision: Optional[str]) -> Dict[str, Dict]:
        """Size, etag and hash of the weight files a commit has. A file that is missing or unreadable is left out."""
        info = {}
        if not revision: return info
        remote_sha = {}
        try:
            r = requests.get(f"https://huggingface.co/api/models/{self.repo_id}/tree/{revision}",
                             params={"recursive": "true"}, timeout=30)
            if r.ok:
                for entry in r.json():
                    if entry.get("path") in WEIGHT_FILES:
                        oid = (entry.get("lfs") or {}).get("oid") or entry.get("oid")
                        if oid and len(oid) == 64: remote_sha[entry["path"]] = oid.lower()
        except Exception as e:
            log.warning(f"Could not read HF LFS hashes: {e}")
        for fn in WEIGHT_FILES:
            try:
                r = requests.head(self.url(revision, fn), timeout=30, allow_redirects=True)
                if r.ok:
                    size = int(r.headers.get("content-length", 0) or 0)
                    if size > 0:
                        info[fn] = {"size": size, "etag": r.headers.get("etag"),
                                    "sha256": remote_sha.get(fn)}
            except Exception as e: log.warning(f"Could not HEAD HF file {fn}: {e}")
        return info
