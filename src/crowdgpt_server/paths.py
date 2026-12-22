"""Where the server keeps its state.

Checkpoints, users.json, logs, the orchestrator database and the public log live in one directory:
``CROWDGPT_HOME`` when set, otherwise the directory the server is started from (Docker WORKDIR /app,
systemd WorkingDirectory=/opt/crowdgpt). Never beside the source files, which move when the package
is installed.
"""
import os
from dataclasses import dataclass
from pathlib import Path


def home() -> Path:
    value = (os.environ.get("CROWDGPT_HOME") or "").strip()
    return Path(value).expanduser().resolve() if value else Path.cwd()


def resolve_state_dir(base_dir: Path, model_version: str, env_override: str = "", data_root: str = "") -> Path:
    """Isolate non-v1.6 training state under ``runs/<version>`` so flipping CROWDGPT_MODEL_VERSION
    never collides with existing v1.6 checkpoints, momentum, EMA, dataset state, or loss history.
    v1.6 stays on ``base_dir`` unchanged; user accounts (users.json) remain shared on ``base_dir``.
    In Docker (where ``CROWDGPT_DATA_ROOT=/data`` is mounted on a persistent volume), non-v1.6
    runs automatically persist under ``<data_root>/runs/<version>`` unless ``CROWDGPT_STATE_DIR``
    explicitly overrides the directory.
    """
    override = (env_override or "").strip()
    if override:
        return Path(override)
    if model_version == "v1.6":
        return base_dir
    root = (data_root or "").strip()
    if root:
        return Path(root) / "runs" / model_version
    return base_dir / "runs" / model_version


def resolve_orchestrator_db_path(state_dir: Path, model_version: str, env_override: str = "", data_root: str = "") -> Path:
    """Resolve SQLite orchestrator DB path without leaking Docker's v1.6 path into non-v1.6 runs."""
    override = (env_override or "").strip()
    if override:
        return Path(override)
    root = (data_root or "").strip()
    if model_version == "v1.6" and root:
        return Path(root) / "orchestrator_state.sqlite3"
    return state_dir / "orchestrator_state.sqlite3"


def resolve_object_dir(data_dir: Path, model_version: str, env_override: str = "", data_root: str = "") -> Path:
    """Resolve local object store path without leaking Docker's v1.6 path into non-v1.6 runs."""
    override = (env_override or "").strip()
    if override:
        return Path(override)
    root = (data_root or "").strip()
    if model_version == "v1.6" and root:
        return Path(root) / "objects"
    return data_dir / "objects"


@dataclass(frozen=True)
class StatePaths:
    base: Path              # home(): accounts, logs and keys, shared by all model versions
    state: Path             # what belongs to the model version being trained
    orchestrator_db: Path
    objects: Path           # the orchestrator's object store

    @classmethod
    def from_env(cls, model_version: str) -> "StatePaths":
        base = home()
        data_root = (os.getenv("CROWDGPT_DATA_ROOT", "") or "").strip()
        state = resolve_state_dir(base, model_version, os.getenv("CROWDGPT_STATE_DIR", ""), data_root)
        return cls(base, state,
                   orchestrator_db=resolve_orchestrator_db_path(state, model_version, os.getenv("CROWDGPT_ORCHESTRATOR_DB", ""), data_root),
                   objects=resolve_object_dir(state / "data", model_version, os.getenv("CROWDGPT_OBJECT_DIR", ""), data_root))

    @property
    def users_file(self) -> Path: return self.base / "users.json"

    @property
    def checkpoints(self) -> Path: return self.state / "checkpoints"

    @property
    def latest_checkpoint(self) -> Path: return self.checkpoints / "model_latest.bin"

    @property
    def engram_checkpoint(self) -> Path: return self.checkpoints / "engram_latest.bin"

    @property
    def deltas(self) -> Path: return self.checkpoints / "pending_deltas"

    @property
    def data(self) -> Path: return self.state / "data"

    @property
    def dataset_cache(self) -> Path: return self.data / "dataset_info.json"

    @property
    def uploads(self) -> Path: return self.state / "pending_uploads"

    @property
    def work(self) -> Path: return self.state / "work_tmp"       # temporary files

    def create(self) -> None:
        for directory in (self.state, self.checkpoints, self.data, self.deltas, self.uploads, self.work):
            directory.mkdir(parents=True, exist_ok=True)
