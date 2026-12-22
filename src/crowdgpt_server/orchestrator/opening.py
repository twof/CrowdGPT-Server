"""Opens the orchestrator when the server starts: database, object store and node identity."""
import logging
import os
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import NamedTuple, Optional

from crowdgpt_server.paths import StatePaths

from .nodes import NodeRegistry, local_node_record
from .objects import LocalObjectStore
from .service import Orchestrator

log = logging.getLogger(__name__)


class OpenedOrchestrator(NamedTuple):
    orchestrator: Optional[Orchestrator] = None   # None: state is kept in memory only
    objects: Optional[LocalObjectStore] = None
    node_id: Optional[str] = None


def _object_secret(path: Path) -> bytes:
    """The key that signs upload URLs, created on first use."""
    if path.exists():
        return path.read_bytes()
    secret = secrets.token_bytes(32)
    path.write_bytes(secret)
    try: os.chmod(path, 0o600)
    except OSError: pass
    return secret


def _register_node(orchestrator: Orchestrator, endpoint: str) -> Optional[str]:
    try:
        record = local_node_record(orchestrator.identity, endpoints=[endpoint], roles=["leader", "witness", "validator"],
                                   software_version="3.2", started_at=datetime.now(timezone.utc).isoformat())
        NodeRegistry(orchestrator.store).register(record)
        log.info(f"🪪 Node identity: {record['node_id']}")
        return record["node_id"]
    except Exception as e:
        log.warning(f"⚠️ node registration failed: {e}")
        return None


def open_orchestrator(paths: StatePaths, *, endpoint: str) -> OpenedOrchestrator:
    """A failure is logged and leaves the server running without the orchestrator."""
    try:
        orchestrator = Orchestrator.open(paths.orchestrator_db, publication_jsonl=paths.data / "public_rounds.jsonl",
                                         identity_path=paths.base / "orchestrator_node_key.pem")
        log.info(f"🗄️ Orchestrator state: {paths.orchestrator_db} (SQLite WAL, schema {orchestrator.store.schema_version()})")
        objects = LocalObjectStore(paths.objects, secret=_object_secret(paths.base / "orchestrator_object_secret"),
                                   url_base=os.getenv("CROWDGPT_OBJECT_URL_BASE", "/fl/object"))
        log.info(f"📦 Object store: {paths.objects} (presigned PUT)")
        return OpenedOrchestrator(orchestrator, objects, _register_node(orchestrator, endpoint))
    except Exception as e:
        log.error(f"❌ Could not open orchestrator state {paths.orchestrator_db}: {e}")
        return OpenedOrchestrator()
