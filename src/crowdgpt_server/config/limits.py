"""Limits on what clients may send and how often, and how the loss of a round is checked."""
import os
from typing import Any, Dict

from crowdgpt_server.evaluation.ratchet import MODES as LOSS_CHECK_MODES

from .env import env_float, env_int

MAX_CHUNK_BYTES = 80 * 1024 * 1024
MAX_DIRECT_BODY_BYTES = 90 * 1024 * 1024
MAX_SUBMIT_HEADER_BYTES = 4 * 1024 * 1024   # a submit header is metadata JSON, never delta bytes
MAX_TOTAL_UPLOAD_BYTES = 3 * 1024 * 1024 * 1024
MAX_DECOMPRESSED_BYTES = 4 * 1024 * 1024 * 1024
MAX_CHUNKS = 512


def upload_ttl_s() -> int:
    """How long an upload may be inactive before it is deleted."""
    return int(os.getenv("CROWDGPT_UPLOAD_TTL_S", "1800"))


def client_limits(*, tokens_per_sample: int, public_url: str) -> Dict[str, Any]:
    settings = {
        "MIN_TRAIN_TIME_S": env_int("CROWDGPT_MIN_TRAIN_TIME_S", 900),
        "MIN_SUBMIT_INTERVAL_S": env_int("CROWDGPT_MIN_SUBMIT_INTERVAL_S", 0),
        "MAX_SUBMISSIONS_PER_CLIENT_ROUND": env_int("CROWDGPT_MAX_SUBMISSIONS_PER_CLIENT_ROUND", 0),
        "MAX_SUBMISSIONS_PER_SUBNET_ROUND": env_int("CROWDGPT_MAX_SUBMISSIONS_PER_SUBNET_ROUND", 500),
        "MAX_LOCAL_STEPS": env_int("CROWDGPT_MAX_LOCAL_STEPS", 200_000),
        "MAX_TOKENS_PER_STEP": env_int("CROWDGPT_MAX_TOKENS_PER_STEP", int(128 * tokens_per_sample * 1.25)),
        "MAX_TOKENS_PER_SEC": env_float("CROWDGPT_MAX_TOKENS_PER_SEC", 1_000_000.0),
        "REQUIRE_TASK_TICKET": os.getenv("CROWDGPT_REQUIRE_TASK_TICKET", "0") == "1",
        "ENGRAM_ROW_NORM_MAX": env_float("CROWDGPT_ENGRAM_ROW_NORM_MAX", 8.0),
        "ENGRAM_FULL_TRUST_WEIGHT": env_float("CROWDGPT_ENGRAM_FULL_TRUST_WEIGHT", 0.2),
        "KRUM_F": env_int("CROWDGPT_KRUM_F", 1),
        # 1.5 GiB holds 2-3 sparse deltas at sparseFrac=0.0625 (~941 MB for a duo). A bigger cohort
        # is compared band by band, which is slower and never skipped.
        "KRUM_RAM_BYTES": env_int("CROWDGPT_KRUM_RAM_BYTES", 1536 * 1024 * 1024),
        "TOKEN_CAP_FACTOR": env_float("CROWDGPT_TOKEN_CAP_FACTOR", 3.0),
        "DUP_REL_DIST": env_float("CROWDGPT_DUP_REL_DIST", 0.02),
        "MIN_FREE_DISK_TASK_BYTES": env_int("CROWDGPT_MIN_FREE_DISK_TASK_BYTES", 10 * 1024**3),
        "MIN_FREE_DISK_UPLOAD_BYTES": env_int("CROWDGPT_MIN_FREE_DISK_UPLOAD_BYTES", 4 * 1024**3),
        "MAX_OPEN_UPLOADS": env_int("CROWDGPT_MAX_OPEN_UPLOADS", 0),   # 0 = no cap, everyone can upload
        # Direct (/fl/submit) uploads one sender may have in flight; its body is stored before the ticket
        # can be read. The client answers 429 by switching to the chunked path. 0 = no cap.
        "DIRECT_UPLOADS_PER_SENDER": env_int("CROWDGPT_DIRECT_UPLOADS_PER_SENDER", 2),
        "MAX_CONCURRENT_UPLOADS": env_int("CROWDGPT_MAX_CONCURRENT_UPLOADS", 6),
        "UPLOAD_SLOT_WAIT_S": env_int("CROWDGPT_UPLOAD_SLOT_WAIT_S", 60),
        # The async finalize runs on a background thread with no proxy in front of it, so it
        # waits for a slot instead of failing fast: the client polls /fl/submit/status until
        # its 900 s deadline (SUBMIT_TRANSIENT_BUDGET_S, client.py `_await_async_finalize`)
        # and treats a stored 503 as a lost round. That budget must also cover assembly
        # (which precedes the wait) and processing after the slot is acquired, so the wait
        # defaults to 480 s, leaving ~420 s of headroom.
        "UPLOAD_SLOT_WAIT_ASYNC_S": env_int("CROWDGPT_UPLOAD_SLOT_WAIT_ASYNC_S", 480),
        "MAX_PENDING_DELTAS": env_int("CROWDGPT_MAX_PENDING_DELTAS", 0),
        "LOSS_CHECK_MODE": os.getenv("CROWDGPT_LOSS_CHECK_MODE", "off").strip().lower(),
        "LOSS_CHECK_URL": os.getenv("CROWDGPT_LOSS_CHECK_URL", "").strip(),
        "LOSS_CHECK_TOKEN": os.getenv("CROWDGPT_LOSS_CHECK_TOKEN", "").strip(),
        "LOSS_TOLERANCE": env_float("CROWDGPT_LOSS_TOLERANCE", 0.0),
        "LOSS_FAIL_OPEN": os.getenv("CROWDGPT_LOSS_FAIL_OPEN", "1") == "1",
        "LOSS_TIMEOUT_S": env_int("CROWDGPT_LOSS_TIMEOUT_S", 1800),
        "PUBLIC_URL": (public_url or "https://server.crowdgpt.net").rstrip("/"),
    }
    if settings["LOSS_CHECK_MODE"] not in LOSS_CHECK_MODES: settings["LOSS_CHECK_MODE"] = "off"
    return settings
