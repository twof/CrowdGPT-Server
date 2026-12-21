"""PUT /fl/object: clients upload deltas here when there is no external object storage."""
import uuid

from fastapi import APIRouter, HTTPException, Request
from starlette.concurrency import run_in_threadpool

from crowdgpt_server.uploads.dependencies import Objects

router = APIRouter()


@router.put("/fl/object/{key:path}")
async def object_put(request: Request, uploads: Objects, key: str, exp: int, sha256: str, sig: str):
    """Local reference backend for presigned object PUTs.

    Production deployments point ``CROWDGPT_OBJECT_URL_BASE`` at S3/R2 and this
    route is never used; the orchestrator then sees only the grant metadata.
    """
    if uploads.store is None:
        raise HTTPException(404, "Object store disabled")
    if not uploads.store.verify(key, exp, sha256, sig):
        raise HTTPException(403, {"reason": "bad_or_expired_grant"})
    tmp = uploads.tmp_dir / f"obj_{uuid.uuid4().hex}.part"
    total = 0
    try:
        with open(tmp, "wb") as f:
            async for chunk in request.stream():
                total += len(chunk)
                if total > uploads.max_bytes:
                    raise HTTPException(413, "Object too large")
                f.write(chunk)
        if total == 0: raise HTTPException(400, "Empty object")
        result = await run_in_threadpool(uploads.store.commit_file, key, tmp, expected_sha256=sha256)
        return {"ok": True, **result}
    except ValueError as e:
        raise HTTPException(400, {"reason": str(e)})
    finally:
        try:
            if tmp.exists(): tmp.unlink()
        except OSError: pass
