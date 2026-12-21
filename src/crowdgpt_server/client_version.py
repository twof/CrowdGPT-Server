"""The oldest client version allowed to train. An admin can raise it at runtime."""
import json
import os
import time
from pathlib import Path
from typing import Optional

from fastapi import Request, Response


def version_tuple(v) -> tuple:
    try: return tuple(int(x) for x in str(v).strip().split("-")[0].split(".")[:4])
    except Exception: return ()


class ClientVersionGate:
    def __init__(self, path: Path, env_minimum: str, block_unversioned: bool = True):
        """The minimum is the newer of the one saved in ``path`` and ``env_minimum``; empty means none."""
        self.path = path
        self.block_unversioned = block_unversioned   # refuse clients that send no version at all
        self.minimum = self._load(env_minimum.strip())

    def _load(self, env_v: str) -> str:
        file_v = ""
        try:
            if self.path.exists():
                file_v = str(json.loads(self.path.read_text()).get("min", "")).strip()
        except Exception:
            file_v = ""
        fv = version_tuple(file_v) if file_v else ()
        ev = version_tuple(env_v) if env_v else ()
        if ev and (not fv or ev >= fv):
            return env_v
        return file_v if fv else ""

    def set(self, v: str) -> None:
        self.minimum = v
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"min": v, "set_at": time.time()})); os.replace(tmp, self.path)

    def check(self, request: Request) -> Optional[Response]:
        """The 426 to answer an outdated client with, or None if it may go on."""
        minimum = self.minimum
        if not minimum: return None
        hdr = request.headers.get("X-Client-Version")
        if hdr is None:
            if not self.block_unversioned: return None
            cv = (0,)
        else:
            cv = version_tuple(hdr)
            if not cv: cv = (0,)
        if cv >= version_tuple(minimum): return None
        return Response(content=json.dumps({"status": "update_required", "minVersion": minimum,
                                            "message": f"Client {hdr or 'unknown'} is too old; update to {minimum}+"}).encode(),
                        status_code=426, media_type="application/json", headers={"X-Status": "update"})
