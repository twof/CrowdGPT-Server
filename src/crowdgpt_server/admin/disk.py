"""The admin's disk report."""
from typing import Annotated

from fastapi import APIRouter, Depends, Request

from crowdgpt_server.admin.dependencies import require_admin
from crowdgpt_server.storage.usage import DiskUsage

router = APIRouter(dependencies=[Depends(require_admin)])


async def get_disk_usage(request: Request) -> DiskUsage:
    return request.app.state.disk_usage


@router.get("/api/admin/disk")
def admin_disk(usage: Annotated[DiskUsage, Depends(get_disk_usage)]):
    return usage.report()
