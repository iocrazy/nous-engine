import asyncio
import logging

import httpx
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from src.api.deps_admin import require_admin
from src.api.response_cache import invalidate
from src.services.inference.runtime_install import INSTALLERS

router = APIRouter(prefix="/api/v1/runtimes", dependencies=[Depends(require_admin)])
logger = logging.getLogger(__name__)
_jobs: dict[str, dict[str, str | None]] = {}
_tasks: set[asyncio.Task] = set()


class InstallBody(BaseModel):
    version: str = Field(max_length=32, pattern=r"^v[0-9]+\.[0-9]+\.[0-9]+$")


@router.get("")
def runtime_status():
    return [
        {"id": key, "name": installer.name, "installed_version": installer.installed(),
         "job": _jobs.get(key)}
        for key, installer in INSTALLERS.items()
    ]


@router.get("/{runtime}/latest")
def latest_release(runtime: str):
    installer = INSTALLERS.get(runtime)
    if installer is None:
        raise HTTPException(404, detail="未知运行时")
    try:
        return {"version": installer.release().version}
    except (httpx.HTTPError, RuntimeError, ValueError, KeyError) as exc:
        raise HTTPException(502, detail=f"无法查询发行版本：{exc}") from exc


@router.post("/{runtime}/install", status_code=202)
async def install_runtime(runtime: str, body: InstallBody):
    if runtime not in INSTALLERS:
        raise HTTPException(404, detail="未知运行时")
    if (_jobs.get(runtime) or {}).get("status") == "installing":
        raise HTTPException(409, detail="正在安装运行时")
    _jobs[runtime] = {"status": "installing", "version": body.version, "detail": None}
    task = asyncio.create_task(_install(runtime, body.version))
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)
    return _jobs[runtime]


async def _install(runtime: str, version: str) -> None:
    installer = INSTALLERS[runtime]
    try:
        release = await asyncio.to_thread(installer.release, version)
        await asyncio.to_thread(installer.install, release)
    except Exception as exc:
        logger.exception("Runtime installation failed: %s %s", runtime, version)
        _jobs[runtime] = {"status": "failed", "version": version, "detail": str(exc)[:1200]}
    else:
        _jobs[runtime] = {"status": "installed", "version": version, "detail": None}
        invalidate("engines")
