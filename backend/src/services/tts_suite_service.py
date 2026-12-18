"""`nous-tts-all-in-one` 这一行服务记录的创建与同步。

契约(快照、入参、出参)的真相源是 `tts_suite.py` 里的代码,库里那份是它的副本:
启动时 `sync_if_present` 把已存在的那行刷成当前代码的版本,免得上线新代码后表单和校验
还是旧的。**启动不会替你创建服务** —— 对外多一个服务是人的决定,走管理接口。
"""
from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import undefer

from src.models.service_instance import ServiceInstance
from src.services import tts_suite
from src.services.workflow_snapshot import _snapshot_hash


async def _find(session: AsyncSession) -> ServiceInstance | None:
    return (await session.execute(
        select(ServiceInstance)
        .options(undefer(ServiceInstance.workflow_snapshot),
                 undefer(ServiceInstance.exposed_inputs),
                 undefer(ServiceInstance.exposed_outputs))
        .where(ServiceInstance.name == tts_suite.SERVICE_NAME))).scalar_one_or_none()


def _apply_contract(svc: ServiceInstance) -> bool:
    """把代码里的契约写到这行上。有变化才动、才涨版本;返回是否变了。"""
    snapshot = tts_suite.snapshot()
    inputs, outputs = tts_suite.exposed_inputs(), tts_suite.exposed_outputs()
    if (svc.workflow_snapshot == snapshot and svc.exposed_inputs == inputs
            and svc.exposed_outputs == outputs):
        return False
    svc.workflow_snapshot = snapshot
    svc.snapshot_hash = _snapshot_hash(snapshot)
    svc.exposed_inputs = inputs
    svc.exposed_outputs = outputs
    svc.version = (svc.version or 0) + 1
    return True


class NameTaken(Exception):
    """这个服务名已经被别的来源(工作流 / 模板 / 模型)的服务占了。"""


async def ensure(session: AsyncSession) -> tuple[ServiceInstance, bool]:
    """没有就建,有就同步契约。返回 (服务, 是否新建)。调用方负责 commit。"""
    svc = await _find(session)
    if svc is None:
        svc = ServiceInstance(
            name=tts_suite.SERVICE_NAME, type="workflow", status="active",
            source_type=tts_suite.SOURCE_TYPE, source_name=tts_suite.SOURCE_NAME,
            # category 用 "app"(与 ComfyUI 模板服务同类):"tts" 在前端和 key 页代表
            # 「走 /v1/audio/speech 的模型服务」,这个服务走 predictions。
            category="app", meter_dim="calls", snapshot_schema_version=1, version=0,
            workflow_snapshot={}, exposed_inputs=[], exposed_outputs=[])
        _apply_contract(svc)
        session.add(svc)
        return svc, True
    if svc.source_type != tts_suite.SOURCE_TYPE:
        raise NameTaken(svc.source_type)
    _apply_contract(svc)
    return svc, False


async def sync_if_present(session: AsyncSession) -> bool:
    """启动时调:服务已存在且是本来源的 → 同步契约并 commit。返回是否改了库。"""
    svc = await _find(session)
    if svc is None or svc.source_type != tts_suite.SOURCE_TYPE:
        return False
    changed = _apply_contract(svc)
    if changed:
        await session.commit()
    return changed
