"""管理面:创建 / 同步 `nous-tts-all-in-one` 服务(幂等,重复调用只在契约变了时涨版本),以及它现在能走哪条路。"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.deps_admin import require_admin
from src.api.response_cache import invalidate
from src.models.database import get_async_session
from src.services import tts_comfy, tts_suite, tts_suite_service
from src.services.comfy.object_info import get_node_infos

router = APIRouter(prefix="/api/v1/tts-all-in-one", tags=["tts-all-in-one"],
                   dependencies=[Depends(require_admin)])


@router.put("/service")
async def ensure_service(session: AsyncSession = Depends(get_async_session)):
    try:
        svc, created = await tts_suite_service.ensure(session)
        await session.commit()
    except tts_suite_service.NameTaken as e:
        raise HTTPException(
            409, detail=f"服务名 {tts_suite.SERVICE_NAME} 已被一个 {e} 类型的服务占用") from e
    except IntegrityError:
        await session.rollback()
        raise HTTPException(409, detail="另一个请求刚创建了它,重试即可")
    invalidate("services")
    return {"id": str(svc.id), "name": svc.name, "created": created, "version": svc.version,
            "models": {model: list(modes) for model, modes in tts_suite.MODELS.items()}}


@router.get("/backends")
async def backends():
    """引擎里没加载模型时,请求还能不能交给 ComfyUI(那边装了节点且连得上)。给 Playground 显示用。"""
    info = (await get_node_infos([tts_comfy.NODE_CLASS]))[tts_comfy.NODE_CLASS]
    return {"comfyui": {tts_comfy.MODEL: info is not None}}
