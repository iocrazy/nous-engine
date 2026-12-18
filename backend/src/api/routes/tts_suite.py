"""管理面:创建 / 同步 `nous-tts-all-in-one` 服务。幂等,重复调用只在契约变了时涨版本。"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.deps_admin import require_admin
from src.api.response_cache import invalidate
from src.models.database import get_async_session
from src.services import tts_suite, tts_suite_service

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
