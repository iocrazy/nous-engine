"""音色库。管理面 `/api/v1/voice-library/*`(建音色、传参考音);数据面 `GET /v1/voices`
(调用方用 API key 查有哪些音色可以填进 `nous-tts-all-in-one` 的 `voice` / `voices`)。"""
from __future__ import annotations

from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy import delete, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import undefer

from src.api.deps_admin import require_admin
from src.api.deps_auth import verify_bearer_token_any
from src.models.database import get_async_session
from src.models.voice_library import LibraryVoice, LibraryVoiceClip
from src.services.voice_library import (
    MAX_CLIP_BYTES,
    MAX_CLIPS_PER_VOICE,
    VoiceLibraryError,
    check_clip,
    clean_name,
)

router = APIRouter(
    prefix="/api/v1/voice-library", tags=["voice-library"], dependencies=[Depends(require_admin)])
public_router = APIRouter(tags=["voice-library"])


class VoiceBody(BaseModel):
    name: str
    description: str = Field(default="", max_length=500)
    tags: list[str] = Field(default_factory=list, max_length=20)


class VoicePatch(BaseModel):
    name: str | None = None
    description: str | None = Field(default=None, max_length=500)
    tags: list[str] | None = Field(default=None, max_length=20)


def _clip_out(clip: LibraryVoiceClip) -> dict:
    return {"id": str(clip.id), "text": clip.text, "mime": clip.mime,
            "size_bytes": clip.size_bytes, "seconds": clip.seconds}


async def _voices_out(session: AsyncSession, voices: list[LibraryVoice]) -> list[dict]:
    clips: dict[int, list[dict]] = {v.id: [] for v in voices}
    if clips:
        rows = (await session.execute(
            select(LibraryVoiceClip).where(LibraryVoiceClip.voice_id.in_(clips))
            .order_by(LibraryVoiceClip.id))).scalars().all()
        for clip in rows:
            clips[clip.voice_id].append(_clip_out(clip))
    return [{"id": str(v.id), "name": v.name, "description": v.description,
             "tags": list(v.tags or []), "clips": clips[v.id],
             "created_at": v.created_at.isoformat() if v.created_at else None}
            for v in voices]


async def _get_voice(session: AsyncSession, voice_id: int) -> LibraryVoice:
    voice = await session.get(LibraryVoice, voice_id)
    if voice is None:
        raise HTTPException(404, detail="音色不存在")
    return voice


def _name_or_422(name: str) -> str:
    try:
        return clean_name(name)
    except VoiceLibraryError as e:
        raise HTTPException(422, detail=str(e)) from e


async def _commit_or_409(session: AsyncSession, name: str) -> None:
    try:
        await session.commit()
    except IntegrityError:
        await session.rollback()
        raise HTTPException(409, detail=f"已经有叫「{name}」的音色")


@router.get("")
async def list_voices(session: AsyncSession = Depends(get_async_session)):
    voices = (await session.execute(
        select(LibraryVoice).order_by(LibraryVoice.name))).scalars().all()
    return await _voices_out(session, list(voices))


@router.post("", status_code=201)
async def create_voice(body: VoiceBody, session: AsyncSession = Depends(get_async_session)):
    voice = LibraryVoice(name=_name_or_422(body.name), description=body.description,
                         tags=body.tags)
    session.add(voice)
    await _commit_or_409(session, voice.name)
    await session.refresh(voice)
    return (await _voices_out(session, [voice]))[0]


@router.patch("/{voice_id}")
async def update_voice(
    voice_id: int, body: VoicePatch, session: AsyncSession = Depends(get_async_session),
):
    voice = await _get_voice(session, voice_id)
    if body.name is not None:
        voice.name = _name_or_422(body.name)
    if body.description is not None:
        voice.description = body.description
    if body.tags is not None:
        voice.tags = body.tags
    await _commit_or_409(session, voice.name)
    await session.refresh(voice)
    return (await _voices_out(session, [voice]))[0]


@router.delete("/{voice_id}", status_code=204)
async def delete_voice(voice_id: int, session: AsyncSession = Depends(get_async_session)):
    voice = await _get_voice(session, voice_id)
    # 显式删片段:不依赖外键级联(旧库的表可能是没有级联的 create_all 版本)。
    await session.execute(
        delete(LibraryVoiceClip).where(LibraryVoiceClip.voice_id == voice.id))
    await session.delete(voice)
    await session.commit()


@router.post("/{voice_id}/clips", status_code=201)
async def add_clip(
    voice_id: int,
    file: UploadFile = File(...),
    text: str = Form(...),
    session: AsyncSession = Depends(get_async_session),
):
    voice = await _get_voice(session, voice_id)
    count = (await session.execute(
        select(func.count()).select_from(LibraryVoiceClip)
        .where(LibraryVoiceClip.voice_id == voice.id))).scalar_one()
    if count >= MAX_CLIPS_PER_VOICE:
        raise HTTPException(422, detail=f"一个音色最多 {MAX_CLIPS_PER_VOICE} 段参考音")
    data = await file.read(MAX_CLIP_BYTES + 1)
    try:
        mime, seconds, transcript = check_clip(file.filename or "", data, text)
    except VoiceLibraryError as e:
        raise HTTPException(422, detail=str(e)) from e
    clip = LibraryVoiceClip(voice_id=voice.id, text=transcript, mime=mime,
                            size_bytes=len(data), seconds=seconds, audio=data)
    session.add(clip)
    await session.commit()
    return _clip_out(clip)


async def _get_clip(
    session: AsyncSession, voice_id: int, clip_id: int, *, with_audio: bool = False,
) -> LibraryVoiceClip:
    stmt = select(LibraryVoiceClip).where(
        LibraryVoiceClip.id == clip_id, LibraryVoiceClip.voice_id == voice_id)
    if with_audio:
        stmt = stmt.options(undefer(LibraryVoiceClip.audio))
    clip = (await session.execute(stmt)).scalar_one_or_none()
    if clip is None:
        raise HTTPException(404, detail="参考音不存在")
    return clip


@router.get("/{voice_id}/clips/{clip_id}/audio")
async def clip_audio(
    voice_id: int, clip_id: int, session: AsyncSession = Depends(get_async_session),
):
    clip = await _get_clip(session, voice_id, clip_id, with_audio=True)
    return Response(content=bytes(clip.audio), media_type=clip.mime,
                    headers={"Cache-Control": "private, max-age=3600"})


@router.delete("/{voice_id}/clips/{clip_id}", status_code=204)
async def delete_clip(
    voice_id: int, clip_id: int, session: AsyncSession = Depends(get_async_session),
):
    await session.delete(await _get_clip(session, voice_id, clip_id))
    await session.commit()


@public_router.get("/v1/voices")
async def public_voices(
    _auth=Depends(verify_bearer_token_any),
    session: AsyncSession = Depends(get_async_session),
):
    """只给名字、说明和片段数:参考音本身不出数据面。没有片段的音色不列(填了也用不了)。"""
    voices = (await session.execute(
        select(LibraryVoice).order_by(LibraryVoice.name))).scalars().all()
    out = []
    for item in await _voices_out(session, list(voices)):
        if item["clips"]:
            out.append({"name": item["name"], "description": item["description"],
                        "tags": item["tags"], "clips": len(item["clips"])})
    return {"object": "list", "data": out}
