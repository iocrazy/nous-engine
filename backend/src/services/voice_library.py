"""音色库的读写规则(路由与 TTS 节点共用)。"""
from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import undefer

from src.models.voice_library import LibraryVoice, LibraryVoiceClip
from src.services.tts_suite import Reference

MAX_CLIPS_PER_VOICE = 4
MAX_CLIP_BYTES = 10 * 1024 * 1024
MAX_CLIP_SECONDS = 60.0
MAX_CLIP_TEXT = 1000
#: 上传时认的类型(Fish 服务端能解的常见格式)。扩展名 → mime。
CLIP_MIME_BY_EXT = {
    ".wav": "audio/wav", ".mp3": "audio/mpeg", ".flac": "audio/flac", ".ogg": "audio/ogg",
}


class VoiceLibraryError(ValueError):
    """调用方的错(名字、片段不合规)。路由转 422。"""


def clean_name(name: object) -> str:
    cleaned = name.strip() if isinstance(name, str) else ""
    if not cleaned or len(cleaned) > 100:
        raise VoiceLibraryError("音色名要 1–100 个字符")
    if "," in cleaned or "，" in cleaned:
        raise VoiceLibraryError("音色名不能含逗号(对白模式用逗号分隔各角色的音色)")
    return cleaned


def wav_seconds(data: bytes) -> float | None:
    """WAV 的时长;不是 WAV 或读不出来 → None。

    自己读 RIFF 块,不用标准库 `wave`:它只认整数 PCM,而 32 位浮点(格式码 3,音频软件和
    不少 TTS 的默认导出)在它那儿直接报错 —— 模型本身读得了这种文件。
    """
    import struct

    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return None
    byte_rate = None
    pos = 12
    while pos + 8 <= len(data):
        chunk, size = data[pos:pos + 4], struct.unpack_from("<I", data, pos + 4)[0]
        body = pos + 8
        if chunk == b"fmt " and size >= 16 and body + 16 <= len(data):
            byte_rate = struct.unpack_from("<I", data, body + 8)[0]
        elif chunk == b"data":
            if not byte_rate:
                return None
            # 流式写出的文件会把长度留成 0 或 0xFFFFFFFF,以实际剩下的字节为准。
            return min(size or len(data), len(data) - body) / byte_rate
        pos = body + size + (size & 1)
    return None


def check_clip(filename: str, data: bytes, text: object) -> tuple[str, float | None, str]:
    """一段待入库的参考音 → (mime, 秒数或 None, 逐字稿)。不合规抛 VoiceLibraryError。"""
    ext = ("." + filename.rsplit(".", 1)[-1].lower()) if "." in filename else ""
    mime = CLIP_MIME_BY_EXT.get(ext)
    if mime is None:
        raise VoiceLibraryError(f"参考音只收 {sorted(CLIP_MIME_BY_EXT)}")
    if not data:
        raise VoiceLibraryError("参考音是空文件")
    if len(data) > MAX_CLIP_BYTES:
        raise VoiceLibraryError(f"参考音最大 {MAX_CLIP_BYTES // 1024 // 1024} MB")
    transcript = text.strip() if isinstance(text, str) else ""
    if not transcript:
        raise VoiceLibraryError("每段参考音都要有逐字稿(模型靠它对齐音色)")
    if len(transcript) > MAX_CLIP_TEXT:
        raise VoiceLibraryError(f"逐字稿最多 {MAX_CLIP_TEXT} 个字符")
    seconds = wav_seconds(data) if mime == "audio/wav" else None
    if mime == "audio/wav" and seconds is None:
        raise VoiceLibraryError("这个 WAV 文件读不出来")
    if seconds is not None and seconds > MAX_CLIP_SECONDS:
        raise VoiceLibraryError(f"参考音最长 {MAX_CLIP_SECONDS:.0f} 秒,这段 {seconds:.1f} 秒")
    return mime, seconds, transcript


async def load_references(
    session: AsyncSession, names: list[str],
) -> dict[str, list[Reference]]:
    """音色名 → 参考片段(按入库先后)。库里没有的名字不出现在结果里。"""
    wanted = sorted({n for n in names if n})
    if not wanted:
        return {}
    voices = (await session.execute(
        select(LibraryVoice).where(LibraryVoice.name.in_(wanted)))).scalars().all()
    out: dict[str, list[Reference]] = {v.name: [] for v in voices}
    by_id = {v.id: v.name for v in voices}
    if by_id:
        clips = (await session.execute(
            select(LibraryVoiceClip).options(undefer(LibraryVoiceClip.audio))
            .where(LibraryVoiceClip.voice_id.in_(by_id))
            .order_by(LibraryVoiceClip.id))).scalars().all()
        for clip in clips:
            out[by_id[clip.voice_id]].append(Reference(audio=bytes(clip.audio), text=clip.text))
    return out
