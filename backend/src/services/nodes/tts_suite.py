"""`tts_suite` 节点:`nous-tts-all-in-one` 服务的唯一节点(定义见 `services/tts_suite.py`)。

**不在请求路径上加载模型**:Drama 3 占 GPU 1 的 43 GiB,和 ComfyUI 基本二选一,什么时候
加载必须是人在模型页上做的决定。没加载就让任务失败并说清楚,不替调用方把 ComfyUI 挤掉。
"""
from __future__ import annotations

import asyncio

from src.models.database import get_session_factory
from src.services import tts_suite
from src.services.image_output_storage import write_image as _write_media_sync
from src.services.inference.tts_fish import FishSpeechError, wav_info
from src.services.nodes.registry import register
from src.services.voice_library import load_references

#: 并发请求在这里排队,一次只放一条进模型:加载后这张卡只剩 2–6 GiB,不让多条生成叠加显存。
#: 进程内的锁,前提是后端单进程(同 ComfyUI 桥的 _SEM)。
_SPEAK_LOCK = asyncio.Lock()
OUTPUT_TTL_SECONDS = 86400


@register(tts_suite.NODE_TYPE)
class TTSSuiteNode:
    async def invoke(self, data: dict, inputs: dict) -> dict:
        from src.services import workflow_executor as we

        try:
            req = tts_suite.parse_request({**data, **inputs})
            async with get_session_factory()() as session:
                voices = await load_references(session, list(req.voice_names))
            payload = tts_suite.build_fish_payload(req, voices)
        except tts_suite.SuiteInputError as e:
            raise we.ExecutionError(str(e)) from e

        manager = we._model_manager
        adapter = manager.get_adapter(req.model) if manager is not None else None
        if adapter is None or not adapter.is_loaded:
            raise we.ExecutionError(
                f"model_not_ready: {req.model} 没有加载。先在模型页加载它"
                f"(它和 ComfyUI 共用 GPU 1,加载前确认 ComfyUI 没在渲染),再重试")

        manager.mark_adapter_in_use(adapter)
        try:
            async with _SPEAK_LOCK:
                audio = await adapter.speak(payload)
            sample_rate, seconds = wav_info(audio)
        except FishSpeechError as e:
            raise we.ExecutionError(f"{req.model} 生成失败:{e}") from e
        finally:
            manager.release_adapter(adapter)

        stored = await asyncio.to_thread(
            _write_media_sync, audio, ext="wav", ttl_seconds=OUTPUT_TTL_SECONDS)
        return {
            "audio_url": stored["url"],
            # `items[].url` 是产物回收(orphan reaper)认引用的形状,少了它 24h 后会被误删。
            "items": [{"url": stored["url"], "kind": "audio"}],
            "duration_seconds": seconds,
            "sample_rate": sample_rate,
            "format": "wav",
            "model": req.model,
            "mode": req.mode,
            "chars": len(req.text),
        }
