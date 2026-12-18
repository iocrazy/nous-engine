"""`tts_suite` 节点:`nous-tts-all-in-one` 服务的唯一节点(定义见 `services/tts_suite.py`)。

模型有两条加载路径,节点按现状选,**自己不加载引擎里的模型**:

1. 引擎里已经加载(人在模型页上点的)→ 直接调它。
2. 否则,ComfyUI 里装了 Drama 3 的节点 → 把请求交给 ComfyUI(`services/tts_comfy.py`)。那边的显存
   管理决定什么时候加载、什么时候让位,和出图排同一条队。
3. 两边都没有 → 任务失败,错误以 `model_not_ready` 开头。
"""
from __future__ import annotations

import asyncio

from src.models.database import get_session_factory
from src.services import tts_comfy, tts_suite
from src.services.comfy.client import ComfyError, get_comfy_client
from src.services.comfy.object_info import get_node_infos
from src.services.image_output_storage import write_image as _write_media_sync
from src.services.inference.tts_fish import FishSpeechError, wav_info
from src.services.nodes.registry import register
from src.services.voice_library import load_references

#: 引擎直连那条路:并发请求在这里排队,一次只放一条进模型:加载后这张卡只剩 2–6 GiB,不让多条生成叠加显存。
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
            references = tts_suite.collect_references(req, voices)
        except tts_suite.SuiteInputError as e:
            raise we.ExecutionError(str(e)) from e

        manager = we._model_manager
        adapter = manager.get_adapter(req.model) if manager is not None else None
        if adapter is not None and adapter.is_loaded:
            backend = "engine"
            manager.mark_adapter_in_use(adapter)
            try:
                async with _SPEAK_LOCK:
                    audio = await adapter.speak(tts_suite.build_fish_payload(req, voices))
            except FishSpeechError as e:
                raise we.ExecutionError(f"{req.model} 生成失败:{e}") from e
            finally:
                manager.release_adapter(adapter)
        else:
            node_info = None
            if req.model == tts_comfy.MODEL:
                node_info = (await get_node_infos([tts_comfy.NODE_CLASS]))[tts_comfy.NODE_CLASS]
            if node_info is None:
                raise we.ExecutionError(
                    f"model_not_ready: {req.model} 没有加载,ComfyUI 里也没有可用的节点。先在模型页加载它"
                    f"(它和 ComfyUI 共用 GPU 1,加载前确认 ComfyUI 没在渲染),再重试")
            backend = "comfyui"
            try:
                audio = await tts_comfy.speak(
                    get_comfy_client(), req, references, node_info, data.get("_task_id"))
            except ComfyError as e:
                raise we.ExecutionError(f"{req.model} 经 ComfyUI 生成失败:{e}") from e
        try:
            sample_rate, seconds = wav_info(audio)
        except FishSpeechError as e:
            raise we.ExecutionError(f"{req.model} 生成失败:{e}") from e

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
            "backend": backend,
            "mode": req.mode,
            "chars": len(req.text),
        }
