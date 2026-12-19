"""Audio nodes: ref audio + TTS engine.

TTSEngineNode calls the v2 InferenceAdapter (TTSEngine subclass) via
adapter.infer(AudioRequest). adapter.infer wraps the per-engine sync
synthesize() in asyncio.to_thread and returns a unified InferenceResult.
"""

from __future__ import annotations

import base64
import logging
import uuid

from src.services.inference.base import AudioRequest
from src.errors import GpuBusyError
from src.services.nodes.registry import register

logger = logging.getLogger(__name__)


@register("ref_audio")
class RefAudioNode:
    async def invoke(self, data: dict, inputs: dict) -> dict:
        return {
            "audio_path": data.get("path", ""),
            "audio": data.get("audio_data", ""),  # base64 data URL for LLM audio input
            "ref_text": data.get("ref_text", ""),
        }


@register("tts_engine")
class TTSEngineNode:
    async def invoke(self, data: dict, inputs: dict) -> dict:
        from src.services import workflow_executor as we

        text = inputs.get("text", "")
        if not text:
            raise we.ExecutionError("TTS 节点缺少文本输入")

        engine_name = data.get("engine", "cosyvoice2")

        if we._model_manager is None:
            raise we.ExecutionError("ModelManager 未初始化")

        manager = we._model_manager
        try:
            adapter = await manager.get_loaded_adapter(engine_name)
        except GpuBusyError as e:
            # 任务错误会经 /v1/predictions 交给 API key 调用方:只报是哪一类,完整原因进日志。
            logger.warning("TTS 节点加载 %r 时卡忙:%s", engine_name, e)
            from src.services.gpu_yield import public_busy_message  # noqa: PLC0415

            raise we.ExecutionError(public_busy_message(e.kind)) from e

        req = AudioRequest(
            request_id=str(uuid.uuid4()),
            text=text,
            voice=data.get("voice", "default"),
            speed=float(data.get("speed", 1.0)),
            sample_rate=int(data.get("sample_rate", 24000)),
        )
        # 推理期间标记在用:unload / 让位(GPU 1)跳过它;finally 兜成功、异常、取消。
        manager.mark_adapter_in_use(adapter)
        try:
            result = await adapter.infer(req)
        finally:
            manager.release_adapter(adapter)
        meta = result.metadata
        return {
            "audio": base64.b64encode(result.data).decode(),
            "sample_rate": meta.get("sample_rate"),
            "duration_seconds": meta.get("duration_seconds"),
            "format": meta.get("format"),
        }
