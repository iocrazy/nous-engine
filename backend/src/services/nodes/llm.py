"""LLM node — InvokableNode (non-stream) + StreamableNode (stream).

Calls the v2 InferenceAdapter directly via ModelManager.get_loaded_adapter:
adapter owns httpx, base_url, max_model_len clamp, and SSE parsing. The node
just builds a TextRequest, awaits infer / iterates infer_stream, and returns
the text + usage shape the executor / frontend expects.
"""

from __future__ import annotations

import logging
import time as _time
import urllib.parse
import uuid
from typing import TYPE_CHECKING, Any

from src.services.inference.base import (
    InferenceAdapter,
    Message,
    StreamEvent,
    TextRequest,
)
from src.errors import GpuBusyError
from src.services.nodes.base import OnTokenFn
from src.services.nodes.registry import register
from src.utils.constants import ALLOWED_LLM_HOSTS

if TYPE_CHECKING:
    from src.services.model_manager import ModelManager

logger = logging.getLogger(__name__)


class _LLMExecutionError(Exception):
    """Internal error raised by LLMNode. WorkflowExecutor wraps these."""


def _validate_llm_url(url: str) -> str:
    """Defense-in-depth: external LLM base_urls (AgentNode) must be localhost.

    The v2 vLLM/SGLang adapters validate their own base_url; this helper
    remains for AgentNode which calls call_llm_with_tools against an
    operator-supplied URL outside the adapter pipeline.
    """
    parsed = urllib.parse.urlparse(url)
    if parsed.hostname and parsed.hostname not in ALLOWED_LLM_HOSTS:
        raise _LLMExecutionError(
            f"LLM base_url 只允许 localhost，收到: {parsed.hostname}"
        )
    return url


def _strip_thinking(text: str) -> str:
    import re
    result = re.sub(r"<think>[\s\S]*?</think>\s*", "", text)
    return result.strip()


def _has_multimodal_input(inputs: dict) -> bool:
    """PR-1d:LLM 节点是否带图像/音频输入 → 视为 vision lane(spec ServiceType=vision)。
    检测 inputs.messages 里 content list 含 image_url / input_audio(用户外部传 messages),
    或 inputs.images / inputs.image / inputs.audio(节点 builder 内部组装路径)。
    """
    messages = inputs.get("messages")
    if isinstance(messages, list):
        for m in messages:
            content = m.get("content") if isinstance(m, dict) else getattr(m, "content", None)
            if isinstance(content, list):
                for part in content:
                    t = part.get("type") if isinstance(part, dict) else None
                    if t in ("image_url", "input_audio", "image"):
                        return True
    images = inputs.get("images") or []
    if images:
        return True
    single = inputs.get("image") or ""
    if single and single.startswith("data:"):
        return True
    audio = inputs.get("audio") or ""
    if audio and audio.startswith("data:"):
        return True
    return False


def _build_messages(data: dict, inputs: dict) -> list[Message]:
    """Build typed Message list from inputs.

    Priority:
    1. inputs['messages'] is a list → coerce each entry to Message.
    2. Build from data['system'] + inputs['prompt'/'text'] + multimodal
       (images/audio).
    """
    supplied = inputs.get("messages")
    if isinstance(supplied, list) and supplied:
        return [Message.model_validate(m) if isinstance(m, dict) else m for m in supplied]

    # prompt 优先级:连入 prompt > 连入 text > 节点静态 data.prompt。
    prompt = inputs.get("prompt") or inputs.get("text") or data.get("prompt") or ""

    # 先探测多模态媒体 —— 纯图/音(无文字)是合法的 caption 用例,不能因缺 prompt 就报错。
    # (#224 把 _get_inputs 改成精确 handle 路由后,只接 image handle 的边不再顺带把
    # 上游值 spread 到 text/prompt;此前正是那个 spread 巧合喂了 prompt 才没报错。)
    images = inputs.get("images") or []
    if not images:
        single = inputs.get("image") or ""
        if single and single.startswith("data:"):
            images = [single]

    audio = inputs.get("audio") or ""
    has_media = bool(images) or (audio and audio.startswith("data:"))

    # 既无文字 prompt 又无媒体才是真的没输入。
    if not prompt and not has_media:
        raise _LLMExecutionError("LLM 节点缺少 prompt 输入")

    msgs: list[Message] = []
    system_msg = data.get("system")
    if system_msg:
        msgs.append(Message(role="system", content=system_msg))

    if has_media:
        content: list[dict[str, Any]] = []
        if prompt:  # 纯 caption(prompt 为空)就只发媒体,不塞空 text part
            content.append({"type": "text", "text": prompt})
        for img in images:
            if img and img.startswith("data:"):
                content.append({"type": "image_url", "image_url": {"url": img}})
        if audio and audio.startswith("data:"):
            content.append(
                {"type": "input_audio", "input_audio": {"data": audio, "format": "wav"}}
            )
        msgs.append(Message(role="user", content=content))
    else:
        msgs.append(Message(role="user", content=prompt))

    return msgs


async def _resolve_adapter(data: dict) -> tuple[InferenceAdapter, ModelManager]:
    """Lazy-load + return the v2 adapter for the node's model_key, with its manager
    (callers mark the adapter in use around inference)."""
    from src.services import workflow_executor as we

    model_key = data.get("model_key") or data.get("model", "")
    if not model_key:
        raise _LLMExecutionError("LLM 节点缺少 model_key")
    manager = we._model_manager
    if manager is None:
        raise _LLMExecutionError("ModelManager 未初始化")
    try:
        return await manager.get_loaded_adapter(model_key), manager
    except GpuBusyError as e:
        # 任务错误会经 /v1/predictions 交给 API key 调用方:只报是哪一类,完整原因进日志。
        logger.warning("LLM 节点加载 %r 时卡忙:%s", model_key, e)
        from src.services.gpu_yield import public_busy_message  # noqa: PLC0415

        raise _LLMExecutionError(public_busy_message(e.kind)) from e


def _build_request(data: dict, inputs: dict, *, stream: bool) -> TextRequest:
    enable_thinking = str(data.get("enable_thinking", "false")).lower() == "true"
    return TextRequest(
        request_id=str(uuid.uuid4()),
        messages=_build_messages(data, inputs),
        model=data.get("model", ""),
        max_tokens=int(data.get("max_tokens") or 2048),  # round5:空串 widget → 默认
        temperature=float(data.get("temperature") or 0.7),
        stream=stream,
        enable_thinking=enable_thinking,
        api_key=data.get("api_key"),
    )


@register("llm")
class LLMNode:
    """LLM node supporting both streaming (Streamable) and non-streaming (Invokable)."""

    async def invoke(self, data: dict, inputs: dict) -> dict:
        adapter, manager = await _resolve_adapter(data)
        req = _build_request(data, inputs, stream=False)
        multimodal = _has_multimodal_input(inputs)

        t0 = _time.monotonic()
        # 推理期间标记在用:unload / 让位(GPU 1)跳过它;finally 兜成功、异常、取消。
        manager.mark_adapter_in_use(adapter)
        try:
            result = await adapter.infer(req)
        finally:
            manager.release_adapter(adapter)
        duration_ms = int((_time.monotonic() - t0) * 1000)

        body = result.metadata.get("raw") or {}
        choices = body.get("choices") or []
        text = choices[0].get("message", {}).get("content", "") if choices else ""
        text = _strip_thinking(text)
        # PR-1d:multimodal=True 让 _detect_vision_meta 把任务归 type=vision(对应前端
        # 紫色橙色 service color + ServiceType=vision)。LLM 节点结构不变,只多一个 flag。
        return {
            "text": text, "usage": body.get("usage"), "duration_ms": duration_ms,
            "multimodal": multimodal,
        }

    async def stream(
        self,
        data: dict,
        inputs: dict,
        on_token: OnTokenFn,
    ) -> dict:
        adapter, manager = await _resolve_adapter(data)
        req = _build_request(data, inputs, stream=True)
        multimodal = _has_multimodal_input(inputs)

        t0 = _time.monotonic()
        full_text = ""
        usage: dict | None = None
        # 整个流(到最后一个事件)都算在用;流出错、被取消也在 finally 里放掉。
        manager.mark_adapter_in_use(adapter)
        try:
            async for ev in adapter.infer_stream(req):
                assert isinstance(ev, StreamEvent)
                if ev.type == "delta":
                    token = ev.payload.get("content", "") or ""
                    if token:
                        if on_token is not None:
                            await on_token(token)
                        full_text += token
                elif ev.type == "done":
                    usage = ev.payload.get("usage")
                elif ev.type == "error":
                    raise _LLMExecutionError(f"LLM stream error: {ev.payload}")
        finally:
            manager.release_adapter(adapter)

        duration_ms = int((_time.monotonic() - t0) * 1000)
        return {
            "text": _strip_thinking(full_text),
            "usage": usage,
            "duration_ms": duration_ms,
            "multimodal": multimodal,
        }
