"""训练工坊的 AI 反推:经引擎里的一个 model 服务调视觉模型。

`NOUS_TRAINING_CAPTION_MODEL` 是服务名(如 `nous-qwen4-…`),不是上游地址。调用走 chat_invoke 的
共用核心:未加载即报未就绪(不在请求路径上加载)、请求期间对引擎加引用、记用量。放在 src/api/
而非 src/services/:chat_invoke 在 API 层。
"""
from __future__ import annotations

from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.chat_invoke import invoke_chat_nonstream, resolve_chat_endpoint
from src.errors import ModelNotReadyError
from src.models.service_instance import ServiceInstance


# 用量表 llm_usage.agent_id 里的来源标记:反推不带 API Key,靠它在用量页单独成行(见 routes/usage.py)
USAGE_SOURCE = "training-caption"


class CaptionServiceMissing(Exception):
    """配置的服务名不存在,或不是 model 服务。"""


class CaptionModelNotReady(Exception):
    """服务存在,但它的模型当前没加载。"""


class CaptionUpstreamError(Exception):
    """模型返回非 200 或响应形状不对;上游正文不对外。"""


async def caption_service(session: AsyncSession, service_name: str) -> ServiceInstance:
    instance = await session.scalar(select(ServiceInstance).where(ServiceInstance.name == service_name))
    if instance is None or instance.source_type != "model":
        raise CaptionServiceMissing(service_name)
    # 调用方在慢调用前会 rollback 放锁,那会让会话里的行过期;摘出来,已读的字段照常可用
    session.expunge(instance)
    return instance


def caption_messages(images: list[str], question: str) -> list[dict[str, Any]]:
    """content 里按顺序放各图,最后是指令;多图时告诉模型哪张是目标(输入在前、输出在最后)。"""
    content: list[dict[str, Any]] = [{"type": "image_url", "image_url": {"url": url}} for url in images]
    if len(images) > 1:
        question = f"前 {len(images) - 1} 张是输入图,最后一张是输出图。{question}"
    content.append({"type": "text", "text": question})
    return [{"role": "user", "content": content}]


async def caption_with_service(
    session: AsyncSession, model_mgr: Any, instance: ServiceInstance, images: list[str], question: str,
) -> str:
    try:
        endpoint = await resolve_chat_endpoint(
            session, model_mgr=model_mgr, instance=instance, api_key=None, requested_model=instance.name,
        )
    except ModelNotReadyError as exc:
        raise CaptionModelNotReady(instance.name) from exc
    result = await invoke_chat_nonstream(
        model_mgr=model_mgr, endpoint=endpoint, body={"messages": caption_messages(images, question)},
        instance=instance, api_key=None, agent_id=USAGE_SOURCE,
    )
    if result.data is None:
        raise CaptionUpstreamError(result.status_code)
    try:
        content = result.data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise CaptionUpstreamError("bad response") from exc
    if not isinstance(content, str):
        raise CaptionUpstreamError("bad content")
    return content
