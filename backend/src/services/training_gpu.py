"""训练要上卡、卡却被闲着的 ComfyUI 占着时,请它释放显存(spec:GPU 1 双向让位的训练一侧)。

规则同 `gpu_yield`:在跑的绝不打断 —— ComfyUI 队列里有任务就不请,任务继续排队;队列空时才请它
卸模型、释放缓存。训练一跑就是几十分钟到几小时,不拿渲染锁:训练期间照样能出图,ComfyUI 会重新
加载模型和训练共用这张卡(用户 2026-12-19 决定)。
"""
from __future__ import annotations

import logging
import time

import httpx

from src.services import gpu_yield
from src.services.comfy.client import ComfyError, get_comfy_client
from src.services.comfy.free import free_and_settle

logger = logging.getLogger(__name__)

# 一次请求释放之后,这段时间内不再请:卡被别的进程占着时,别每 2 秒冷掉一次 ComfyUI 的缓存。
RETRY_SECONDS = 60.0
_last_asked: float | None = None


async def _card_uuid(card: int) -> str | None:
    from src.services.training_studio import _read_command  # noqa: PLC0415 — 避免导入环

    try:
        return (await _read_command("nvidia-smi", "--id", str(card), "--query-gpu=uuid",
                                    "--format=csv,noheader")).strip()
    except (OSError, ValueError, TimeoutError):
        return None


async def ask_comfy_to_free(gpu_uuid: str) -> bool:
    """训练卡就是 ComfyUI 的卡、ComfyUI 在线且队列空 → 请它释放显存,返回 True(调用方再量一次)。

    其余情况(没开让位、不是同一张卡、ComfyUI 在渲染或连不上、刚请过、请求失败)返回 False,
    任务照旧排队。绝不抛异常。
    """
    global _last_asked
    card = gpu_yield.comfy_card()
    if card is None:
        return False
    if _last_asked is not None and time.monotonic() - _last_asked < RETRY_SECONDS:
        return False
    if await _card_uuid(card) != gpu_uuid:
        return False
    client = get_comfy_client()
    try:
        health = await client.health()
    except (ComfyError, httpx.HTTPError, ValueError):
        return False
    if not health.get("online") or health.get("queue_depth"):
        return False
    _last_asked = time.monotonic()
    try:
        result = await free_and_settle(client)
    except (ComfyError, httpx.HTTPError) as exc:
        logger.warning("训练前请 ComfyUI 释放显存失败,任务继续排队:%s", exc)
        return False
    logger.info("训练前请 ComfyUI 释放了 %.1f GiB 显存", (result.get("freed_bytes") or 0) / 1024**3)
    return True
