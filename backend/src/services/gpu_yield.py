"""GPU 1 让位(spec 2026-12-18 gpu1-yield):引擎模型与 ComfyUI 在共用的那张卡上互让。

本模块管**加载方向**:`ModelManager.load_model` 落到 ComfyUI 那张卡、而卡上不够时,
`room_for_load` 先拿渲染锁(`comfy_bridge._SEM`)→ 等 ComfyUI 自己的队列空 → 请 ComfyUI
释放 → 还不够就按最久未用卸载这张卡上闲着的引擎模型,然后**拿着渲染锁**让调用方加载,
防止刚腾出的显存被新渲染抢走。腾完仍差超过 `SHORTFALL_TOLERANCE_GB`(剩下的引擎模型都在忙)
→ GpuBusyError(ModelLoadError 的子类;卡忙是暂时的,
ModelManager 不记进 `_load_failures`,下一次调用重新尝试),不加载。

锁的顺序:模型锁(load_model 已拿)→ 渲染锁(这里)→ 全局加载锁(load_model 内部)。
卸别的模型走 `ModelManager.yield_model`,它对模型锁只试一次,不会在这里等出死锁。

不介入(照旧加载):后端之外的 ModelManager(runner 子进程)、模型不落在这张卡、
不知道要多少、量不到显存(nvidia-smi 抽风 / CI)、或本来就够。

**渲染方向**:`make_room_for_render` 由 `comfy_bridge.render_serialized` 在拿着渲染锁、
提交给 ComfyUI 之前调用 —— 引擎模型在这张卡上占得太多(给 ComfyUI 留不出 `comfy_min_gb()`)
时按最久未用卸闲着的。只试锁、不等锁,出错只记 warning,绝不让渲染失败。
"""
from __future__ import annotations

import asyncio
import logging
import os
import time
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, AsyncIterator

import httpx

from src.errors import GpuBusyError
from src.gpu.topology import group_budget_gb
from src.services.comfy.client import ComfyError, get_comfy_client
from src.services.comfy.free import free_and_settle

if TYPE_CHECKING:
    from src.services.model_manager import ModelManager

logger = logging.getLogger(__name__)

# 等 ComfyUI 自己的队列(直接在 ComfyUI 界面提交的任务)清空时的轮询间隔(测试改小)。
QUEUE_POLL_SECONDS = 2.0
# 腾完仍差超过这么多(GiB)就不加载(卡上剩下的引擎模型都在忙);差得更少算量的口径误差,照旧加载。
SHORTFALL_TOLERANCE_GB = 1.0


def comfy_card() -> int | None:
    """和 ComfyUI 共用的那张卡(引擎索引)。`NOUS_COMFY_GPU`,默认 "1";空字符串 = 关闭让位。"""
    raw = os.getenv("NOUS_COMFY_GPU", "1").strip()
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        logger.warning("NOUS_COMFY_GPU=%r 不是卡号,GPU 让位已关闭", raw)
        return None


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning("%s=%r 不是数字,按默认 %s", name, raw, default)
        return default


def wait_seconds() -> float:
    """加载等 ComfyUI 渲染结束的上限(秒),`NOUS_GPU_YIELD_WAIT_SECONDS`,默认 600。"""
    return _env_float("NOUS_GPU_YIELD_WAIT_SECONDS", 600.0)


def comfy_min_gb() -> float:
    """渲染前给 ComfyUI 留的显存(GB),`NOUS_COMFY_MIN_GB`,默认 48。"""
    return _env_float("NOUS_COMFY_MIN_GB", 48.0)


async def _free_gb(card: int) -> float:
    _total, free = await asyncio.to_thread(group_budget_gb, [card])
    return free


def _notify(manager: ModelManager) -> None:
    cb = manager.on_state_change
    if cb is None:
        return
    try:
        cb()
    except Exception:  # noqa: BLE001 — 回调是尽力而为
        logger.exception("on_state_change callback failed")


async def _wait_for_comfy_queue(client, deadline: float, model_id: str, wait: float) -> None:
    """轮询到 ComfyUI 队列空;连不上 / 不在线 / 没报深度都当空。超过截止时间 → GpuBusyError。"""
    while True:
        try:
            health = await client.health()
        except (ComfyError, httpx.HTTPError, ValueError):
            health = {}
        if not health.get("online") or not health.get("queue_depth"):
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise _timeout(model_id, wait)
        await asyncio.sleep(min(QUEUE_POLL_SECONDS, remaining))


def _timeout(model_id: str, wait: float) -> GpuBusyError:
    return GpuBusyError(model_id, f"等 ComfyUI 渲染结束超过 {int(wait)} 秒,没有加载")


@asynccontextmanager
async def room_for_load(
    manager: ModelManager, model_id: str, need_gb: float, cards: list[int]
) -> AsyncIterator[None]:
    """在 ComfyUI 那张卡上为 `model_id`(要 `need_gb`)腾地方;块内(加载期间)一直拿着渲染锁。

    渲染锁在任何退出路径(加载失败、等待超时、被取消)都会释放。腾完仍差超过
    `SHORTFALL_TOLERANCE_GB` → GpuBusyError,点名卡上还在的(正忙的)引擎模型 —— 不去起
    一个必然 OOM 的服务。差得更少、或腾完量不到显存(free 0)照旧放行,由加载本身判定。
    """
    card = comfy_card()
    if (not manager.coordinate_with_comfy or card is None or card not in cards
            or need_gb <= 0):
        yield
        return
    free = await _free_gb(card)
    if free <= 0 or free >= need_gb:  # 量不到 → 不拦;够 → 不动
        yield
        return

    from src.services.nodes import comfy_bridge  # noqa: PLC0415 — 避免服务层导入环

    sem = comfy_bridge._SEM
    wait = wait_seconds()
    deadline = time.monotonic() + wait
    acquired = False
    manager._load_waits[model_id] = time.monotonic()
    _notify(manager)
    logger.info("加载 %r 要 %.1fG,GPU %d 只剩 %.1fG:等 ComfyUI 渲染结束后腾地方",
                model_id, need_gb, card, free)
    try:
        try:
            await asyncio.wait_for(sem.acquire(), timeout=max(0.0, deadline - time.monotonic()))
        except TimeoutError:
            raise _timeout(model_id, wait) from None
        acquired = True

        client = get_comfy_client()
        await _wait_for_comfy_queue(client, deadline, model_id, wait)
        manager._load_waits.pop(model_id, None)
        _notify(manager)

        # 等到的那个渲染可能已经把显存还回来了:重量一次,够了就不请 ComfyUI 释放、不卸模型。
        free = await _free_gb(card)
        if free < need_gb:
            try:
                await free_and_settle(client)
            except (ComfyError, httpx.HTTPError) as exc:
                logger.warning("加载 %r 前请 ComfyUI 释放显存失败,跳过:%s", model_id, exc)
            free = await _free_gb(card)

        if free < need_gb:
            reason = f"为了加载 {model_id} 让出 GPU {card}"
            for mid in await manager.idle_models_on(card):
                if mid == model_id or not await manager.yield_model(mid, reason):
                    continue
                free = await _free_gb(card)
                if free >= need_gb:
                    break
        if 0 < free < need_gb - SHORTFALL_TOLERANCE_GB:
            busy = sorted(mid for mid, entry in manager._models.items()
                          if mid != model_id and card in entry.cards())
            raise GpuBusyError(
                model_id,
                f"GPU {card} 腾完仍只剩 {free:.1f}G(要 {need_gb:.1f}G);"
                f"这张卡上的引擎模型正忙,没有让位:{', '.join(busy) or '无'}")
        if free < need_gb:
            logger.info("为加载 %r 腾完 GPU %d 仍只剩 %.1fG(要 %.1fG),照旧尝试加载",
                        model_id, card, free, need_gb)
        yield
    finally:
        if manager._load_waits.pop(model_id, None) is not None:
            _notify(manager)
        if acquired:
            sem.release()


async def make_room_for_render(manager: ModelManager | None) -> list[str]:
    """ComfyUI 渲染前(`render_serialized` 拿着渲染锁时)让这张卡上闲着的引擎模型让位。

    引擎模型在这张卡上占的超过「总量 − `comfy_min_gb()`」时,按最久未用逐个 `yield_model`,
    每让一个重算一次,够了就停。在处理请求的、锁被占的(可能是加载方向拿着它在等渲染锁)
    一律跳过,不等。返回已让位的 id。

    不介入(返回 []):没有 manager、不是后端主进程、让位已关闭、量不到显存总量。
    **绝不让渲染失败**:任何异常记 warning,返回已让的。
    """
    yielded: list[str] = []
    try:
        card = comfy_card()
        if manager is None or not manager.coordinate_with_comfy or card is None:
            return yielded
        total, _free = await asyncio.to_thread(group_budget_gb, [card])
        if total <= 0:  # 量不到 → 不介入
            return yielded
        limit = total - comfy_min_gb()
        # held_gb 可能对每个 vLLM 模型跑 nvidia-smi → 丢线程池,别卡事件循环。
        held = await asyncio.to_thread(manager.held_gb, card)
        if held <= limit:
            return yielded
        reason = f"为 ComfyUI 渲染让出 GPU {card}"
        for mid in await manager.idle_models_on(card):
            if not await manager.yield_model(mid, reason):
                continue
            yielded.append(mid)
            held = await asyncio.to_thread(manager.held_gb, card)
            if held <= limit:
                break
        if held > limit:
            logger.info("渲染前 GPU %d 上引擎模型仍占 %.1fG(给 ComfyUI 留 %.1fG 需 ≤ %.1fG),"
                        "其余在用或正忙,照旧渲染", card, held, comfy_min_gb(), limit)
    except Exception as exc:  # noqa: BLE001 — 让位是尽力而为,绝不让渲染失败
        logger.warning("渲染前让位失败,照旧渲染(已让位 %s):%s", yielded, exc, exc_info=True)
    return yielded
