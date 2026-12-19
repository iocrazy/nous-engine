"""GPU 1 让位(spec 2026-12-18 gpu1-yield):引擎模型与 ComfyUI 在共用的那张卡上互让。

本模块管**加载方向**:`ModelManager.load_model` 落到 ComfyUI 那张卡时,`room_for_load` 先拿
这张卡的**卡锁**(同卡的加载排队,第二个等第一个加载完再量显存),卡上不够时再拿渲染锁
(`comfy_bridge._SEM`)→ 等 ComfyUI 自己的队列空 → 请 ComfyUI 释放并等读数落定 → 还不够就按
最久未用卸载这张卡上闲着的引擎模型,然后**拿着渲染锁**让调用方加载,防止刚腾出的显存被新渲染
抢走。渲染锁最多拿 `hold_seconds()`,加载卡死也会还给出图(卡锁照旧持有到加载结束)。腾完仍差
超过 `SHORTFALL_TOLERANCE_GB` → GpuBusyError(ModelLoadError 的子类;卡忙是暂时的,
ModelManager 不记进 `_load_failures`,下一次调用重新尝试),不加载。每一步写进
`ModelManager.set_load_phase`,引擎列表据此显示。

锁的顺序:模型锁(load_model 已拿)→ 卡锁 → 渲染锁(这里)→ 全局加载锁(load_model 内部)。
渲染路径不拿卡锁。卸别的模型走 `ModelManager.yield_model`,它对模型锁只试一次,不会在这里等出死锁。

不介入(照旧加载):后端之外的 ModelManager(runner 子进程)、模型不落在这张卡。只拿卡锁、
不腾地方:不知道要多少、量不到显存(nvidia-smi 抽风 / CI)、或本来就够。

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
from typing import TYPE_CHECKING, AsyncIterator, Callable, Collection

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
# 请 ComfyUI 释放后等整卡空闲读数落定:每 SETTLE_POLL_SECONDS 量一次,最多 SETTLE_MAX_SECONDS,
# 连续两次相差小于 SETTLE_DELTA_GB 算落定(测试改小间隔)。
SETTLE_POLL_SECONDS = 1.0
SETTLE_MAX_SECONDS = 10.0
SETTLE_DELTA_GB = 0.5

# 每张卡一把加载串行锁(按卡懒创建;主进程单事件循环)。锁顺序:模型锁 → 卡锁 → 渲染锁 → 全局加载锁。
_card_locks: dict[int, asyncio.Lock] = {}


def public_busy_message(kind: str | None, then: str = "稍后重试") -> str:
    """GpuBusyError 给 API key 调用方看的说法:只说是哪一类,不点名卡上别的模型、不报显存数字
    (完整原因只给管理员与日志)。`kind` 见 GpuBusyError;`then` 是给调用方的下一步。"""
    card = comfy_card()
    gpu = f"GPU {card}" if card is not None else "GPU"
    if kind == "timeout":
        return f"等 {gpu} 上的加载或渲染超时,{then}"
    return f"{gpu} 被其他任务占满,{then}"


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


def hold_seconds() -> float:
    """加载最多拿渲染锁多久(秒),到点仍在加载就先还给出图;`NOUS_GPU_YIELD_HOLD_SECONDS`,
    默认 300,≤ 0 = 不兜底。"""
    return _env_float("NOUS_GPU_YIELD_HOLD_SECONDS", 300.0)


def comfy_min_gb() -> float:
    """渲染前给 ComfyUI 留的显存(GB),`NOUS_COMFY_MIN_GB`,默认 48。"""
    return _env_float("NOUS_COMFY_MIN_GB", 48.0)


def park_seconds() -> float:
    """让位休眠的模型最多睡多久(秒),到点杀进程;`NOUS_GPU_PARK_SECONDS`,默认 1800,
    ≤ 0 = 不休眠(让位一律照旧杀进程)。spec 2026-12-19 wemm-video-sleep-on-yield。"""
    return _env_float("NOUS_GPU_PARK_SECONDS", 1800.0)


def park_min_free_ram_gb() -> float:
    """休眠后整机至少还要剩这么多可用内存(GB);`NOUS_GPU_PARK_MIN_FREE_RAM_GB`,默认 16。
    休眠前按「备份量 + 它」查,休眠期间低于它就从最早休眠的开始杀。"""
    return _env_float("NOUS_GPU_PARK_MIN_FREE_RAM_GB", 16.0)


async def _budget(card: int) -> tuple[float, float]:
    """(总量, 空闲) GB;量不到是 (0, 0)。"""
    return await asyncio.to_thread(group_budget_gb, [card])


async def _free_gb(card: int) -> float:
    _total, free = await _budget(card)
    return free


def _shortfall_reason(manager: ModelManager, model_id: str, card: int,
                      among: Collection[str] | None = None) -> str:
    """腾完仍不够时说明卡上还剩谁:卸了也不还显存的模型(`unload_frees_gpu` 为 False)单独列,
    其余(在处理请求、常驻、被引用……)说成正忙;卡上没有别的引擎模型就说是 ComfyUI 或其它进程。
    给了 `among` 就只列其中的(提前失败时只点名让不了的,闲着、还没卸的不算正忙)。"""
    on_card = [(mid, entry) for mid, entry in list(manager._models.items())
               if mid != model_id and card in entry.cards()
               and (among is None or mid in among)]
    busy = sorted(mid for mid, entry in on_card
                  if getattr(entry.adapter, "unload_frees_gpu", True))
    kept = sorted(mid for mid, entry in on_card
                  if not getattr(entry.adapter, "unload_frees_gpu", True))
    parts = []
    if busy:
        parts.append(f"这张卡上的引擎模型正忙,没有让位:{', '.join(busy)}")
    if kept:
        parts.append(f"不由引擎释放显存的模型:{', '.join(kept)}")
    return ";".join(parts) or "显存被 ComfyUI 或其它进程占着,引擎这边没有可让的模型"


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
    return GpuBusyError(model_id, f"等 ComfyUI 渲染结束超过 {int(wait)} 秒,没有加载", kind="timeout")


def _card_lock(card: int) -> asyncio.Lock:
    """这张卡的加载串行锁(按卡懒创建)。"""
    lock = _card_locks.get(card)
    if lock is None:
        lock = _card_locks[card] = asyncio.Lock()
    return lock


async def _acquire_by(lock: asyncio.Lock | asyncio.Semaphore, deadline: float) -> bool:
    """在截止时间前拿到 `lock`;拿到 True,超时 False。已过截止时间(含 WAIT ≤ 0)时只在锁空闲时拿,
    不因 `wait_for(…, 0)` 在锁空闲时也超时而失败。"""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        if lock.locked():
            return False
        await lock.acquire()  # 空闲:立即拿到,不让出
        return True
    try:
        await asyncio.wait_for(lock.acquire(), timeout=remaining)
    except TimeoutError:
        return False
    return True


async def _settled_free(card: int, need_gb: float, freed_gb: float = 0.0) -> float:
    """ComfyUI 的释放是异步的(free_and_settle 只等它自己的读数):再轮询这张卡的空闲显存,
    直到够了、量不到、等满 SETTLE_MAX_SECONDS,或读数落定。

    `freed_gb` 是 ComfyUI 说它放掉的量。它的 torch 读数先降、整卡读数要晚一两秒才涨
    (2026-12-19 真机:两次读到同一个旧值就当落定,结果把 Drama 3 误判成装不下),所以说放了
    超过 1G 时要先看到整卡读数涨到「释放前 + freed_gb − 1G」才算落定;说没放什么时,
    连续两次相差 < SETTLE_DELTA_GB 就算。"""
    start = free = await _free_gb(card)
    expect = start + freed_gb - 1.0 if freed_gb > 1.0 else None
    waited = 0.0
    while 0 < free < need_gb and waited < SETTLE_MAX_SECONDS:
        if expect is not None and free >= expect:
            break
        await asyncio.sleep(SETTLE_POLL_SECONDS)
        waited += SETTLE_POLL_SECONDS
        prev, free = free, await _free_gb(card)
        if expect is None and abs(free - prev) < SETTLE_DELTA_GB:
            break
    return free


@asynccontextmanager
async def room_for_load(
    manager: ModelManager, model_id: str, need_gb: float, cards: list[int]
) -> AsyncIterator[None]:
    """在 ComfyUI 那张卡上为 `model_id`(要 `need_gb`)排队、腾地方;块内是加载本身。

    落在这张卡上的加载**先拿卡锁**(不论够不够),持有到加载结束 —— 两个加载不会同时量到同一份
    空闲显存。量显存在拿到卡锁之后;不够时再拿渲染锁(等卡锁与等渲染锁共用
    `NOUS_GPU_YIELD_WAIT_SECONDS` 一个截止时间)。渲染锁最多拿 `NOUS_GPU_YIELD_HOLD_SECONDS`,
    加载卡死也会还给出图。

    卡总量减去让不了的引擎模型(不闲着,含 `unload_frees_gpu` 为 False 的)已经放不下 →
    不请 ComfyUI 释放,直接 GpuBusyError。

    两把锁在任何退出路径(加载失败、等待超时、被取消)都会释放。腾完仍差超过
    `SHORTFALL_TOLERANCE_GB` → GpuBusyError,点名卡上还在的(正忙的)引擎模型;卡上没有别的
    引擎模型就说是 ComfyUI 或其它进程占着。差得更少、或量不到显存(free 0)照旧放行。
    """
    card = comfy_card()
    if not manager.coordinate_with_comfy or card is None or card not in cards:
        yield
        return

    wait = wait_seconds()
    deadline = time.monotonic() + wait
    card_lock = _card_lock(card)
    card_locked = False
    sem = None
    sem_held = False
    timer: asyncio.Task | None = None
    gave_back = False
    try:
        if card_lock.locked():
            manager.set_load_phase(model_id, "waiting_load")
            logger.info("加载 %r 等 GPU %d 上另一个模型加载完", model_id, card)
        if not await _acquire_by(card_lock, deadline):
            raise GpuBusyError(
                model_id, f"等 GPU {card} 上另一个模型加载完超过 {int(wait)} 秒,没有加载",
                kind="timeout")
        card_locked = True

        total, free = await _budget(card) if need_gb > 0 else (0.0, 0.0)
        if 0 < free < need_gb:
            from src.services.nodes import comfy_bridge  # noqa: PLC0415 — 避免服务层导入环

            sem = comfy_bridge._SEM
            manager.set_load_phase(model_id, "waiting_render")
            logger.info("加载 %r 要 %.1fG,GPU %d 只剩 %.1fG:等 ComfyUI 渲染结束后腾地方",
                        model_id, need_gb, card, free)
            if not await _acquire_by(sem, deadline):
                raise _timeout(model_id, wait)
            sem_held = True
            client = get_comfy_client()
            await _wait_for_comfy_queue(client, deadline, model_id, wait)

            manager.set_load_phase(model_id, "making_room")
            # 等到的那个渲染可能已经把显存还回来了:重量一次,够了就不请 ComfyUI 释放、不卸模型。
            free = await _free_gb(card)
            if free < need_gb:
                # 让不了的引擎模型(不闲着,含卸了也不还显存的)已经占到「总量 − 它们」放不下:
                # 请 ComfyUI 释放也救不了,只会冷掉它的缓存 → 直接报卡忙。
                idle = set(await manager.idle_models_on(card))
                stuck = [mid for mid, entry in list(manager._models.items())
                         if mid != model_id and card in entry.cards() and mid not in idle]
                stuck_gb = await asyncio.to_thread(manager.held_gb, card, stuck) if stuck else 0.0
                if stuck_gb > 0 and total - stuck_gb < need_gb - SHORTFALL_TOLERANCE_GB:
                    raise GpuBusyError(
                        model_id,
                        f"GPU {card} 共 {total:.1f}G,让不了的引擎模型占 {stuck_gb:.1f}G,"
                        f"腾完也放不下(要 {need_gb:.1f}G);"
                        f"{_shortfall_reason(manager, model_id, card, stuck)}",
                        kind="full")
                freed_gb = 0.0
                try:
                    result = await free_and_settle(client)
                    freed_gb = (result.get("freed_bytes") or 0) / 1024**3
                except (ComfyError, httpx.HTTPError) as exc:
                    logger.warning("加载 %r 前请 ComfyUI 释放显存失败,跳过:%s", model_id, exc)
                free = await _settled_free(card, need_gb, freed_gb)

            if free < need_gb:
                reason = f"为了加载 {model_id} 让出 GPU {card}"
                for mid in await manager.idle_models_on(card):
                    if mid == model_id or not await manager.yield_model(mid, reason):
                        continue
                    free = await _free_gb(card)
                    if free >= need_gb:
                        break
            if free < need_gb:
                # 让完闲着的仍不够:杀掉这张卡上休眠的进程(各占约 3.3 GiB 的 CUDA 上下文)。
                # 正在加载的这个自己若在休眠里,要唤醒它,不能杀;模型锁只试一次(我们已拿着
                # 自己的模型锁 + 卡锁,等别人的模型锁会互相等死)。
                if await manager.discard_parked_on(card, exclude=model_id):
                    free = await _free_gb(card)
            if 0 < free < need_gb - SHORTFALL_TOLERANCE_GB:
                raise GpuBusyError(
                    model_id, f"GPU {card} 腾完仍只剩 {free:.1f}G(要 {need_gb:.1f}G);"
                    f"{_shortfall_reason(manager, model_id, card)}", kind="full")
            if free < need_gb:
                logger.info("为加载 %r 腾完 GPU %d 仍只剩 %.1fG(要 %.1fG),照旧尝试加载",
                            model_id, card, free, need_gb)

        manager.set_load_phase(model_id, "loading")
        # 卡死兜底只管加载本身(不含上面等 ComfyUI 队列、腾地方的时间)。
        hold = hold_seconds()
        if sem_held and hold > 0:
            async def _give_back() -> None:
                nonlocal sem_held, gave_back
                await asyncio.sleep(hold)
                # 同步段内改标志 + 释放:finally 看到 gave_back 就不再释放。
                gave_back = True
                sem_held = False
                sem.release()
                logger.warning("加载 %r 拿着渲染锁超过 %s 秒仍未结束,先把渲染锁还给出图"
                               "(GPU %d 的卡锁仍持有到加载结束)", model_id, hold, card)

            timer = asyncio.create_task(_give_back())

        yield
    finally:
        if timer is not None:
            # 没跑到的计时任务被 cancel 后就不会再释放(它在 sleep 处收到 CancelledError);
            # 不 await 它,免得吞掉调用方自己的取消。
            timer.cancel()
        if sem_held and not gave_back:
            sem.release()
        if card_locked:
            card_lock.release()
        manager.set_load_phase(model_id, None)


async def make_room_for_render(
    manager: ModelManager | None, on_yield: Callable[[], None] | None = None
) -> list[str]:
    """ComfyUI 渲染前(`render_serialized` 拿着渲染锁时)让这张卡上闲着的引擎模型让位。

    引擎模型在这张卡上占的超过「总量 − `comfy_min_gb()`」时,按最久未用逐个 `yield_model`,
    每让一个重算一次,够了就停。在处理请求的、锁被占的(可能是加载方向拿着它在等渲染锁)
    一律跳过,不等。返回已让位的 id。`on_yield` 在真要让位(超线且有闲着的)时、卸第一个之前
    调一次(渲染据此报 making_room 进度);没有要让的就不调。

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
        idle = await manager.idle_models_on(card)
        if idle and on_yield is not None:
            on_yield()
        for mid in idle:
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
