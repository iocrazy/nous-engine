"""GPU memory monitor — polls nvidia-smi and enforces memory limits."""

import asyncio
import logging
import subprocess
import threading
import time

logger = logging.getLogger(__name__)

# Default: leave 4GB free per GPU
DEFAULT_RESERVED_GB = 4.0
POLL_INTERVAL_SECONDS = 5

_gpu_stats: list[dict] = []  # cached GPU stats
_last_poll: float = 0
_stats_lock = threading.Lock()  # protects _gpu_stats and _last_poll


def _smi_int(s: str, default: int = 0) -> int:
    """nvidia-smi 字段 → int,`[N/A]`/空/非数字降级 default(round5)。"""
    s = (s or "").strip()
    if not s or s == "[N/A]":
        return default
    try:
        return int(float(s))
    except (ValueError, TypeError):
        return default


def poll_gpu_stats(fresh: bool = False) -> list[dict]:
    """Query nvidia-smi for current GPU memory usage(`fresh=True` 跳过 2 秒缓存)."""
    global _gpu_stats, _last_poll

    with _stats_lock:
        now = time.time()
        if not fresh and now - _last_poll < 2:  # Cache for 2 seconds
            return list(_gpu_stats)

        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,memory.used,memory.total,memory.free,utilization.gpu,temperature.gpu,fan.speed",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode != 0:
                return list(_gpu_stats)

            stats = []
            for line in result.stdout.strip().split("\n"):
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 6:
                    continue
                # round5:util/temp 可能报 `[N/A]` → int 崩、整个 poll 抛 → _gpu_stats 留
                # 陈旧值且 _last_poll 不更新(无负缓存,每次都重跑 nvidia-smi)→ check_and_evict
                # / allocator 用错 free_mb。_smi_int 守卫 + per-line try。
                try:
                    stats.append(
                        {
                            "index": _smi_int(parts[0]),
                            "used_mb": _smi_int(parts[1]),
                            "total_mb": _smi_int(parts[2]),
                            "free_mb": _smi_int(parts[3]),
                            "utilization_pct": _smi_int(parts[4]),
                            "temperature": _smi_int(parts[5]),
                            # 风扇转速%(热保护风扇 0% 异常告警用;部分卡读不到=[N/A]→ None)。
                            "fan_speed": _smi_int(parts[6]) if len(parts) > 6 else None,
                        }
                    )
                except Exception:  # noqa: BLE001 — 单卡坏行不清空整表
                    continue
            _gpu_stats = stats
            _last_poll = now
        except Exception as e:
            logger.warning("nvidia-smi poll failed: %s", e)
            # 失败也吃 2s 负缓存,避免持续失败时每次重跑 subprocess + 5s timeout 风暴。
            _last_poll = now

        return list(_gpu_stats)


def get_gpu_stats() -> list[dict]:
    """Get cached GPU stats."""
    return poll_gpu_stats()


async def check_and_evict(model_manager, reserved_gb: float = DEFAULT_RESERVED_GB) -> None:
    """检查 GPU 显存，低于阈值时让 model_manager 驱逐该 GPU 上的 LRU 模型。

    model_manager: services.model_manager.ModelManager 实例（evict_lru 内部已处理
    resident / referenced 跳过 + last_used 排序 + force unload）。
    """
    # poll_gpu_stats 是同步 subprocess(nvidia-smi, timeout=5) + threading.Lock;直接在
    # 事件循环上跑会阻塞所有并发请求(含流式推理)最长 5s。丢到线程池,锁语义不变(本就是
    # threading.Lock)。round-review C6/性能 P1-2。
    stats = await asyncio.to_thread(poll_gpu_stats)
    for gpu in stats:
        free_gb = gpu["free_mb"] / 1024
        if free_gb < reserved_gb:
            logger.debug(
                "GPU %d low memory: %.1fGB free (threshold: %.1fGB). Evicting LRU...",
                gpu["index"], free_gb, reserved_gb,
            )
            # 先杀这张卡上让位休眠的进程(各占约 3.3 GiB 的 CUDA 上下文,对调用方本来就是未加载):
            # 守卫只看 `_models`,不先清它们就会去强制卸载一个在用的模型。模型锁只试一次。
            if await model_manager.discard_parked_on(gpu["index"]):
                fresh = await asyncio.to_thread(poll_gpu_stats, True)
                now_free = next((g["free_mb"] / 1024 for g in fresh
                                 if g["index"] == gpu["index"]), 0.0)
                if now_free >= reserved_gb:
                    logger.info("GPU %d 低显存:杀掉休眠的模型后已剩 %.1fGB,不驱逐已加载的",
                                gpu["index"], now_free)
                    continue
            evicted = await model_manager.evict_lru(gpu_index=gpu["index"])
            if evicted:
                logger.info("Auto-evicted model %s from GPU %d", evicted, gpu["index"])


async def memory_guard_loop(model_manager, reserved_gb: float = DEFAULT_RESERVED_GB) -> None:
    """后台 loop：每 POLL_INTERVAL_SECONDS 检查一次 GPU 显存。"""
    while True:
        await asyncio.sleep(POLL_INTERVAL_SECONDS)
        try:
            await check_and_evict(model_manager, reserved_gb)
        except Exception as e:
            logger.warning("GPU memory guard failed: %s", e)
