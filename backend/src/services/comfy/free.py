"""让 ComfyUI 释放显存并等读数落定 —— 「释放 ComfyUI 显存」按钮与 GPU 1 让位共用的唯一实现。

ComfyUI 的 /free **是异步的**:server.py 只 `prompt_queue.set_flag(...)`,真正的
`unload_all_models()` 要等 main.py 的 worker 被 `not_empty.notify()` 唤醒后才跑
(实测 64.3G → 43.8G 用了几秒)。所以调完立刻拍 system_stats 必然还是旧值。这里轮询到
ComfyUI 自占真降下来(或超时)再返回快照,`settled` 说明这份数字是否已经落定。
"""
from __future__ import annotations

import asyncio

# 释放后的轮询节奏:默认 12 × 0.5s = 6s 上限。
FREE_POLL_ROUNDS = 12
FREE_POLL_INTERVAL = 0.5
# ComfyUI 自占低于此值视为"没模型可卸"(空载时 torch reserved 只剩几百 MB 上下文)。
FREE_NOOP_THRESHOLD = 1_000_000_000


def devices_from_stats(stats: dict) -> list[dict]:
    """system_stats() 的 devices 数组 → 前端要的精简形状(原始字节,前端自己格式化)。

    **两个占用是两回事,别混**(2026-08-12 用户实机抓到的误导):
      `vram_total - vram_free` = **整卡**已用 —— `torch.cuda.mem_get_info()` 的全局读数,
        把同卡上别的进程(nous 自己的 vLLM、桌面进程)统统算进去;
      `torch_vram_total`       = **ComfyUI 自占** —— 它 torch 分配器的
        `reserved_bytes.all.current`,这才是"释放显存"能动的那部分。
    实测:整卡已用 43.8G 而 ComfyUI 自占仅 0.1G(那 39.3G 是 qwen3_6_35b_a3b_fp8)。
    """
    out = []
    for d in stats.get("devices") or []:
        vram_total = d.get("vram_total", 0) or 0
        vram_free = d.get("vram_free", 0) or 0
        out.append({
            "name": d.get("name", ""),
            "type": d.get("type", ""),
            "index": d.get("index"),
            "vram_total": vram_total,
            "vram_free": vram_free,
            "vram_used": vram_total - vram_free,          # 整卡已用(含别的进程)
            "comfy_used": d.get("torch_vram_total", 0) or 0,  # ComfyUI 自占
            "torch_vram_total": d.get("torch_vram_total", 0) or 0,
        })
    return out


def used_of(devices: list[dict]) -> int:
    """释放判定只看 **ComfyUI 自占**(torch reserved)。用整卡已用会被同卡的 vLLM
    加载/卸载干扰,把别人的波动误判成"释放成功/失败"。"""
    return sum(d.get("comfy_used", 0) or 0 for d in devices)


async def free_and_settle(client, *, poll_interval: float | None = None) -> dict:
    """请 ComfyUI 释放(unload_models + free_memory),轮询到自占降下来或超时。

    返回 `{"ok", "settled", "freed_bytes", "devices"}`。`client.free()` 的 `ComfyError` /
    `httpx.HTTPError` 原样冒泡,由调用方决定怎么报。`poll_interval` 缺省用模块常量。
    """
    interval = FREE_POLL_INTERVAL if poll_interval is None else poll_interval
    before = used_of(devices_from_stats(await client.system_stats()))
    await client.free()

    # 本来就没占多少(只剩 torch 上下文)→ 无可释放,直接落定,别让 UI 说"仍在卸载"。
    if before <= FREE_NOOP_THRESHOLD:
        return {"ok": True, "settled": True, "freed_bytes": 0,
                "devices": devices_from_stats(await client.system_stats())}

    devices: list[dict] = []
    settled = False
    for _ in range(FREE_POLL_ROUNDS):
        await asyncio.sleep(interval)
        devices = devices_from_stats(await client.system_stats())
        # 归还 >1GB 才算落定 —— 显存读数本身有百 MB 级抖动(同卡其它进程)。
        if before - used_of(devices) > 1_000_000_000:
            settled = True
            break
    return {"ok": True, "settled": settled, "freed_bytes": max(0, before - used_of(devices)),
            "devices": devices}
