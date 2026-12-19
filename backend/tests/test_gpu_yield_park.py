"""休眠模型的其余出口(spec 2026-12-19 wemm-video-sleep-on-yield,Task 3)。

- room_for_load 让完闲着的仍不够 → 杀这张卡上休眠的进程(正在加载的那个除外)后重量。
- 后端关闭 → 已加载的强制卸载,休眠的全部杀掉。
- 三个 PATCH(启动参数 / 显存预算 / 落卡)写库成功后杀掉该模型休眠的进程,免得唤醒时用旧参数。

替身同 test_gpu_yield_load.py:`group_budget_gb` 按调用次数返回 free、ComfyUI 客户端与
free_and_settle 是假的、渲染锁每个用例新建。不起真推理、不碰 GPU。
"""
from __future__ import annotations

import asyncio
import time
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.errors import GpuBusyError
from src.services import gpu_yield
from src.services.gpu_allocator import GPUAllocator
from src.services.inference.base import InferenceAdapter
from src.services.inference.registry import ModelRegistry, ModelSpec
from src.services.model_manager import LoadedModel, ModelManager, ParkedModel
from src.services.nodes import comfy_bridge


class _EmptyRegistry(ModelRegistry):
    def __init__(self):
        self._config_path = ""
        self._specs = {}


class _FakeAdapter(InferenceAdapter):
    modality = None
    estimated_vram_mb = 0

    def __init__(self, calls: list[str], name: str):
        self._model = object()
        self.calls = calls
        self.name = name

    async def load(self, device):  # pragma: no cover
        self._model = object()

    async def infer(self, req):  # pragma: no cover
        raise NotImplementedError

    def unload(self):
        self.calls.append(f"{self.name}.unload")
        self._model = None

    async def active_requests(self) -> int | None:
        return 0


def _spec(mid: str, gpu: int) -> ModelSpec:
    return ModelSpec(id=mid, model_type="llm", adapter_class="fake",
                     paths={"main": "/m/x"}, vram_mb=38000, gpu=gpu)


def _park(mm: ModelManager, mid: str, calls: list[str], *, gpu: int = 1) -> None:
    mm._parked[mid] = ParkedModel(spec=_spec(mid, gpu), adapter=_FakeAdapter(calls, mid),
                                  gpu_index=gpu, gpu_indices=[gpu])


def _put(mm: ModelManager, mid: str, calls: list[str], *, gpu: int = 1) -> None:
    entry = LoadedModel(spec=_spec(mid, gpu), adapter=_FakeAdapter(calls, mid), gpu_index=gpu)
    entry.loaded_at = time.monotonic() - 3600
    entry.last_used = time.monotonic() - 3600
    mm._models[mid] = entry
    mm._references.setdefault(mid, set())


class _Comfy:
    async def health(self):
        return {"online": True, "queue_depth": 0}


@pytest.fixture
def sem(monkeypatch):
    s = asyncio.Semaphore(1)
    monkeypatch.setattr(comfy_bridge, "_SEM", s)
    return s


@pytest.fixture
def env(monkeypatch, sem):
    monkeypatch.setenv("NOUS_COMFY_GPU", "1")
    monkeypatch.delenv("NOUS_GPU_YIELD_WAIT_SECONDS", raising=False)
    monkeypatch.delenv("NOUS_GPU_YIELD_HOLD_SECONDS", raising=False)
    monkeypatch.setattr(gpu_yield, "QUEUE_POLL_SECONDS", 0.02)
    monkeypatch.setattr(gpu_yield, "SETTLE_POLL_SECONDS", 0.01)
    state = {"free": [60.0], "budget_calls": 0}

    def budget(cards, stats=None):
        assert cards == [1]
        i = state["budget_calls"]
        state["budget_calls"] += 1
        seq = state["free"]
        return 95.6, seq[min(i, len(seq) - 1)]

    async def settle(client):
        return {"ok": True, "settled": True, "freed_bytes": 0}

    monkeypatch.setattr(gpu_yield, "group_budget_gb", budget)
    monkeypatch.setattr(gpu_yield, "free_and_settle", settle)
    monkeypatch.setattr(gpu_yield, "get_comfy_client", lambda: _Comfy())
    return state


@pytest.fixture
def mm():
    m = ModelManager(registry=_EmptyRegistry(), allocator=GPUAllocator())
    m.coordinate_with_comfy = True
    return m


# ---------------------------------------------------------------------------
# room_for_load
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_room_for_load_discards_parked_when_still_short(mm, env, sem):
    """量:初量 / 等完渲染重量 / ComfyUI 释放后(两次读数落定)→ 都差;卡上没有闲着的已加载模型;
    杀掉休眠的 p 后重量够了 → 照常加载。正在加载的 m 自己也在休眠里:不杀(要唤醒它);
    别的卡上的休眠进程不碰。"""
    calls: list[str] = []
    env["free"] = [30.0, 30.0, 30.0, 30.0, 40.0]
    _park(mm, "p", calls)
    _park(mm, "m", calls)
    _park(mm, "other_card", calls, gpu=0)
    async with gpu_yield.room_for_load(mm, "m", 38.0, [1]):
        assert sem.locked()
    assert calls == ["p.unload"]
    assert mm.parked_model_ids() == ["m", "other_card"]
    assert env["budget_calls"] == 5  # 杀完重量了一次


@pytest.mark.asyncio
async def test_parked_go_after_idle_loaded_models(mm, env, sem):
    """先让闲着的已加载模型,让完够了就不杀休眠的(唤醒它只要几秒,留着)。"""
    calls: list[str] = []
    env["free"] = [30.0, 30.0, 30.0, 30.0, 40.0]
    _put(mm, "idle", calls)
    _park(mm, "p", calls)
    async with gpu_yield.room_for_load(mm, "m", 38.0, [1]):
        pass
    assert "idle.unload" in calls
    assert "p.unload" not in calls
    assert mm.is_parked("p")


@pytest.mark.asyncio
async def test_still_short_after_discarding_parked_fails(mm, env, sem):
    calls: list[str] = []
    env["free"] = [30.0, 30.0, 30.0, 30.0, 33.0]
    _park(mm, "p", calls)
    with pytest.raises(GpuBusyError) as ei:
        async with gpu_yield.room_for_load(mm, "m", 38.0, [1]):
            raise AssertionError("must not enter")
    assert ei.value.kind == "full"
    assert calls == ["p.unload"]
    assert not sem.locked()


@pytest.mark.asyncio
async def test_busy_parked_model_is_skipped_not_awaited(mm, env, sem):
    """休眠模型的锁被占(别人正在唤醒它)→ 跳过,不等(等它会互相等死)。"""
    calls: list[str] = []
    env["free"] = [30.0, 30.0, 30.0, 30.0, 40.0]
    _park(mm, "p", calls)
    lock = mm._lock_for("p")
    await lock.acquire()
    try:
        with pytest.raises(GpuBusyError):
            async with asyncio.timeout(5):
                async with gpu_yield.room_for_load(mm, "m", 38.0, [1]):
                    raise AssertionError("must not enter")
    finally:
        lock.release()
    assert calls == []
    assert mm.is_parked("p")


# ---------------------------------------------------------------------------
# 后端关闭
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_shutdown_kills_parked():
    from src.api.main import _shutdown_models

    order: list[str] = []
    mgr = MagicMock()
    mgr.loaded_model_ids = ["a"]
    mgr.parked_model_ids = MagicMock(return_value=["p1", "p2"])

    async def unload(mid, force=False):
        order.append(f"unload:{mid}:{force}")
        return True

    async def discard(mid):
        order.append(f"discard:{mid}")
        if mid == "p1":
            raise RuntimeError("boom")  # 一个失败不挡后面的
        return True

    mgr.unload_model = AsyncMock(side_effect=unload)
    mgr.discard_parked = AsyncMock(side_effect=discard)
    await _shutdown_models(mgr)
    assert order == ["unload:a:True", "discard:p1", "discard:p2"]


@pytest.mark.asyncio
async def test_shutdown_kills_real_parked_process():
    from src.api.main import _shutdown_models

    calls: list[str] = []
    mm = ModelManager(registry=_EmptyRegistry(), allocator=GPUAllocator())
    _park(mm, "p", calls)
    await _shutdown_models(mm)
    assert calls == ["p.unload"]
    assert mm.parked_model_ids() == []


# ---------------------------------------------------------------------------
# 三个 PATCH
# ---------------------------------------------------------------------------

ENGINE = "qwen3_8_27b_abliterated_awq"


@pytest.mark.asyncio
async def test_config_patch_discards_parked(db_client):
    mgr = db_client._transport.app.state.model_manager
    mgr.discard_parked = AsyncMock(return_value=True)

    r = await db_client.patch(f"/api/v1/engines/{ENGINE}/launch-params",
                              json={"max_model_len": 16384})
    assert r.status_code == 200, r.text
    mgr.discard_parked.assert_awaited_with(ENGINE)

    mgr.discard_parked.reset_mock()
    r = await db_client.patch(f"/api/v1/engines/{ENGINE}/vram-budget",
                              json={"mode": "percent", "value": 0.25})
    assert r.status_code == 200, r.text
    mgr.discard_parked.assert_awaited_once_with(ENGINE)

    mgr.discard_parked.reset_mock()
    r = await db_client.patch(f"/api/v1/engines/{ENGINE}/vram-budget", json={"mode": "auto"})
    assert r.status_code == 200, r.text
    mgr.discard_parked.assert_awaited_once_with(ENGINE)

    mgr.discard_parked.reset_mock()
    r = await db_client.patch(f"/api/v1/engines/{ENGINE}/gpu?gpu=0")
    assert r.status_code == 200, r.text
    mgr.discard_parked.assert_awaited_once_with(ENGINE)


@pytest.mark.asyncio
async def test_rejected_config_patch_keeps_parked(db_client):
    """写库前就被拒(400)→ 不杀:配置没变,唤醒用的仍是对的参数。"""
    mgr = db_client._transport.app.state.model_manager
    mgr.discard_parked = AsyncMock(return_value=True)

    r = await db_client.patch(f"/api/v1/engines/{ENGINE}/launch-params",
                              json={"gpu_memory_utilization": 0.5})
    assert r.status_code == 400
    r = await db_client.patch(f"/api/v1/engines/{ENGINE}/vram-budget",
                              json={"mode": "percent", "value": 5})
    assert r.status_code == 400
    mgr.discard_parked.assert_not_awaited()
