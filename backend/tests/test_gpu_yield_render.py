"""ComfyUI 渲染前让 ComfyUI 那张卡上闲着的引擎模型让位(spec 2026-12-18 gpu1-yield,Task 3)。

替身:`gpu_yield.group_budget_gb`(总量可配)、假 adapter(`active_requests()` 可配);
渲染锁换成每个用例新建的 Semaphore。不起真推理、不碰 GPU。
"""
from __future__ import annotations

import asyncio
import logging
import time
from unittest.mock import MagicMock

import pytest

from src.services import gpu_yield, workflow_executor
from src.services.gpu_allocator import GPUAllocator
from src.services.inference.base import InferenceAdapter
from src.services.inference.registry import ModelRegistry, ModelSpec
from src.services.model_manager import LoadedModel, ModelManager
from src.services.nodes import comfy_bridge


class _EmptyRegistry(ModelRegistry):
    def __init__(self):
        self._config_path = ""
        self._specs = {}


class _FakeAdapter(InferenceAdapter):
    modality = None
    estimated_vram_mb = 0

    def __init__(self, active: int | None = 0):
        self._model = object()
        self.active = active

    async def load(self, device):  # pragma: no cover
        self._model = object()

    async def infer(self, req):  # pragma: no cover
        raise NotImplementedError

    def unload(self):
        self._model = None

    async def active_requests(self) -> int | None:
        return self.active


def _put(mm: ModelManager, mid: str, gb: float, *, last_used: float, gpu: int = 1,
         active: int | None = 0) -> _FakeAdapter:
    adapter = _FakeAdapter(active)
    spec = ModelSpec(id=mid, model_type="llm", adapter_class="fake",
                     paths={"main": "/m/x"}, vram_mb=int(gb * 1024))
    entry = LoadedModel(spec=spec, adapter=adapter, gpu_index=gpu)
    entry.loaded_at = time.monotonic() - 3600
    entry.last_used = time.monotonic() - 10_000 + last_used  # 测试里的 last_used 是相对值:CI 机器刚开机时 monotonic 很小,写死的绝对值会被当成「刚用过」
    mm._models[mid] = entry
    mm._references.setdefault(mid, set())
    return adapter


@pytest.fixture
def budget(monkeypatch):
    monkeypatch.setenv("NOUS_COMFY_GPU", "1")
    monkeypatch.delenv("NOUS_COMFY_MIN_GB", raising=False)
    state = {"total": 95.6, "calls": 0}

    def fake(cards, stats=None):
        assert cards == [1]
        state["calls"] += 1
        return state["total"], 10.0

    monkeypatch.setattr(gpu_yield, "group_budget_gb", fake)
    return state


@pytest.fixture
def mm():
    m = ModelManager(registry=_EmptyRegistry(), allocator=GPUAllocator())
    m.coordinate_with_comfy = True
    return m


@pytest.mark.asyncio
async def test_one_model_alone_stays(mm, budget):
    _put(mm, "wemm", 38, last_used=100)
    assert await gpu_yield.make_room_for_render(mm) == []
    assert mm.is_loaded("wemm")


@pytest.mark.asyncio
async def test_two_models_make_the_older_one_go(mm, budget):
    _put(mm, "wemm", 38, last_used=100)
    _put(mm, "drama3", 43, last_used=200)
    assert await gpu_yield.make_room_for_render(mm) == ["wemm"]
    assert not mm.is_loaded("wemm")
    assert mm.is_loaded("drama3")
    assert (mm.yield_note("wemm") or "").startswith("为 ComfyUI 渲染让出 GPU 1 · ")


@pytest.mark.asyncio
async def test_a_busy_model_is_never_unloaded(mm, budget):
    _put(mm, "wemm", 38, last_used=100, active=1)
    _put(mm, "drama3", 43, last_used=200)
    assert await gpu_yield.make_room_for_render(mm) == ["drama3"]
    assert mm.is_loaded("wemm")

    _put(mm, "drama3", 43, last_used=200, active=2)  # 两个都在处理请求
    assert await gpu_yield.make_room_for_render(mm) == []
    assert mm.is_loaded("wemm") and mm.is_loaded("drama3")


@pytest.mark.asyncio
async def test_a_locked_model_is_skipped(mm, budget):
    """wemm 的模型锁被占(加载方向可能拿着它在等渲染锁)→ 不等它,让下一个。"""
    _put(mm, "wemm", 38, last_used=100)
    _put(mm, "drama3", 43, last_used=200)
    async with mm._lock_for("wemm"):
        got = await asyncio.wait_for(gpu_yield.make_room_for_render(mm), 1)
    assert got == ["drama3"]
    assert mm.is_loaded("wemm")

    _put(mm, "drama3", 43, last_used=200)
    async with mm._lock_for("wemm"), mm._lock_for("drama3"):
        got = await asyncio.wait_for(gpu_yield.make_room_for_render(mm), 1)
    assert got == []


@pytest.mark.asyncio
async def test_a_lock_taken_between_listing_and_yield_is_skipped(mm, budget):
    """闲着名单列出之后、真让位之前锁被拿走 → yield_model 立即 False,继续下一个。"""
    _put(mm, "wemm", 38, last_used=100)
    _put(mm, "drama3", 43, last_used=200)
    lock = mm._lock_for("wemm")
    real_idle = mm.idle_models_on

    async def idle_then_lock(card):
        found = await real_idle(card)
        await lock.acquire()
        return found

    mm.idle_models_on = idle_then_lock
    try:
        got = await asyncio.wait_for(gpu_yield.make_room_for_render(mm), 1)
    finally:
        lock.release()
    assert got == ["drama3"]
    assert mm.is_loaded("wemm")


@pytest.mark.asyncio
async def test_min_gb_comes_from_env(mm, budget, monkeypatch):
    monkeypatch.setenv("NOUS_COMFY_MIN_GB", "60")  # 留 60 → 卡上最多 35.6
    _put(mm, "wemm", 38, last_used=100)
    assert await gpu_yield.make_room_for_render(mm) == ["wemm"]


@pytest.mark.asyncio
async def test_unknown_total_or_no_manager_does_nothing(mm, budget, monkeypatch):
    _put(mm, "wemm", 38, last_used=100)
    _put(mm, "drama3", 43, last_used=200)
    assert await gpu_yield.make_room_for_render(None) == []

    budget["total"] = 0.0
    assert await gpu_yield.make_room_for_render(mm) == []

    budget["total"] = 95.6
    budget["calls"] = 0
    mm.coordinate_with_comfy = False
    assert await gpu_yield.make_room_for_render(mm) == []
    mm.coordinate_with_comfy = True
    monkeypatch.setenv("NOUS_COMFY_GPU", "")
    assert await gpu_yield.make_room_for_render(mm) == []
    assert budget["calls"] == 0
    assert mm.is_loaded("wemm") and mm.is_loaded("drama3")


@pytest.mark.asyncio
async def test_errors_never_fail_the_render(mm, budget, caplog):
    _put(mm, "wemm", 38, last_used=100)
    _put(mm, "drama3", 43, last_used=200)
    mm.held_gb = MagicMock(side_effect=[81.0, RuntimeError("nvidia-smi exploded")])
    with caplog.at_level(logging.WARNING, logger="src.services.gpu_yield"):
        assert await gpu_yield.make_room_for_render(mm) == ["wemm"]
    assert any("nvidia-smi exploded" in r.getMessage() for r in caplog.records)

    mm.held_gb = MagicMock(side_effect=RuntimeError("boom"))
    assert await gpu_yield.make_room_for_render(mm) == []


# ---------------------------------------------------------------------------
# 接线:render_serialized
# ---------------------------------------------------------------------------

class _Client:
    def __init__(self, seen: list):
        self.seen = seen

    async def submit(self, graph):
        self.seen.append("submit")
        return "p1"

    async def wait(self, prompt_id, *, timeout_s, should_abort=None, **_kw):
        return {"outputs": {}}


@pytest.mark.asyncio
async def test_render_yields_before_submit(monkeypatch):
    sem = asyncio.Semaphore(1)
    monkeypatch.setattr(comfy_bridge, "_SEM", sem)
    manager = object()
    monkeypatch.setattr(workflow_executor, "_model_manager", manager)
    seen: list = []

    async def make_room(m, on_yield=None):
        assert m is manager
        assert sem.locked()  # 拿着渲染锁让位,刚腾出的显存不会被别的加载抢走
        seen.append("make_room")
        return []

    monkeypatch.setattr(gpu_yield, "make_room_for_render", make_room)
    await comfy_bridge.render_serialized(_Client(seen), {}, None)
    assert seen == ["make_room", "submit"]
    assert not sem.locked()


@pytest.mark.asyncio
async def test_render_skips_the_yield_when_cancelled(monkeypatch):
    """排队期间被取消 → 不渲染,也不为它卸任何模型。"""
    monkeypatch.setattr(comfy_bridge, "_SEM", asyncio.Semaphore(1))

    async def cancelled(task_id):
        return True

    monkeypatch.setattr(comfy_bridge, "_task_is_cancelled", cancelled)
    calls: list = []

    async def make_room(m, on_yield=None):
        calls.append(m)
        return []

    monkeypatch.setattr(gpu_yield, "make_room_for_render", make_room)
    with pytest.raises(comfy_bridge.ComfyError):
        await comfy_bridge.render_serialized(_Client([]), {}, 7)
    assert calls == []


@pytest.mark.asyncio
async def test_render_runs_without_a_manager(monkeypatch):
    monkeypatch.setattr(comfy_bridge, "_SEM", asyncio.Semaphore(1))
    monkeypatch.setattr(workflow_executor, "_model_manager", None)
    seen: list = []
    await comfy_bridge.render_serialized(_Client(seen), {}, None)
    assert seen == ["submit"]


@pytest.mark.asyncio
async def test_render_rechecks_cancel_after_yielding(monkeypatch):
    """让位卸模型可能很慢;期间任务被取消 → 不提交给 ComfyUI,抛同一个「任务已取消」。"""
    sem = asyncio.Semaphore(1)
    monkeypatch.setattr(comfy_bridge, "_SEM", sem)
    state = {"cancelled": False}

    async def cancelled(task_id):
        assert task_id == 7
        return state["cancelled"]

    monkeypatch.setattr(comfy_bridge, "_task_is_cancelled", cancelled)
    seen: list = []

    async def make_room(m, on_yield=None):
        seen.append("make_room")
        state["cancelled"] = True  # 卸模型期间被取消
        return ["wemm"]

    monkeypatch.setattr(gpu_yield, "make_room_for_render", make_room)
    with pytest.raises(comfy_bridge.ComfyError, match="任务已取消,渲染跳过"):
        await comfy_bridge.render_serialized(_Client(seen), {}, 7)
    assert seen == ["make_room"]
    assert not sem.locked()


@pytest.mark.asyncio
async def test_render_reports_making_room_before_yielding(monkeypatch):
    """让位可能要好几秒:进度先报 making_room(前端显示「为出图腾显存」),再让位、再提交。"""
    sem = asyncio.Semaphore(1)
    monkeypatch.setattr(comfy_bridge, "_SEM", sem)
    monkeypatch.setattr(workflow_executor, "_model_manager", object())

    async def not_cancelled(task_id):
        return False

    monkeypatch.setattr(comfy_bridge, "_task_is_cancelled", not_cancelled)
    sent: list = []

    async def broadcast(owner, payload):
        sent.append(payload)

    monkeypatch.setattr(comfy_bridge.ws_manager, "broadcast_task_progress", broadcast)
    seen: list = []

    async def make_room(m, on_yield=None):
        seen.append(dict(comfy_bridge._running_progress or {}))
        on_yield()  # 真要让位了
        seen.append(dict(comfy_bridge._running_progress or {}))
        return ["wemm"]

    monkeypatch.setattr(gpu_yield, "make_room_for_render", make_room)
    await comfy_bridge.render_serialized(_Client([]), {}, 7)
    assert seen == [{}, {"phase": "making_room"}]


@pytest.mark.asyncio
async def test_render_reports_no_making_room_when_nothing_yields(monkeypatch):
    """没有要让位的(大多数渲染):不报 making_room,前端不会每次都闪「为出图腾显存」。"""
    monkeypatch.setattr(comfy_bridge, "_SEM", asyncio.Semaphore(1))
    monkeypatch.setattr(workflow_executor, "_model_manager", object())

    async def not_cancelled(task_id):
        return False

    monkeypatch.setattr(comfy_bridge, "_task_is_cancelled", not_cancelled)
    phases: list = []
    async def broadcast(owner, payload):
        phases.append(payload["comfy"].get("phase"))

    monkeypatch.setattr(comfy_bridge.ws_manager, "broadcast_task_progress", broadcast)
    seen: list = []

    async def make_room(m, on_yield=None):
        assert on_yield is not None
        seen.append(comfy_bridge._running_progress)
        return []

    monkeypatch.setattr(gpu_yield, "make_room_for_render", make_room)
    await comfy_bridge.render_serialized(_Client([]), {}, 7)
    assert seen == [None]
    assert "making_room" not in phases


@pytest.mark.asyncio
async def test_make_room_calls_on_yield_only_when_yielding(mm, budget):
    calls: list = []
    _put(mm, "wemm", 38, last_used=100)
    assert await gpu_yield.make_room_for_render(mm, on_yield=lambda: calls.append(1)) == []
    assert calls == []  # 一个不超线:不让位,不报

    _put(mm, "drama3", 43, last_used=200)
    assert await gpu_yield.make_room_for_render(
        mm, on_yield=lambda: calls.append(1)) == ["wemm"]
    assert calls == [1]  # 报一次,在卸之前

    calls.clear()
    _put(mm, "wemm", 38, last_used=100, active=1)
    _put(mm, "drama3", 43, last_used=200, active=1)
    assert await gpu_yield.make_room_for_render(mm, on_yield=lambda: calls.append(1)) == []
    assert calls == []  # 超线但都在忙:没有可让的,不报
