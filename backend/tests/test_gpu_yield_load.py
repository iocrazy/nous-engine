"""引擎加载时在 ComfyUI 那张卡上腾地方(spec 2026-12-18 gpu1-yield,Task 2)。

替身:`gpu_yield.group_budget_gb`(按调用次数返回不同 free)、`gpu_yield.get_comfy_client`
(记录 health 调用,queue_depth 可配)、`gpu_yield.free_and_settle`;渲染锁换成每个用例
新建的 Semaphore(模块级的那个会绑到别的事件循环)。不起真推理、不碰 GPU。
"""
from __future__ import annotations

import asyncio
import time
from unittest.mock import MagicMock, patch

import httpx
import pytest

from src.errors import GpuBusyError
from src.services import gpu_yield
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

    def __init__(self, active: int | None = 0, on_load=None):
        self._model = object()
        self._active = active
        self._on_load = on_load

    async def load(self, device):
        if self._on_load is not None:
            self._on_load(device)
        self._model = object()

    async def infer(self, req):  # pragma: no cover
        raise NotImplementedError

    def unload(self):
        self._model = None

    async def active_requests(self) -> int | None:
        return self._active


def _put(mm: ModelManager, mid: str, *, gpu: int = 1, last_used: float | None = None,
         vram_mb: int = 20480) -> None:
    spec = ModelSpec(id=mid, model_type="llm", adapter_class="fake",
                     paths={"main": "/m/x"}, vram_mb=vram_mb)
    entry = LoadedModel(spec=spec, adapter=_FakeAdapter(), gpu_index=gpu)
    entry.loaded_at = time.monotonic() - 3600  # 过了刚加载的保护期
    if last_used is not None:
        entry.last_used = last_used
    mm._models[mid] = entry
    mm._references.setdefault(mid, set())


class _Comfy:
    def __init__(self, health=None):
        self._health = health if health is not None else {"online": True, "queue_depth": 0}
        self.health_calls = 0

    async def health(self):
        self.health_calls += 1
        return dict(self._health)


@pytest.fixture
def sem(monkeypatch):
    s = asyncio.Semaphore(1)
    monkeypatch.setattr(comfy_bridge, "_SEM", s)
    return s


@pytest.fixture
def env(monkeypatch, sem):
    monkeypatch.setenv("NOUS_COMFY_GPU", "1")
    monkeypatch.delenv("NOUS_GPU_YIELD_WAIT_SECONDS", raising=False)
    monkeypatch.setattr(gpu_yield, "QUEUE_POLL_SECONDS", 0.02)
    state = {"free": [60.0], "budget_calls": 0, "settle_calls": 0, "settle_exc": None,
             "comfy": _Comfy()}

    def budget(cards, stats=None):
        assert cards == [1]
        i = state["budget_calls"]
        state["budget_calls"] += 1
        seq = state["free"]
        return 95.6, seq[min(i, len(seq) - 1)]

    async def settle(client):
        state["settle_calls"] += 1
        if state["settle_exc"] is not None:
            raise state["settle_exc"]
        return {"ok": True}

    monkeypatch.setattr(gpu_yield, "group_budget_gb", budget)
    monkeypatch.setattr(gpu_yield, "free_and_settle", settle)
    monkeypatch.setattr(gpu_yield, "get_comfy_client", lambda: state["comfy"])
    return state


@pytest.fixture
def mm():
    m = ModelManager(registry=_EmptyRegistry(), allocator=GPUAllocator())
    m.coordinate_with_comfy = True
    return m


def test_conftest_turns_yielding_off():
    """conftest 直接赋值关掉让位:开发机 shell / .env 里的 NOUS_COMFY_GPU 不能漏进测试。"""
    assert gpu_yield.comfy_card() is None


def test_settings_read_env_each_call(monkeypatch):
    monkeypatch.delenv("NOUS_COMFY_GPU", raising=False)
    monkeypatch.delenv("NOUS_GPU_YIELD_WAIT_SECONDS", raising=False)
    monkeypatch.delenv("NOUS_COMFY_MIN_GB", raising=False)
    assert gpu_yield.comfy_card() == 1
    assert gpu_yield.wait_seconds() == 600.0
    assert gpu_yield.comfy_min_gb() == 48.0
    monkeypatch.setenv("NOUS_COMFY_GPU", "")
    assert gpu_yield.comfy_card() is None
    monkeypatch.setenv("NOUS_COMFY_GPU", "0")
    assert gpu_yield.comfy_card() == 0
    monkeypatch.setenv("NOUS_GPU_YIELD_WAIT_SECONDS", "12.5")
    assert gpu_yield.wait_seconds() == 12.5
    monkeypatch.setenv("NOUS_COMFY_MIN_GB", "30")
    assert gpu_yield.comfy_min_gb() == 30.0


@pytest.mark.asyncio
async def test_enough_room_touches_nothing(mm, env, sem):
    env["free"] = [60.0]
    async with gpu_yield.room_for_load(mm, "m", 38.0, [1]):
        assert not sem.locked()
    assert env["comfy"].health_calls == 0
    assert env["settle_calls"] == 0


@pytest.mark.asyncio
async def test_unknown_free_memory_touches_nothing(mm, env, sem):
    env["free"] = [0.0]
    async with gpu_yield.room_for_load(mm, "m", 38.0, [1]):
        assert not sem.locked()
    assert env["comfy"].health_calls == 0
    assert env["settle_calls"] == 0


@pytest.mark.asyncio
async def test_comfy_frees_first_and_engine_models_stay(mm, env, sem):
    env["free"] = [20.0, 20.0, 40.0]
    _put(mm, "a", last_used=0)
    mm.yield_model = MagicMock(side_effect=AssertionError("must not yield"))
    async with gpu_yield.room_for_load(mm, "m", 38.0, [1]):
        assert sem.locked()
    assert not sem.locked()
    assert env["settle_calls"] == 1
    assert mm.is_loaded("a")


@pytest.mark.asyncio
async def test_idle_engine_models_go_next_oldest_first(mm, env, sem):
    env["free"] = [20.0, 20.0, 20.0, 60.0]
    _put(mm, "a", last_used=200)
    _put(mm, "b", last_used=100)
    async with gpu_yield.room_for_load(mm, "m", 38.0, [1]):
        assert sem.locked()
    assert not mm.is_loaded("b")
    assert mm.is_loaded("a")
    assert "为了加载 m 让出 GPU 1" in (mm.yield_note("b") or "")
    assert mm.yield_note("a") is None


@pytest.mark.asyncio
async def test_room_freed_by_the_render_skips_settle_and_yield(mm, env, sem):
    """拿到渲染锁(等完队列)后重量一次:刚结束的渲染已把显存还回来 → 不请 ComfyUI 释放、
    不卸引擎模型,但加载期间仍拿着渲染锁。"""
    env["free"] = [20.0, 40.0]
    _put(mm, "b", last_used=100)
    mm.yield_model = MagicMock(side_effect=AssertionError("must not yield"))
    async with gpu_yield.room_for_load(mm, "m", 38.0, [1]):
        assert sem.locked()
    assert not sem.locked()
    assert env["settle_calls"] == 0
    assert env["budget_calls"] == 2
    assert mm.is_loaded("b")


@pytest.mark.asyncio
async def test_waits_for_the_render_then_proceeds(mm, env, sem):
    env["free"] = [20.0, 40.0]
    await sem.acquire()
    released_at: list[float] = []
    seen_wait: list[int | None] = []

    async def render():
        await asyncio.sleep(0.1)
        seen_wait.append(mm.load_wait_seconds("m"))
        await asyncio.sleep(0.1)
        released_at.append(time.monotonic())
        sem.release()

    task = asyncio.create_task(render())
    async with gpu_yield.room_for_load(mm, "m", 38.0, [1]):
        entered = time.monotonic()
        assert sem.locked()
    await task
    assert released_at and entered >= released_at[0]
    assert seen_wait and seen_wait[0] is not None
    assert mm.load_wait_seconds("m") is None
    assert not sem.locked()


@pytest.mark.asyncio
async def test_times_out_and_releases_everything(mm, env, sem, monkeypatch):
    monkeypatch.setenv("NOUS_GPU_YIELD_WAIT_SECONDS", "0.2")
    env["free"] = [20.0]
    env["comfy"] = _Comfy({"online": True, "queue_depth": 1})
    with pytest.raises(GpuBusyError) as ei:
        async with gpu_yield.room_for_load(mm, "m", 38.0, [1]):
            raise AssertionError("must not enter")
    assert "等 ComfyUI 渲染结束" in str(ei.value)
    assert not sem.locked()
    assert mm.load_wait_seconds("m") is None
    assert env["settle_calls"] == 0


@pytest.mark.asyncio
async def test_times_out_waiting_for_the_render_lock(mm, env, sem, monkeypatch):
    monkeypatch.setenv("NOUS_GPU_YIELD_WAIT_SECONDS", "0.1")
    env["free"] = [20.0]
    await sem.acquire()  # 一个永远不结束的渲染
    with pytest.raises(GpuBusyError, match="等 ComfyUI 渲染结束超过 0 秒"):
        async with gpu_yield.room_for_load(mm, "m", 38.0, [1]):
            raise AssertionError("must not enter")
    assert mm.load_wait_seconds("m") is None
    sem.release()
    assert not sem.locked()  # 没有多拿一份


@pytest.mark.asyncio
async def test_a_failed_load_releases_the_render_lock(mm, env, sem):
    env["free"] = [20.0, 40.0]
    with pytest.raises(RuntimeError):
        async with gpu_yield.room_for_load(mm, "m", 38.0, [1]):
            raise RuntimeError("adapter.load blew up")
    assert not sem.locked()
    assert mm.load_wait_seconds("m") is None


@pytest.mark.asyncio
async def test_cancelled_while_waiting_releases_nothing_it_does_not_hold(mm, env, sem):
    env["free"] = [20.0]
    await sem.acquire()

    async def load():
        async with gpu_yield.room_for_load(mm, "m", 38.0, [1]):
            pass

    task = asyncio.create_task(load())
    await asyncio.sleep(0.05)
    assert mm.load_wait_seconds("m") is not None
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert mm.load_wait_seconds("m") is None
    assert sem.locked()  # 仍是那个渲染拿着
    sem.release()
    assert not sem.locked()


@pytest.mark.asyncio
async def test_offline_comfy_does_not_block(mm, env, sem):
    env["free"] = [20.0, 20.0, 20.0, 60.0]
    env["comfy"] = _Comfy({"online": False})
    env["settle_exc"] = httpx.ConnectError("refused")
    _put(mm, "b", last_used=100)
    async with gpu_yield.room_for_load(mm, "m", 38.0, [1]):
        assert sem.locked()
    assert env["settle_calls"] == 1
    assert not mm.is_loaded("b")


@pytest.mark.asyncio
async def test_still_short_after_freeing_fails_naming_the_busy_models(mm, env, sem):
    """ComfyUI 释放了、闲着的也让了,还差超过 1 GiB:卡上剩下的引擎模型都在忙 → GpuBusyError
    点名它们,不去起一个必然 OOM 的服务;渲染锁照样释放。"""
    env["free"] = [20.0, 20.0, 25.0]
    _put(mm, "busy", last_used=100)
    mm._models["busy"].adapter._active = 1
    _put(mm, "other_card", gpu=0, last_used=100)
    with pytest.raises(GpuBusyError) as ei:
        async with gpu_yield.room_for_load(mm, "m", 38.0, [1]):
            raise AssertionError("must not enter")
    msg = str(ei.value)
    assert "busy" in msg and "other_card" not in msg
    assert not sem.locked()
    assert mm.load_wait_seconds("m") is None
    assert mm.is_loaded("busy")


@pytest.mark.asyncio
async def test_short_by_at_most_one_gib_still_loads(mm, env, sem):
    """差 ≤ 1 GiB(量的口径误差)照旧放行,由加载本身判定。"""
    env["free"] = [20.0, 20.0, 37.2]
    async with gpu_yield.room_for_load(mm, "m", 38.0, [1]):
        assert sem.locked()
    assert not sem.locked()


@pytest.mark.asyncio
async def test_unknown_free_after_freeing_still_loads(mm, env, sem):
    """腾完后量不到(nvidia-smi 抽风 → free 0)不拦。"""
    env["free"] = [20.0, 20.0, 0.0]
    async with gpu_yield.room_for_load(mm, "m", 38.0, [1]):
        assert sem.locked()
    assert not sem.locked()


@pytest.mark.asyncio
@pytest.mark.parametrize("cards, coordinate, card_env", [
    ([0], True, "1"),
    ([1], False, "1"),
    ([1], True, ""),
])
async def test_other_cards_and_runner_managers_are_left_alone(
        mm, env, sem, monkeypatch, cards, coordinate, card_env):
    monkeypatch.setenv("NOUS_COMFY_GPU", card_env)
    mm.coordinate_with_comfy = coordinate
    env["free"] = [5.0]
    _put(mm, "b", last_used=100)
    async with gpu_yield.room_for_load(mm, "m", 38.0, cards):
        assert not sem.locked()
    assert env["budget_calls"] == 0
    assert env["comfy"].health_calls == 0
    assert mm.is_loaded("b")


@pytest.mark.asyncio
async def test_zero_need_is_left_alone(mm, env, sem):
    env["free"] = [5.0]
    async with gpu_yield.room_for_load(mm, "m", 0.0, [1]):
        assert not sem.locked()
    assert env["budget_calls"] == 0


# ---------------------------------------------------------------------------
# 接线:load_model
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_load_model_makes_room_before_loading(mm, env, sem):
    env["free"] = [20.0, 20.0, 40.0]
    mm._registry._specs["m"] = ModelSpec(
        id="m", model_type="llm", adapter_class="fake", paths={"main": "/m/x"},
        vram_mb=38 * 1024, gpu=1)
    seen: list[bool] = []
    await mm.load_model("m", adapter_factory=lambda s: _FakeAdapter(
        on_load=lambda device: seen.append(sem.locked())))
    assert seen == [True]
    assert not sem.locked()
    assert mm.is_loaded("m")
    assert env["settle_calls"] == 1


@pytest.mark.asyncio
async def test_a_busy_card_failure_is_retried_on_the_next_call(mm, env, sem, monkeypatch):
    """等渲染超时(卡忙)只让这一次失败:不记进 _load_failures,下一次调用重新尝试并加载成功。"""
    monkeypatch.setenv("NOUS_GPU_YIELD_WAIT_SECONDS", "0.1")
    env["free"] = [20.0]
    mm._registry._specs["m"] = ModelSpec(
        id="m", model_type="llm", adapter_class="fake", paths={"main": "/m/x"},
        vram_mb=38 * 1024, gpu=1)
    await sem.acquire()  # 一个超过等待上限的渲染
    with pytest.raises(GpuBusyError, match="等 ComfyUI 渲染结束"):
        await mm.get_or_load("m", adapter_factory=lambda s: _FakeAdapter())
    assert "m" not in mm._load_failures
    sem.release()

    env["free"] = [60.0]
    env["budget_calls"] = 0
    adapter = await mm.get_or_load("m", adapter_factory=lambda s: _FakeAdapter())
    assert adapter.is_loaded and mm.is_loaded("m")


@pytest.mark.asyncio
async def test_load_model_without_explicit_card_is_left_alone(mm, env, sem):
    env["free"] = [5.0]
    mm._registry._specs["m"] = ModelSpec(
        id="m", model_type="llm", adapter_class="fake", paths={"main": "/m/x"}, vram_mb=0)
    seen: list[bool] = []
    await mm.load_model("m", adapter_factory=lambda s: _FakeAdapter(
        on_load=lambda device: seen.append(sem.locked())))
    assert seen == [False]
    assert env["budget_calls"] == 0


# ---------------------------------------------------------------------------
# 引擎列表
# ---------------------------------------------------------------------------

ENGINE = "qwen3_embedding_4b"
LOCAL_PATH = "embedding/Qwen3-Embedding-4B"


async def _engine_row(client):
    from src.api.response_cache import invalidate

    invalidate("engines")
    with patch("src.api.routes.engines.scan_local_models", return_value={LOCAL_PATH}):
        r = await client.get("/api/v1/engines")
    assert r.status_code == 200, r.text
    invalidate("engines")
    return next(e for e in r.json() if e["name"] == ENGINE)


@pytest.mark.asyncio
async def test_engine_list_explains_a_yield(app, client):
    mgr = app.state.model_manager
    mgr.yield_note = MagicMock(
        side_effect=lambda k: "为 ComfyUI 渲染让出 GPU 1 · 10:42" if k == ENGINE else None)
    row = await _engine_row(client)
    assert row["status"] == "unloaded"
    assert row["status_detail"] == "为 ComfyUI 渲染让出 GPU 1 · 10:42"


@pytest.mark.asyncio
async def test_engine_list_shows_the_wait_for_comfy(app, client):
    mgr = app.state.model_manager
    mgr.load_wait_seconds = MagicMock(side_effect=lambda k: 17 if k == ENGINE else None)
    row = await _engine_row(client)
    assert row["status"] == "loading"
    assert row["status_detail"] == "等待 ComfyUI 渲染结束(已等 17 秒)"


@pytest.mark.asyncio
async def test_engine_list_plain_when_nothing_to_say(app, client):
    row = await _engine_row(client)
    assert row["status"] == "unloaded"
    assert row["status_detail"] is None
