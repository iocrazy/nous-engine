"""GPU 1 让位时休眠、下次加载唤醒(spec 2026-12-19 wemm-video-sleep-on-yield,Task 2)。

沿用 test_model_manager_yield.py 的替身:空 registry + 假 adapter,直接塞 LoadedModel。
不起真推理、不碰 GPU;可用内存经 monkeypatch psutil.virtual_memory 控制。
"""
from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace

import psutil
import pytest

from src.services import gpu_yield
from src.services.gpu_allocator import GPUAllocator
from src.services.inference.base import InferenceAdapter
from src.services.inference.registry import ModelRegistry, ModelSpec
from src.services.model_manager import LoadedModel, ModelManager

GiB = 1024**3


class _Registry(ModelRegistry):
    def __init__(self):
        self._config_path = ""
        self._specs = {}


class _SleepyAdapter(InferenceAdapter):
    modality = None
    estimated_vram_mb = 0

    def __init__(self, calls: list[str], name: str = "old", *, sleep_ram_gb: float = 26.0):
        self._model = object()
        self.calls = calls
        self.name = name
        self.sleep_ram_gb = sleep_ram_gb
        self.alive = True
        self.sleep_error: Exception | None = None
        self.wake_error: Exception | None = None
        self.wake_gate: asyncio.Event | None = None

    @property
    def supports_sleep(self) -> bool:
        return True

    async def load(self, device):
        self.calls.append(f"{self.name}.load")
        self._model = object()

    async def infer(self, req):  # pragma: no cover
        raise NotImplementedError

    def unload(self):
        self.calls.append(f"{self.name}.unload")
        self._model = None

    async def active_requests(self) -> int | None:
        return 0

    async def sleep(self):
        self.calls.append(f"{self.name}.sleep")
        if self.sleep_error is not None:
            raise self.sleep_error

    async def wake_up(self):
        self.calls.append(f"{self.name}.wake_up")
        if self.wake_gate is not None:
            await self.wake_gate.wait()
        if self.wake_error is not None:
            raise self.wake_error

    def process_alive(self) -> bool:
        return self.alive


@pytest.fixture
def mm():
    return ModelManager(registry=_Registry(), allocator=GPUAllocator())


@pytest.fixture
def ram(monkeypatch):
    """可用内存(GiB),测试里改 ram["gb"]。"""
    state = {"gb": 60.0}
    monkeypatch.setattr(psutil, "virtual_memory",
                        lambda: SimpleNamespace(available=int(state["gb"] * GiB)))
    monkeypatch.delenv("NOUS_GPU_PARK_SECONDS", raising=False)
    monkeypatch.delenv("NOUS_GPU_PARK_MIN_FREE_RAM_GB", raising=False)
    return state


def _put(mm: ModelManager, mid: str, calls: list[str], *, gpu: int = 1) -> _SleepyAdapter:
    adapter = _SleepyAdapter(calls, name=mid)
    spec = ModelSpec(id=mid, model_type="llm", adapter_class="fake",
                     paths={"main": "/m/x"}, vram_mb=38000, gpu=gpu)
    mm._registry._specs[mid] = spec
    entry = LoadedModel(spec=spec, adapter=adapter, gpu_index=gpu, gpu_indices=[gpu])
    entry.loaded_at = time.monotonic() - 3600
    entry.last_used = time.monotonic() - 3600
    mm._models[mid] = entry
    mm._references.setdefault(mid, set())
    return adapter


async def _parked(mm, mid="v", calls=None) -> tuple[_SleepyAdapter, list[str]]:
    calls = [] if calls is None else calls
    adapter = _put(mm, mid, calls)
    assert await mm.yield_model(mid, "为 ComfyUI 渲染让出 GPU 1") is True
    assert mm.is_parked(mid)
    return adapter, calls


def _record_room_for_load(monkeypatch) -> list[str]:
    entered: list[str] = []

    @asynccontextmanager
    async def fake_room(manager, model_id, need_gb, cards):
        entered.append(model_id)
        yield

    monkeypatch.setattr(gpu_yield, "room_for_load", fake_room)
    return entered


async def _until(cond) -> None:
    """等到 cond() 为真;最多 1000 拍(回归时报错而不是挂死)。"""
    for _ in range(1000):
        if cond():
            return
        await asyncio.sleep(0)
    raise AssertionError("condition never became true")


def _factory(calls: list[str]):
    def make(spec):
        return _SleepyAdapter(calls, name="new")
    return make


# ---- 让位:休眠或照旧杀 ----


@pytest.mark.asyncio
async def test_yield_parks_sleep_capable_model(mm, ram):
    adapter, calls = await _parked(mm)
    assert calls == ["v.sleep"]
    assert mm.parked_model_ids() == ["v"]
    assert "v" not in mm._models
    assert adapter.is_loaded  # 进程还在,只是睡着


@pytest.mark.asyncio
async def test_parked_model_is_not_loaded(mm, ram):
    await _parked(mm)
    assert mm.is_loaded("v") is False
    assert mm.get_adapter("v") is None
    assert "v" not in mm.loaded_model_ids
    assert mm.held_gb(1) == 0.0
    assert await mm.idle_models_on(1) == []


@pytest.mark.asyncio
async def test_yield_kills_when_ram_is_short(mm, ram):
    ram["gb"] = 30.0  # < 26 + 16
    calls: list[str] = []
    _put(mm, "v", calls)
    assert await mm.yield_model("v", "r") is True
    assert calls == ["v.unload"]
    assert not mm.is_parked("v") and "v" not in mm._models


@pytest.mark.asyncio
async def test_repeat_sleep_only_needs_the_floor(mm, ram):
    """睡过一次的进程(sleep_ram_needed_gb == 0)只要可用内存过底线 16G 就再睡,不再要 26G 备份。"""
    ram["gb"] = 20.0
    calls: list[str] = []
    adapter = _put(mm, "v", calls)
    type(adapter).sleep_ram_needed_gb = property(lambda self: self._needed)
    try:
        adapter._needed = 0.0
        assert await mm.yield_model("v", "r") is True
        assert calls == ["v.sleep"] and mm.is_parked("v")
    finally:
        del type(adapter).sleep_ram_needed_gb


@pytest.mark.asyncio
async def test_yield_kills_when_sleep_fails(mm, ram):
    calls: list[str] = []
    adapter = _put(mm, "v", calls)
    adapter.sleep_error = RuntimeError("boom")
    assert await mm.yield_model("v", "r") is True
    assert calls == ["v.sleep", "v.unload"]
    assert not mm.is_parked("v") and "v" not in mm._models


@pytest.mark.asyncio
async def test_yield_kills_when_parking_disabled(mm, ram, monkeypatch):
    monkeypatch.setenv("NOUS_GPU_PARK_SECONDS", "0")
    calls: list[str] = []
    _put(mm, "v", calls)
    assert await mm.yield_model("v", "r") is True
    assert calls == ["v.unload"]
    assert not mm.is_parked("v")


@pytest.mark.asyncio
async def test_cancelled_sleep_kills_and_forgets(mm, ram):
    calls: list[str] = []
    adapter = _put(mm, "v", calls)
    gate = asyncio.Event()

    async def slow_sleep():
        calls.append("v.sleep")
        await gate.wait()

    adapter.sleep = slow_sleep
    task = asyncio.create_task(mm.yield_model("v", "r"))
    await _until(lambda: "v.sleep" in calls)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert calls == ["v.sleep", "v.unload"]
    assert "v" not in mm._models and not mm.is_parked("v")
    assert not mm._lock_for("v").locked()


@pytest.mark.asyncio
async def test_falling_asleep_model_is_not_served(mm, ram):
    """休眠开始前就摘出 _models:睡下去的这几秒里数据面 get_adapter / is_loaded 看不到它。"""
    calls: list[str] = []
    adapter = _put(mm, "v", calls)
    gate = asyncio.Event()

    async def slow_sleep():
        calls.append("v.sleep")
        await gate.wait()

    adapter.sleep = slow_sleep
    task = asyncio.create_task(mm.yield_model("v", "r"))
    await _until(lambda: "v.sleep" in calls)
    assert mm.get_adapter("v") is None
    assert not mm.is_loaded("v")
    assert "v" not in mm.loaded_model_ids
    gate.set()
    assert await task is True
    assert mm.is_parked("v")
    assert "已休眠" in (mm.yield_note("v") or "")


@pytest.mark.asyncio
async def test_discard_parked_does_not_wait_for_a_loading_model(mm, ram):
    """不在休眠里的模型锁被占(正在加载)→ discard_parked 立即 False,不等锁。"""
    lock = mm._lock_for("loading")
    await lock.acquire()
    try:
        async with asyncio.timeout(1):
            assert await mm.discard_parked("loading") is False
    finally:
        lock.release()


# ---- 加载:唤醒或冷启动 ----


@pytest.mark.asyncio
async def test_load_wakes_parked_model(mm, ram, monkeypatch):
    adapter, calls = await _parked(mm)
    entered = _record_room_for_load(monkeypatch)
    before = time.monotonic()
    await mm.load_model("v", adapter_factory=_factory(calls))
    assert entered == ["v"]
    assert calls == ["v.sleep", "v.wake_up"]
    assert mm.get_adapter("v") is adapter
    assert mm._models["v"].loaded_at >= before
    assert mm._models["v"].cards() == [1]
    assert "v" not in mm._yields
    assert not mm.is_parked("v")
    assert mm.yield_note("v") is None


@pytest.mark.asyncio
async def test_wake_failure_falls_back_to_cold_load(mm, ram, monkeypatch):
    adapter, calls = await _parked(mm)
    adapter.wake_error = RuntimeError("still sleeping")
    _record_room_for_load(monkeypatch)
    await mm.load_model("v", adapter_factory=_factory(calls))
    assert calls == ["v.sleep", "v.wake_up", "v.unload", "new.load"]
    assert mm.get_adapter("v").name == "new"
    assert not mm.is_parked("v")


@pytest.mark.asyncio
async def test_dead_parked_process_is_cold_loaded(mm, ram, monkeypatch):
    adapter, calls = await _parked(mm)
    adapter.alive = False
    _record_room_for_load(monkeypatch)
    await mm.load_model("v", adapter_factory=_factory(calls))
    assert calls == ["v.sleep", "v.unload", "new.load"]
    assert mm.get_adapter("v").name == "new"
    assert not mm.is_parked("v")


@pytest.mark.asyncio
async def test_cancelled_wake_kills_and_forgets(mm, ram, monkeypatch):
    adapter, calls = await _parked(mm)
    adapter.wake_gate = asyncio.Event()
    _record_room_for_load(monkeypatch)
    task = asyncio.create_task(mm.load_model("v", adapter_factory=_factory(calls)))
    await _until(lambda: "v.wake_up" in calls)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert calls == ["v.sleep", "v.wake_up", "v.unload"]
    assert "v" not in mm._models and not mm.is_parked("v")


# ---- 什么时候真的杀掉 ----


@pytest.mark.asyncio
async def test_unload_model_kills_parked(mm, ram):
    _adapter, calls = await _parked(mm)
    assert await mm.unload_model("v") is True
    assert calls == ["v.sleep", "v.unload"]
    assert not mm.is_parked("v")
    assert await mm.unload_model("v") is False


@pytest.mark.asyncio
async def test_discard_parked_on_card(mm, ram):
    calls: list[str] = []
    await _parked(mm, "a", calls)
    await _parked(mm, "b", calls)
    mm._parked["b"].gpu_index, mm._parked["b"].gpu_indices = 0, [0]
    assert await mm.discard_parked_on(1) == ["a"]
    assert mm.parked_model_ids() == ["b"]
    assert await mm.discard_parked("b") is True
    assert await mm.discard_parked("b") is False


@pytest.mark.asyncio
async def test_park_expiry(mm, ram, monkeypatch):
    monkeypatch.setenv("NOUS_GPU_PARK_SECONDS", "1800")
    calls: list[str] = []
    await _parked(mm, "old", calls)
    await _parked(mm, "young", calls)
    mm._parked["old"].parked_at = time.monotonic() - 1801
    mm._parked["young"].parked_at = time.monotonic() - 1000
    await mm.check_idle_models()
    assert "old.unload" in calls and "young.unload" not in calls
    assert mm.parked_model_ids() == ["young"]


@pytest.mark.asyncio
async def test_low_ram_kills_oldest_parked(mm, ram, monkeypatch):
    calls: list[str] = []
    await _parked(mm, "newer", calls)
    await _parked(mm, "older", calls)
    await _parked(mm, "newest", calls)
    now = time.monotonic()
    mm._parked["older"].parked_at = now - 300
    mm._parked["newer"].parked_at = now - 200
    mm._parked["newest"].parked_at = now - 100
    ram["gb"] = 10.0  # < 16

    orig_unload = _SleepyAdapter.unload

    def unload_frees_ram(self):
        orig_unload(self)
        ram["gb"] += 4.0  # 杀一个回来 4G:10 → 14(仍不够)→ 18(够了)

    monkeypatch.setattr(_SleepyAdapter, "unload", unload_frees_ram)
    await mm.check_idle_models()
    assert [c for c in calls if c.endswith(".unload")] == ["older.unload", "newer.unload"]
    assert mm.parked_model_ids() == ["newest"]


@pytest.mark.asyncio
async def test_check_idle_drops_dead_parked(mm, ram):
    adapter, calls = await _parked(mm)
    adapter.alive = False
    await mm.check_idle_models()
    assert calls == ["v.sleep", "v.unload"]
    assert not mm.is_parked("v")


@pytest.mark.asyncio
async def test_yield_note_for_parked(mm, ram):
    await _parked(mm)
    note = mm.yield_note("v")
    assert note.startswith("已休眠:为 ComfyUI 渲染让出 GPU 1 · ")
    assert note.endswith(",再次加载约几秒")
    assert await mm.discard_parked("v") is True
    plain = mm.yield_note("v")
    assert plain.startswith("为 ComfyUI 渲染让出 GPU 1 · ")
    assert "已休眠" not in plain and "再次加载" not in plain


@pytest.mark.asyncio
async def test_parked_process_keeps_its_pid_mapping(mm, ram):
    adapter, _ = await _parked(mm)
    adapter.pid = 4242
    assert mm.get_pid_map() == {4242: "v"}


# ---- 从加载路径 / 巡检杀休眠模型时绝不等模型锁(fix round 1)----


@pytest.mark.asyncio
async def test_discard_parked_on_skips_locked(mm, ram):
    """room_for_load 拿着别的模型锁 + 卡锁来杀休眠模型:被占的跳过,不等(否则与「拿着自己的
    模型锁、在等卡锁」的加载互相等死)。"""
    calls: list[str] = []
    await _parked(mm, "busy", calls)
    await _parked(mm, "free", calls)
    async with mm._lock_for("busy"):
        killed = await asyncio.wait_for(mm.discard_parked_on(1), 1)
    assert killed == ["free"]
    assert mm.parked_model_ids() == ["busy"]
    assert "busy.unload" not in calls


@pytest.mark.asyncio
async def test_discard_parked_on_skips_a_queued_lock(mm, ram):
    """锁刚放开、排队者还没跑:也算占着,不排到它后面。"""
    calls: list[str] = []
    await _parked(mm, "v", calls)
    lock = mm._lock_for("v")
    await lock.acquire()
    waiter = asyncio.create_task(lock.acquire())
    await asyncio.sleep(0)
    lock.release()
    try:
        assert await asyncio.wait_for(mm.discard_parked_on(1), 1) == []
        assert mm.is_parked("v")
    finally:
        await waiter
        lock.release()


@pytest.mark.asyncio
async def test_discard_parked_on_excludes_loading_model(mm, ram):
    calls: list[str] = []
    await _parked(mm, "loading", calls)
    await _parked(mm, "other", calls)
    assert await mm.discard_parked_on(1, exclude="loading") == ["other"]
    assert mm.parked_model_ids() == ["loading"]


@pytest.mark.asyncio
async def test_check_parked_skips_a_model_being_woken(mm, ram, monkeypatch):
    calls: list[str] = []
    adapter, _ = await _parked(mm, "v", calls)
    adapter.alive = False
    mm._parked["v"].parked_at = time.monotonic() - 99999
    ram["gb"] = 1.0
    async with mm._lock_for("v"):
        await asyncio.wait_for(mm.check_idle_models(), 1)
    assert mm.is_parked("v")
    assert "v.unload" not in calls


@pytest.mark.asyncio
async def test_wake_uses_the_current_registry_spec(mm, ram, monkeypatch):
    """休眠期间改了常驻 / TTL(registry 里换了 spec):唤醒后的条目带新 spec。"""
    _adapter, calls = await _parked(mm)
    new_spec = mm._registry._specs["v"].model_copy(update={"resident": True, "ttl_seconds": 7})
    mm._registry._specs["v"] = new_spec
    _record_room_for_load(monkeypatch)
    await mm.load_model("v", adapter_factory=_factory(calls))
    assert mm._models["v"].spec is new_spec
