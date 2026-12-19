"""ModelManager 判断「闲着」并让位(spec 2026-12-18 gpu1-yield,Task 1)。

沿用 test_model_manager_in_use.py 的替身:空 registry + 假 adapter,直接塞 LoadedModel。
不起真推理、不碰 GPU;vLLM `/metrics` 用 httpx.MockTransport 替身。
"""
from __future__ import annotations

import time

import httpx
import pytest

from src.services.gpu_allocator import GPUAllocator
from src.services.inference.base import InferenceAdapter
from src.services.inference.llm_vllm import VLLMAdapter
from src.services.inference.registry import ModelRegistry, ModelSpec
from src.services.model_manager import LoadedModel, ModelManager


class _EmptyRegistry(ModelRegistry):
    def __init__(self):
        self._config_path = ""
        self._specs = {}


class _FakeAdapter(InferenceAdapter):
    modality = None
    estimated_vram_mb = 0

    def __init__(self, active: int | None = 0):
        self._model = object()
        self._active = active

    async def load(self, device):  # pragma: no cover
        self._model = object()

    async def infer(self, req):  # pragma: no cover
        raise NotImplementedError

    def unload(self):
        self._model = None

    async def active_requests(self) -> int | None:
        return self._active


def _put(mm: ModelManager, mid: str, *, gpu: int = 1, last_used: float | None = None,
         active: int | None = 0, resident: bool = False, vram_mb: int = 1000,
         stashed: bool = False, loaded_at: float | None = None) -> _FakeAdapter:
    adapter = _FakeAdapter(active)
    spec = ModelSpec(id=mid, model_type="llm", adapter_class="fake",
                     paths={"main": "/m/x"}, vram_mb=vram_mb, resident=resident)
    entry = LoadedModel(spec=spec, adapter=adapter, gpu_index=gpu, stashed=stashed)
    # 默认早已加载完(过了 IDLE_GRACE_SECONDS),否则刚加载的保护期会让它不算闲着。
    entry.loaded_at = time.monotonic() - 3600 if loaded_at is None else loaded_at
    # 默认早已用过(过了 IDLE_GRACE_SECONDS / UNKNOWN_ACTIVITY_GRACE_SECONDS)。
    entry.last_used = time.monotonic() - 3600 if last_used is None else last_used
    mm._models[mid] = entry
    mm._references.setdefault(mid, set())
    return adapter


@pytest.fixture
def mm():
    return ModelManager(registry=_EmptyRegistry(), allocator=GPUAllocator())


@pytest.mark.asyncio
async def test_idle_models_are_listed_oldest_first(mm):
    _put(mm, "a", gpu=1, last_used=100)
    _put(mm, "b", gpu=1, last_used=50)
    _put(mm, "c", gpu=0, last_used=10)
    assert await mm.idle_models_on(1) == ["b", "a"]


@pytest.mark.asyncio
async def test_busy_models_are_not_idle(mm):
    _put(mm, "resident", resident=True)
    _put(mm, "referenced")
    mm.add_reference("referenced", "wf-1")
    in_use = _put(mm, "in_use")
    mm.mark_adapter_in_use(in_use)
    _put(mm, "stashed", stashed=True)
    _put(mm, "serving", active=2)
    _put(mm, "free")
    assert await mm.idle_models_on(1) == ["free"]


@pytest.mark.asyncio
async def test_model_whose_lock_is_held_is_not_idle(mm):
    """锁被占 = 正在加载/卸载,不算闲着。"""
    _put(mm, "a")
    async with mm._lock_for("a"):
        assert await mm.idle_models_on(1) == []


@pytest.mark.asyncio
async def test_unknown_activity_falls_back_to_a_long_last_used_grace(mm):
    """引擎报不了在处理几个请求(Strata / Fish Drama 3)时,last_used 是请求**开始**时记的:
    一次超过 60 秒的生成仍在跑。所以要 last_used 早于 UNKNOWN_ACTIVITY_GRACE_SECONDS(600)。"""
    now = time.monotonic()
    _put(mm, "recent", active=None, last_used=now - 30)
    _put(mm, "long_generation", active=None, last_used=now - 120)
    _put(mm, "old", active=None, last_used=now - 700)
    assert mm.UNKNOWN_ACTIVITY_GRACE_SECONDS == 600.0
    assert await mm.idle_models_on(1) == ["old"]


@pytest.mark.asyncio
async def test_zero_active_requests_still_needs_a_quiet_minute(mm):
    """vLLM 只在请求进了调度器才计数:还在接收/解码/分词的大请求(base64 视频)读出来是 0。
    所以报 0 也要 last_used 早于 IDLE_GRACE_SECONDS(60)才算闲着。"""
    now = time.monotonic()
    _put(mm, "just_called", active=0, last_used=now - 10)
    _put(mm, "quiet", active=0, last_used=now - 90)
    assert mm.IDLE_GRACE_SECONDS == 60.0
    assert await mm.idle_models_on(1) == ["quiet"]
    assert await mm.yield_model("just_called", "x") is False
    assert mm.is_loaded("just_called")


@pytest.mark.asyncio
async def test_a_freshly_loaded_model_is_never_idle(mm):
    """刚加载不到 IDLE_GRACE_SECONDS 的模型不算闲着(哪怕引擎报 0 个请求):
    否则下一次 GPU 1 加载或渲染会在调用方用上它之前就把它让掉。"""
    now = time.monotonic()
    _put(mm, "fresh", active=0, loaded_at=now - 10)
    _put(mm, "settled", active=0, loaded_at=now - 90)
    _put(mm, "fresh_unknown", active=None, loaded_at=now - 10, last_used=now - 600)
    assert await mm.idle_models_on(1) == ["settled"]
    assert await mm.yield_model("fresh", "x") is False
    assert mm.is_loaded("fresh")


@pytest.mark.asyncio
async def test_yield_skips_a_model_whose_lock_is_held(mm):
    _put(mm, "a")
    async with mm._lock_for("a"):
        assert await mm.yield_model("a", "x") is False
    assert mm.is_loaded("a")


@pytest.mark.asyncio
async def test_yield_refuses_a_busy_model(mm):
    _put(mm, "a", active=1)
    assert await mm.yield_model("a", "x") is False
    assert mm.is_loaded("a")
    assert mm.yield_note("a") is None


@pytest.mark.asyncio
async def test_yield_unloads_and_leaves_a_note(mm):
    _put(mm, "a")
    calls: list[int] = []
    mm.on_state_change = lambda: calls.append(1)
    assert await mm.yield_model("a", "为 ComfyUI 渲染让出 GPU 1") is True
    assert not mm.is_loaded("a")
    note = mm.yield_note("a")
    assert note is not None and note.startswith("为 ComfyUI 渲染让出 GPU 1 · ")
    assert len(note.rsplit(" · ", 1)[1]) == 5  # HH:MM
    assert calls == [1]


@pytest.mark.asyncio
async def test_successful_load_clears_the_yield_note(mm):
    spec = ModelSpec(id="a", model_type="llm", adapter_class="fake",
                     paths={"main": "/m/x"}, vram_mb=0)
    mm._registry._specs["a"] = spec
    mm._yields["a"] = ("为 ComfyUI 渲染让出 GPU 1", time.time())
    await mm.load_model("a", adapter_factory=lambda s: _FakeAdapter())
    assert mm.is_loaded("a")
    assert mm.yield_note("a") is None


def test_held_gb_sums_models_on_the_card(mm):
    _put(mm, "a", gpu=1, vram_mb=38912)
    _put(mm, "b", gpu=1, vram_mb=44000)
    _put(mm, "c", gpu=0, vram_mb=9000)
    _put(mm, "s", gpu=1, vram_mb=5000, stashed=True)
    assert mm.held_gb(1) == pytest.approx((38912 + 44000) / 1024)


def test_load_wait_seconds(mm):
    assert mm.load_wait_seconds("a") is None
    mm._load_waits["a"] = time.monotonic() - 12.4
    assert mm.load_wait_seconds("a") == 12


def test_defaults(mm):
    assert mm.coordinate_with_comfy is False
    assert mm.on_state_change is None


@pytest.mark.asyncio
async def test_base_adapter_reports_unknown_activity():
    class _Plain(InferenceAdapter):
        async def load(self, device):  # pragma: no cover
            pass

        async def infer(self, req):  # pragma: no cover
            raise NotImplementedError

    assert await _Plain(paths={}).active_requests() is None


_METRICS = """\
# HELP vllm:num_requests_running Number of requests in model execution batches.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="x"} 1.0
# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{engine="0",model_name="x"} 2.0
vllm:kv_cache_usage_perc{engine="0",model_name="x"} 0.5
"""


@pytest.mark.asyncio
async def test_vllm_active_requests_reads_metrics():
    adapter = VLLMAdapter(paths={"main": "/m/x"}, vllm_port=18123)
    seen: list[str] = []

    def ok(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(200, text=_METRICS)

    adapter._client = httpx.AsyncClient(transport=httpx.MockTransport(ok))
    assert await adapter.active_requests() == 3
    assert seen == ["http://localhost:18123/metrics"]

    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    adapter._client = httpx.AsyncClient(transport=httpx.MockTransport(down))
    assert await adapter.active_requests() is None


@pytest.mark.asyncio
async def test_vllm_active_requests_without_base_url_is_unknown():
    adapter = VLLMAdapter(paths={"main": "/m/x"})
    assert adapter.base_url is None
    assert await adapter.active_requests() is None


@pytest.mark.asyncio
async def test_yield_refuses_when_someone_is_queued_for_the_lock(mm):
    """release() 之后同一拍:locked() 已是 False,但被唤醒的排队者还没跑。此时 yield_model
    若去 acquire 会排在它后面等 —— 正是加载方向拿着模型锁等渲染锁的死锁形状。必须立即 False。"""
    import asyncio

    _put(mm, "a")
    lock = mm._lock_for("a")
    await lock.acquire()
    hold = asyncio.Event()

    async def queued_loader():
        async with lock:
            await hold.wait()

    task = asyncio.create_task(queued_loader())
    await asyncio.sleep(0)  # 让它排进 _waiters
    lock.release()
    assert not lock.locked()
    try:
        assert await asyncio.wait_for(mm.yield_model("a", "x"), timeout=0.5) is False
    finally:
        hold.set()
        await task
    assert mm.is_loaded("a")


@pytest.mark.asyncio
async def test_vllm_active_requests_without_matching_samples_is_unknown():
    """200 但没有 running/waiting 样本(升级改名、空 body)→ None,不能当成 0(= 确定闲着)。"""
    adapter = VLLMAdapter(paths={"main": "/m/x"}, vllm_port=18123)
    body = 'vllm:kv_cache_usage_perc{model_name="x"} 0.5\n'
    adapter._client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, text=body)))
    assert await adapter.active_requests() is None
    adapter._client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, text="")))
    assert await adapter.active_requests() is None


def test_yield_note_names_the_day_when_it_was_not_today(mm):
    """今天让的只写 HH:MM;更早的写 MM-DD HH:MM,免得把昨天的让位读成今天的。"""
    now = time.time()
    mm._yields["today"] = ("为 ComfyUI 渲染让出 GPU 1", now)
    mm._yields["earlier"] = ("为 ComfyUI 渲染让出 GPU 1", now - 2 * 86400)
    assert mm.yield_note("today") == (
        f"为 ComfyUI 渲染让出 GPU 1 · {time.strftime('%H:%M', time.localtime(now))}")
    then = time.localtime(now - 2 * 86400)
    assert mm.yield_note("earlier") == (
        f"为 ComfyUI 渲染让出 GPU 1 · {time.strftime('%m-%d %H:%M', then)}")
