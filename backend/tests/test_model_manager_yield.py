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

    def __init__(self, active: int | None = 0, *, frees_gpu: bool = True):
        self._model = object()
        self._active = active
        self.unload_frees_gpu = frees_gpu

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
         stashed: bool = False, loaded_at: float | None = None,
         frees_gpu: bool = True) -> _FakeAdapter:
    adapter = _FakeAdapter(active, frees_gpu=frees_gpu)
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
    now = time.monotonic()  # 相对现在:CI 机器刚开机时 monotonic 很小,写死的绝对值会被当成「刚用过」
    _put(mm, "a", gpu=1, last_used=now - 900)
    _put(mm, "b", gpu=1, last_used=now - 950)
    _put(mm, "c", gpu=0, last_used=now - 990)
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


def test_load_wait_seconds_only_in_waiting_phases(mm):
    assert mm.load_wait_seconds("a") is None
    assert mm.load_phase("a") is None
    mm.set_load_phase("a", "waiting_render")
    mm._load_phase_since["a"] = time.monotonic() - 12.4
    assert mm.load_phase("a") == "waiting_render"
    assert mm.load_wait_seconds("a") == 12
    mm.set_load_phase("a", "making_room")
    assert mm.load_wait_seconds("a") is None
    mm.set_load_phase("a", None)
    assert mm.load_phase("a") is None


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


async def _swap_client(adapter, transport: httpx.MockTransport) -> None:
    """换掉适配器的 httpx client,先关掉旧的(构造时建的那个也算),不泄漏连接池。"""
    old = adapter._client
    adapter._client = httpx.AsyncClient(transport=transport)
    if old is not None:
        await old.aclose()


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

    await _swap_client(adapter, httpx.MockTransport(ok))
    assert await adapter.active_requests() == 3
    assert seen == ["http://localhost:18123/metrics"]

    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    await _swap_client(adapter, httpx.MockTransport(down))
    assert await adapter.active_requests() is None
    await adapter._client.aclose()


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
    await _swap_client(
        adapter, httpx.MockTransport(lambda r: httpx.Response(200, text=body)))
    assert await adapter.active_requests() is None
    await _swap_client(
        adapter, httpx.MockTransport(lambda r: httpx.Response(200, text="")))
    assert await adapter.active_requests() is None
    await adapter._client.aclose()


def test_yield_note_names_the_day_when_it_was_not_today(mm, monkeypatch):
    """今天让的只写 HH:MM;更早的写 MM-DD HH:MM,免得把昨天的让位读成今天的。

    「现在」钉在本地某天正午:测试跑在零点前后也不会把「今天」读成昨天。"""
    noon = time.localtime()
    now = time.mktime((noon.tm_year, noon.tm_mon, noon.tm_mday, 12, 0, 0, 0, 0, -1))
    monkeypatch.setattr(time, "time", lambda: now)
    mm._yields["today"] = ("为 ComfyUI 渲染让出 GPU 1", now)
    mm._yields["earlier"] = ("为 ComfyUI 渲染让出 GPU 1", now - 2 * 86400)
    assert mm.yield_note("today") == (
        f"为 ComfyUI 渲染让出 GPU 1 · {time.strftime('%H:%M', time.localtime(now))}")
    then = time.localtime(now - 2 * 86400)
    assert mm.yield_note("earlier") == (
        f"为 ComfyUI 渲染让出 GPU 1 · {time.strftime('%m-%d %H:%M', then)}")


# ---------------------------------------------------------------------------
# 跟进(plan 2026-12-19 Task 1):更准的「在忙」信号、忙卡失败不记账
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_adapters_that_only_disconnect_are_never_idle(mm):
    """unload 只断连接、不停进程的适配器卸了也腾不出显存:闲了一小时也不在名单里。"""
    _put(mm, "external", frees_gpu=False, active=0)
    _put(mm, "external_unknown", frees_gpu=False, active=None)
    _put(mm, "owned", frees_gpu=True, active=0)
    assert await mm.idle_models_on(1) == ["owned"]
    assert await mm.yield_model("external", "x") is False
    assert mm.is_loaded("external")


def test_which_adapters_free_the_gpu_on_unload():
    from src.services.inference.llm_basalt import ManagedBasaltAdapter
    from src.services.inference.llm_strata import ManagedStrataAdapter, StrataAdapter
    from src.services.inference.local_chat import LocalChatAdapter
    from src.services.inference.tts_fish import FishSpeechAdapter

    assert InferenceAdapter.unload_frees_gpu is True
    assert LocalChatAdapter.unload_frees_gpu is False
    assert StrataAdapter.unload_frees_gpu is False
    assert ManagedStrataAdapter.unload_frees_gpu is True
    assert ManagedBasaltAdapter.unload_frees_gpu is True  # unload 停它的 systemd 实例
    assert FishSpeechAdapter.unload_frees_gpu is True


@pytest.mark.asyncio
async def test_vllm_frees_the_gpu_only_when_it_runs_the_process():
    from unittest.mock import MagicMock

    own = VLLMAdapter(paths={"main": "/m/x"}, vllm_port=18123)
    own._process = MagicMock()
    assert own.unload_frees_gpu is True

    adopted = VLLMAdapter(paths={"main": "/m/x"}, vllm_port=18124)
    adopted._adopted_pid = 4242
    assert adopted.unload_frees_gpu is True

    external = VLLMAdapter(paths={"main": "/m/x"}, vllm_port=18125)
    external._managed = False  # load() 连上了别人起的 vLLM
    assert external.unload_frees_gpu is False

    for a in (own, adopted, external):
        await a._client.aclose()


def _spec(mid: str) -> ModelSpec:
    return ModelSpec(id=mid, model_type="llm", adapter_class="fake",
                     paths={"main": "/m/x"}, vram_mb=0)


@pytest.mark.asyncio
async def test_busy_errors_are_not_remembered(mm, monkeypatch):
    """卡忙(等 ComfyUI 超时 / 腾完仍不够)是暂时的:照样抛给调用方,但不记进 _load_failures,
    下一次调用重新尝试加载 —— 不像真加载失败那样一直报同一个错。"""
    from src.services.model_manager import GpuBusyError

    mm._registry._specs["a"] = _spec("a")
    calls: list[str] = []

    async def busy_load(model_id, adapter_factory=None):
        calls.append(model_id)
        raise GpuBusyError(model_id, "等 ComfyUI 渲染结束超过 600 秒,没有加载")

    monkeypatch.setattr(mm, "load_model", busy_load)
    for getter in (mm.get_loaded_adapter, mm.get_or_load):
        for _ in range(2):
            with pytest.raises(GpuBusyError, match="超过 600 秒"):
                await getter("a")
            assert "a" not in mm._load_failures
    assert calls == ["a"] * 4


def test_gpu_busy_error_is_a_load_error():
    from src.errors import ModelLoadError
    from src.services.model_manager import GpuBusyError

    err = GpuBusyError("a", "GPU 1 忙")
    assert isinstance(err, ModelLoadError)
    assert err.http_status == 503
    assert "GPU 1 忙" in str(err)


@pytest.mark.asyncio
async def test_real_load_failures_are_still_remembered(mm, monkeypatch):
    mm._registry._specs["a"] = _spec("a")

    async def broken_load(model_id, adapter_factory=None):
        raise RuntimeError("boom")

    monkeypatch.setattr(mm, "load_model", broken_load)
    from src.errors import ModelLoadError

    with pytest.raises(ModelLoadError):
        await mm.get_loaded_adapter("a")
    assert "a" in mm._load_failures


@pytest.mark.asyncio
async def test_cancelled_unload_does_not_leave_a_stale_entry(mm):
    """adapter.unload 在线程里跑时调用方被取消:线程照样把适配器卸掉,_models 里的条目也得摘掉,
    不留一个指向已卸载适配器的条目(get_adapter 会把它交给下一个请求)。"""
    import asyncio
    import threading

    started = threading.Event()
    release = threading.Event()
    adapter = _put(mm, "a")

    def slow_unload():
        started.set()
        release.wait(5)
        adapter._model = None

    adapter.unload = slow_unload
    task = asyncio.create_task(mm.unload_model("a"))
    assert await asyncio.to_thread(started.wait, 5)
    task.cancel()
    await asyncio.sleep(0.05)
    try:
        assert "a" not in mm._models
        assert mm.get_adapter("a") is None
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert "a" not in mm._models


@pytest.mark.asyncio
async def test_a_cancelled_unload_holds_the_model_lock_until_the_thread_ends(mm):
    """被取消的卸载仍拿着模型锁等线程跑完:同一模型的重新加载要等旧进程真的退出才开始。"""
    import asyncio
    import threading

    started = threading.Event()
    release = threading.Event()
    order: list[str] = []
    adapter = _put(mm, "a")

    def slow_unload():
        started.set()
        release.wait(5)
        order.append("unload done")

    adapter.unload = slow_unload
    mm._registry._specs["a"] = ModelSpec(id="a", model_type="llm", adapter_class="fake",
                                         paths={"main": "/m/x"}, vram_mb=0)

    class _Loading(_FakeAdapter):
        async def load(self, device):
            order.append("load")
            self._model = object()

    unloading = asyncio.create_task(mm.unload_model("a"))
    assert await asyncio.to_thread(started.wait, 5)
    unloading.cancel()
    await asyncio.sleep(0.05)
    loading = asyncio.create_task(mm.load_model("a", adapter_factory=lambda s: _Loading()))
    await asyncio.sleep(0.1)
    assert order == []  # 加载还在等模型锁
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await unloading
    await loading
    assert order == ["unload done", "load"]
    assert mm.is_loaded("a")


@pytest.mark.asyncio
async def test_a_cancelled_unload_whose_thread_fails_still_ends_cancelled(mm, caplog):
    """被取消后线程才抛错:任务仍以 CancelledError 结束(不是线程的异常),错误记日志,
    模型锁在线程结束后才释放。"""
    import asyncio
    import logging
    import threading

    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    adapter = _put(mm, "a")

    def failing_unload():
        started.set()
        release.wait(5)
        finished.set()
        raise RuntimeError("kill failed")

    adapter.unload = failing_unload
    with caplog.at_level(logging.ERROR, logger="src.services.model_manager"):
        task = asyncio.create_task(mm.unload_model("a"))
        assert await asyncio.to_thread(started.wait, 5)
        task.cancel()
        await asyncio.sleep(0.05)
        task.cancel()  # 等待期间再被取消一次也照样等
        await asyncio.sleep(0.05)
        assert mm._lock_for("a").locked()
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert finished.is_set()
    assert not mm._lock_for("a").locked()
    assert any("kill failed" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_idle_probes_run_concurrently(mm):
    """各模型的 active_requests 同时问,不一个个排队(每个最多 2 秒,卡上模型多了会很慢)。"""
    import asyncio

    for mid in ("a", "b"):
        adapter = _put(mm, mid)

        async def slow(_a=adapter) -> int:
            await asyncio.sleep(0.5)
            return 0

        adapter.active_requests = slow
    t0 = time.monotonic()
    assert sorted(await mm.idle_models_on(1)) == ["a", "b"]
    assert time.monotonic() - t0 < 0.9


@pytest.mark.asyncio
async def test_an_activity_probe_that_hangs_counts_as_unknown(mm, monkeypatch):
    import asyncio

    monkeypatch.setattr(ModelManager, "ACTIVITY_PROBE_TIMEOUT_SECONDS", 0.1)
    now = time.monotonic()
    recent = _put(mm, "recent", last_used=now - 120)
    old = _put(mm, "old", last_used=now - 3600)

    async def hang() -> int:
        await asyncio.sleep(10)
        return 0

    recent.active_requests = hang
    old.active_requests = hang
    # 报不了 → 退回 UNKNOWN_ACTIVITY_GRACE_SECONDS:两分钟前用过的不让,一小时前的让。
    assert await mm.idle_models_on(1) == ["old"]


# ---------------------------------------------------------------- 画布节点标记在用


class _CanvasAdapter(_FakeAdapter):
    """推理期间记下 manager 认不认为它在用;`fail=True` 时推理中途抛错。"""

    def __init__(self, mm: ModelManager, mid: str, *, fail: bool = False):
        super().__init__(0)
        self._mm = mm
        self._mid = mid
        self._fail = fail
        self.seen_in_use: list[bool] = []

    async def infer(self, req):
        from src.services.inference.base import InferenceResult, UsageMeter

        self.seen_in_use.append(self._mm.is_in_use(self._mid))
        if self._fail:
            raise RuntimeError("boom")
        return InferenceResult(
            media_type="audio/wav", data=b"RIFF", usage=UsageMeter(latency_ms=0),
            metadata={"sample_rate": 44100, "duration_seconds": 1.0, "format": "wav",
                      "raw": {"choices": [{"message": {"content": "hi"}}]}})

    async def infer_stream(self, req):
        from src.services.inference.base import StreamEvent

        self.seen_in_use.append(self._mm.is_in_use(self._mid))
        yield StreamEvent(type="delta", payload={"content": "h"})
        self.seen_in_use.append(self._mm.is_in_use(self._mid))
        if self._fail:
            raise RuntimeError("stream broke")
        yield StreamEvent(type="done", payload={"usage": None})


def _canvas(mm: ModelManager, monkeypatch, mid: str, *, fail: bool = False) -> _CanvasAdapter:
    from src.services import workflow_executor as we

    adapter = _CanvasAdapter(mm, mid, fail=fail)
    _put(mm, mid)
    mm._models[mid].adapter = adapter
    monkeypatch.setattr(we, "_model_manager", mm)
    return adapter


@pytest.mark.asyncio
@pytest.mark.parametrize("fail", [False, True])
async def test_canvas_nodes_mark_the_model_in_use(mm, monkeypatch, fail):
    """画布的 audio / llm 节点推理期间(含流式全过程)模型算在用,结束或出错后不再算。"""
    from src.services.nodes.audio import TTSEngineNode
    from src.services.nodes.llm import LLMNode

    tts = _canvas(mm, monkeypatch, "tts", fail=fail)
    llm = _canvas(mm, monkeypatch, "chat", fail=fail)

    async def run(coro):
        if fail:
            with pytest.raises(Exception):  # noqa: B017 — 节点各自包装错误类型
                await coro
        else:
            await coro

    await run(TTSEngineNode().invoke({"engine": "tts"}, {"text": "你好"}))
    assert tts.seen_in_use == [True]
    assert not mm.is_in_use("tts")

    await run(LLMNode().invoke({"model_key": "chat"}, {"prompt": "hi"}))
    assert llm.seen_in_use == [True]
    assert not mm.is_in_use("chat")

    tokens: list[str] = []

    async def on_token(t: str) -> None:
        tokens.append(t)
        assert mm.is_in_use("chat")

    await run(LLMNode().stream({"model_key": "chat"}, {"prompt": "hi"}, on_token))
    assert llm.seen_in_use == [True, True, True]
    assert tokens == ["h"]
    assert not mm.is_in_use("chat")


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["full", "timeout"])
async def test_canvas_busy_errors_hide_other_models(mm, monkeypatch, caplog, kind):
    """画布任务的错误会经 /v1/predictions 交给 API key 调用方:卡忙的完整原因点名 GPU 上别的模型和
    显存数字,节点只报是哪一类;完整原因留在日志里。"""
    from src.errors import GpuBusyError
    from src.services import workflow_executor as we
    from src.services.nodes.audio import TTSEngineNode
    from src.services.nodes.llm import LLMNode

    secret = "GPU 1 腾完仍只剩 27.6G(要 43.0G);这张卡上的引擎模型正忙,没有让位:secret_model"

    async def busy(model_id, *a, **k):
        raise GpuBusyError(model_id, secret, kind=kind)

    monkeypatch.setattr(mm, "get_loaded_adapter", busy)
    monkeypatch.setattr(we, "_model_manager", mm)

    async def on_token(t: str) -> None:  # pragma: no cover
        pass

    for coro in (TTSEngineNode().invoke({"engine": "tts"}, {"text": "你好"}),
                 LLMNode().invoke({"model_key": "chat"}, {"prompt": "hi"}),
                 LLMNode().stream({"model_key": "chat"}, {"prompt": "hi"}, on_token)):
        with pytest.raises(Exception) as info:
            await coro
        msg = str(info.value)
        assert "secret_model" not in msg and "27.6G" not in msg, msg
        assert ("超时" in msg) == (kind == "timeout"), msg
        assert "GPU" in msg
    assert "secret_model" in caplog.text


def _auto_spec(mid: str, vram_mb: int) -> ModelSpec:
    return ModelSpec(id=mid, model_type="llm", adapter_class="fake",
                     paths={"main": "/m/x"}, vram_mb=vram_mb)


def _two_cards():
    return [
        {"index": 0, "free_mb": 8000, "total_mb": 72000, "used_mb": 64000},
        {"index": 1, "free_mb": 60000, "total_mb": 96000, "used_mb": 36000},
    ]


def test_auto_placement_skips_the_comfyui_card(monkeypatch):
    """没写 gpu 的模型不会被自动放到和 ComfyUI 共用的卡上:那张卡的加载要排队、要请 ComfyUI 让位,
    只有显式钉到它上面的模型走这条路。"""
    from src.errors import ModelLoadError

    monkeypatch.setenv("NOUS_COMFY_GPU", "1")
    mm = ModelManager(registry=_EmptyRegistry(), allocator=GPUAllocator(poll_fn=_two_cards))
    mm.coordinate_with_comfy = True
    assert mm._resolve_placement("small", _auto_spec("small", 4000)).gpu_indices == [0]
    with pytest.raises(ModelLoadError) as info:
        mm._resolve_placement("big", _auto_spec("big", 20000))
    assert "gpu: 1" in str(info.value)
    assert 1 not in mm._allocator._pending
    with pytest.raises(ModelLoadError, match="gpu: 1"):  # 连 GPU 1 也放不下:同样说清楚,不无卡起动
        mm._resolve_placement("huge", _auto_spec("huge", 90000))


def test_runner_auto_placement_skips_the_comfyui_card(monkeypatch, tmp_path):
    """runner 子进程不参与让位,但自动选卡同样不选 ComfyUI 那张:组内放不下就报错,不溢出到 GPU 1。"""
    from src.errors import ModelLoadError
    from src.runner.runner_modelmanager import build_runner_model_manager

    monkeypatch.setenv("NOUS_COMFY_GPU", "1")
    monkeypatch.setattr(
        "src.runner.runner_modelmanager.GPUAllocator",
        lambda preferred_gpus=None: GPUAllocator(poll_fn=_two_cards, preferred_gpus=preferred_gpus),
    )
    empty_yaml = tmp_path / "models.yaml"
    empty_yaml.write_text("models: []\n")
    mm = build_runner_model_manager("tts", [0], models_yaml_path=str(empty_yaml))
    assert not mm.coordinate_with_comfy
    assert mm._resolve_placement("small", _auto_spec("small", 4000)).gpu_indices == [0]
    with pytest.raises(ModelLoadError, match="gpu: 1"):
        mm._resolve_placement("big", _auto_spec("big", 20000))


def test_auto_placement_unchanged_without_coordination(monkeypatch):
    monkeypatch.setenv("NOUS_COMFY_GPU", "1")
    mm = ModelManager(registry=_EmptyRegistry(), allocator=GPUAllocator(poll_fn=_two_cards))
    assert mm._resolve_placement("big", _auto_spec("big", 20000)).gpu_indices == [1]
