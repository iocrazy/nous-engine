"""Lane 0: check_and_evict 改道到 model_manager.evict_lru 的回归测试。"""
import pytest

from src.services.gpu_monitor import check_and_evict


class _FakeModelManager:
    def __init__(self, parked_on: dict[int, list[str]] | None = None):
        self.evict_calls: list[int | None] = []
        self.parked_on = parked_on or {}
        self.discard_calls: list[int] = []

    async def discard_parked_on(self, card, *, exclude=None):
        self.discard_calls.append(card)
        return self.parked_on.pop(card, [])

    async def evict_lru(self, gpu_index=None):
        self.evict_calls.append(gpu_index)
        return None  # 没有可驱逐的模型


@pytest.mark.asyncio
async def test_check_and_evict_calls_model_manager_evict_lru(monkeypatch):
    """GPU 低显存时，check_and_evict 调 model_manager.evict_lru(该 GPU index)。"""
    monkeypatch.setattr(
        "src.services.gpu_monitor.poll_gpu_stats",
        lambda: [{"index": 0, "free_mb": 1024, "used_mb": 23000,
                  "total_mb": 24000, "utilization_pct": 50, "temperature": 60}],
    )
    fake_mgr = _FakeModelManager()
    await check_and_evict(fake_mgr, reserved_gb=4.0)
    assert fake_mgr.evict_calls == [0], "低显存 GPU 0 应触发 evict_lru(0)"


@pytest.mark.asyncio
async def test_check_and_evict_skips_healthy_gpu(monkeypatch):
    """显存充足时不驱逐。"""
    monkeypatch.setattr(
        "src.services.gpu_monitor.poll_gpu_stats",
        lambda: [{"index": 0, "free_mb": 20000, "used_mb": 4000,
                  "total_mb": 24000, "utilization_pct": 10, "temperature": 50}],
    )
    fake_mgr = _FakeModelManager()
    await check_and_evict(fake_mgr, reserved_gb=4.0)
    assert fake_mgr.evict_calls == [], "显存充足不应 evict"


def _stats(free_mb_seq):
    """poll_gpu_stats 替身:按调用次数返回 GPU 1 的 free_mb;记下是否要求跳过缓存。"""
    calls: list[bool] = []

    def poll(fresh=False):
        calls.append(fresh)
        free = free_mb_seq[min(len(calls) - 1, len(free_mb_seq) - 1)]
        return [{"index": 1, "free_mb": free, "used_mb": 90000, "total_mb": 97000,
                 "utilization_pct": 50, "temperature": 60}]
    return poll, calls


@pytest.mark.asyncio
async def test_parked_model_is_discarded_before_evicting(monkeypatch):
    """卡上显存低、有休眠的模型 → 先杀休眠的,重量够了就不驱逐已加载的。"""
    poll, calls = _stats([2048, 6000])
    monkeypatch.setattr("src.services.gpu_monitor.poll_gpu_stats", poll)
    fake_mgr = _FakeModelManager(parked_on={1: ["wemm"]})
    await check_and_evict(fake_mgr, reserved_gb=4.0)
    assert fake_mgr.discard_calls == [1]
    assert calls == [False, True]  # 重量跳过 2 秒缓存
    assert fake_mgr.evict_calls == []


@pytest.mark.asyncio
async def test_still_low_after_discarding_parked_evicts(monkeypatch):
    poll, _calls = _stats([1024, 2048])
    monkeypatch.setattr("src.services.gpu_monitor.poll_gpu_stats", poll)
    fake_mgr = _FakeModelManager(parked_on={1: ["wemm"]})
    await check_and_evict(fake_mgr, reserved_gb=4.0)
    assert fake_mgr.evict_calls == [1]


@pytest.mark.asyncio
async def test_check_and_evict_with_real_manager_kills_parked_not_loaded(monkeypatch):
    """真 ModelManager:休眠的进程被杀,已加载的那个不被 evict_lru 强制卸载。"""
    from src.services.gpu_allocator import GPUAllocator
    from src.services.inference.registry import ModelRegistry
    from src.services.model_manager import ModelManager, ParkedModel
    from tests.test_gpu_yield_park import _FakeAdapter, _put, _spec

    class _Registry(ModelRegistry):
        def __init__(self):
            self._config_path = ""
            self._specs = {}

    poll, _calls = _stats([2048, 6000])
    monkeypatch.setattr("src.services.gpu_monitor.poll_gpu_stats", poll)
    mm = ModelManager(registry=_Registry(), allocator=GPUAllocator())
    trace: list[str] = []
    mm._parked["wemm"] = ParkedModel(spec=_spec("wemm", 1), adapter=_FakeAdapter(trace, "wemm"),
                                     gpu_index=1, gpu_indices=[1])
    _put(mm, "drama", trace)
    await check_and_evict(mm, reserved_gb=4.0)
    assert trace == ["wemm.unload"]
    assert mm.is_loaded("drama") and not mm.is_parked("wemm")
