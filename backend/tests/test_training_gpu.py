"""训练上卡前请闲着的 ComfyUI 释放显存(services/training_gpu.py)。"""
from unittest.mock import AsyncMock

import httpx
import pytest

from src.services import training_gpu as tg

UUID = "GPU-train"


class FakeComfy:
    def __init__(self, health=None, fail=None):
        self._health = {"online": True, "queue_depth": 0} if health is None else health
        self._fail = fail

    async def health(self):
        if isinstance(self._health, Exception):
            raise self._health
        return self._health


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(tg, "_last_asked", None)
    monkeypatch.setenv("NOUS_COMFY_GPU", "1")
    monkeypatch.setattr(tg, "_card_uuid", AsyncMock(return_value=UUID))


def use(monkeypatch, comfy, free=None):
    monkeypatch.setattr(tg, "get_comfy_client", lambda: comfy)
    free = free or AsyncMock(return_value={"ok": True, "settled": True, "freed_bytes": 30 * 1024**3})
    monkeypatch.setattr(tg, "free_and_settle", free)
    return free


@pytest.mark.asyncio
async def test_idle_comfy_on_the_training_card_is_asked_to_free(monkeypatch):
    free = use(monkeypatch, FakeComfy())
    assert await tg.ask_comfy_to_free(UUID) is True
    free.assert_awaited_once()
    tg._card_uuid.assert_awaited_once_with(1)


@pytest.mark.asyncio
async def test_rendering_comfy_is_left_alone(monkeypatch):
    free = use(monkeypatch, FakeComfy({"online": True, "queue_depth": 2}))
    assert await tg.ask_comfy_to_free(UUID) is False
    free.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("health", [{"online": False}, httpx.ConnectError("down")])
async def test_offline_comfy_is_not_asked(monkeypatch, health):
    free = use(monkeypatch, FakeComfy(health))
    assert await tg.ask_comfy_to_free(UUID) is False
    free.assert_not_awaited()


@pytest.mark.asyncio
async def test_other_card_or_yield_off_is_not_asked(monkeypatch):
    free = use(monkeypatch, FakeComfy())
    assert await tg.ask_comfy_to_free("GPU-other") is False
    monkeypatch.setenv("NOUS_COMFY_GPU", "")
    assert await tg.ask_comfy_to_free(UUID) is False
    free.assert_not_awaited()


@pytest.mark.asyncio
async def test_asks_at_most_once_a_minute(monkeypatch):
    free = use(monkeypatch, FakeComfy())
    clock = [1000.0]
    monkeypatch.setattr(tg.time, "monotonic", lambda: clock[0])
    assert await tg.ask_comfy_to_free(UUID) is True
    clock[0] += tg.RETRY_SECONDS - 1
    assert await tg.ask_comfy_to_free(UUID) is False
    clock[0] += 2
    assert await tg.ask_comfy_to_free(UUID) is True
    assert free.await_count == 2


@pytest.mark.asyncio
async def test_free_failure_keeps_the_job_queued(monkeypatch):
    use(monkeypatch, FakeComfy(), AsyncMock(side_effect=httpx.ReadTimeout("slow")))
    assert await tg.ask_comfy_to_free(UUID) is False
