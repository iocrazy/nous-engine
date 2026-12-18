"""POST /v1/shot-boundaries —— 原始帧进、每帧切点概率出。

鉴权 / grant / 配额 / 未加载 503 走与 /v1/rerank 相同的公共层;上游是 ShotBoundaryAdapter
子进程的 /v1/probabilities(这里用 patched httpx 假扮,回体是真实形状:小端 float32 字节)。
"""
from __future__ import annotations

import asyncio
from unittest.mock import MagicMock

import bcrypt
import httpx
import numpy as np
import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from src.models import database
from src.models.api_gateway import ApiKeyGrant, ResourcePack
from src.models.instance_api_key import InstanceApiKey
from src.models.llm_usage import LLMUsage
from src.models.service_instance import ServiceInstance
from src.services.shot_boundary.windows import FRAME_BYTES

SB = "nous-sb-test"


def _frames(n: int) -> bytes:
    return bytes(n * FRAME_BYTES)


def _floats(values) -> bytes:
    return np.asarray(values, dtype="<f4").tobytes()


@pytest.fixture
def upstream(monkeypatch):
    """子进程服务的替身。`reply`:None = 按帧数回 0.25;bytes = 原样回;Exception = 抛。"""
    state = {"reply": None, "status": 200, "calls": [], "consumed": []}
    real_post = httpx.AsyncClient.post

    async def _post(self, url, *args, **kwargs):
        if "test-vllm.invalid" not in str(url):
            return await real_post(self, url, *args, **kwargs)
        body = kwargs.get("content")
        headers = kwargs.get("headers") or {}
        state["calls"].append((str(url), body, dict(headers), kwargs.get("timeout")))
        reply = state["reply"]
        if isinstance(reply, Exception):
            raise reply
        if state["status"] != 200:
            return httpx.Response(state["status"], json=reply,
                                  request=httpx.Request("POST", str(url)))
        n = int(headers["X-Frame-Count"])
        content = reply if isinstance(reply, bytes) else _floats([0.25] * n)
        return httpx.Response(200, content=content, request=httpx.Request("POST", str(url)),
                              headers={"content-type": "application/octet-stream"})

    monkeypatch.setattr(httpx.AsyncClient, "post", _post)

    async def _consume(api_key_id, service_id, units):
        state["consumed"].append((api_key_id, service_id, units))
    import src.api.routes.shot_boundaries as route
    monkeypatch.setattr(route, "post_consume_quota", _consume)
    return state


@pytest.fixture
async def sb_service(api_client):
    sf = api_client.app.state.async_session_factory
    async with sf() as s:
        svc = ServiceInstance(source_type="model", source_name="transnetv2", name=SB,
                              type="inference", status="active", category="shot_boundary",
                              meter_dim="calls")
        s.add(svc)
        await s.commit()
        await s.refresh(svc)
        key = (await s.execute(select(InstanceApiKey))).scalars().first()
        s.add(ApiKeyGrant(api_key_id=key.id, service_id=svc.id, status="active"))
        await s.commit()
    return svc


async def _call(client, headers, n, *, body=None, model=SB, frames=None):
    params = {"model": model, "frames": str(n if frames is None else frames)}
    return await client.post(
        "/v1/shot-boundaries", params=params,
        content=_frames(n) if body is None else body,
        headers={**(headers or {}), "Content-Type": "application/octet-stream"})


@pytest.mark.asyncio
async def test_frames_go_upstream_untouched_and_probabilities_come_back(
        api_client, bearer_headers, upstream, sb_service):
    upstream["reply"] = _floats([0.0, 0.99987, 0.5])
    body = bytes(range(256)) * 15 * 3 + bytes(3 * FRAME_BYTES - 256 * 45)
    assert len(body) == 3 * FRAME_BYTES
    r = await _call(api_client, bearer_headers, 3, body=body)
    assert r.status_code == 200, r.text
    assert r.json() == {"model": SB, "frames": 3, "probabilities": [0.0, 0.9999, 0.5]}
    url, sent, headers, timeout = upstream["calls"][0]
    assert url == "http://test-vllm.invalid/v1/probabilities"
    assert sent == body
    assert headers["X-Frame-Count"] == "3"
    assert timeout >= 30


@pytest.mark.asyncio
async def test_one_call_is_charged_per_successful_request(
        api_client, bearer_headers, upstream, sb_service):
    r = await _call(api_client, bearer_headers, 2)
    assert r.status_code == 200, r.text
    assert [(s, u) for _, s, u in upstream["consumed"]] == [(sb_service.id, 1)]


@pytest.mark.asyncio
async def test_the_timeout_grows_with_the_frame_count(
        api_client, bearer_headers, upstream, sb_service):
    await _call(api_client, bearer_headers, 100)
    assert upstream["calls"][0][3] == 30
    import src.api.routes.shot_boundaries as route
    assert route.upstream_timeout_s(100_000) == 200


@pytest.mark.asyncio
@pytest.mark.parametrize("frames,body_frames,status,code", [
    ("0", 0, 400, "bad_frame_count"),
    ("-3", 1, 400, "bad_frame_count"),
    ("abc", 1, 400, "bad_frame_count"),
    ("3", 2, 400, "bad_body_length"),          # 体比声明的短
    ("2", 3, 400, "bad_body_length"),          # 体比声明的长
    ("200001", 0, 413, "too_many_frames"),
])
async def test_bad_requests_are_typed_and_never_reach_the_model(
        api_client, bearer_headers, upstream, sb_service, frames, body_frames, status, code):
    r = await _call(api_client, bearer_headers, body_frames, frames=frames)
    assert r.status_code == status, r.text
    assert r.json()["error"]["code"] == code
    assert upstream["calls"] == [] and upstream["consumed"] == []


@pytest.mark.asyncio
async def test_a_body_one_byte_off_is_bad_body_length(
        api_client, bearer_headers, upstream, sb_service):
    r = await _call(api_client, bearer_headers, 2, body=bytes(2 * FRAME_BYTES - 1))
    assert r.status_code == 400 and r.json()["error"]["code"] == "bad_body_length"
    assert upstream["calls"] == []


@pytest.mark.asyncio
async def test_missing_model_or_frames_is_a_client_error(api_client, bearer_headers, upstream):
    r = await api_client.post("/v1/shot-boundaries", content=_frames(1), headers=bearer_headers)
    assert r.status_code in (400, 422)
    assert upstream["calls"] == []


@pytest.mark.asyncio
async def test_a_service_of_another_category_is_400(api_client, bearer_headers, upstream):
    r = await _call(api_client, bearer_headers, 1, model="qwen3.5")
    assert r.status_code == 400, r.text
    assert r.json()["error"]["code"] == "not_a_shot_boundary_model"
    assert upstream["calls"] == []


@pytest.mark.asyncio
async def test_a_model_that_is_not_loaded_is_503_and_is_never_loaded_here(
        api_client, bearer_headers, upstream, sb_service):
    mgr = api_client.app.state.model_manager
    mgr.get_adapter = MagicMock(return_value=None)
    r = await _call(api_client, bearer_headers, 1)
    assert r.status_code == 503, r.text
    assert r.json()["error"]["code"] == "model_not_ready"
    mgr.load_model.assert_not_called()
    assert upstream["calls"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("exc", [
    httpx.ConnectError("connection refused"),      # 子进程死了,适配器还以为加载着
    httpx.ReadTimeout("timed out"),
])
async def test_a_dead_or_stuck_server_is_503_not_a_hang_and_not_billed(
        api_client, bearer_headers, upstream, sb_service, exc):
    upstream["reply"] = exc
    r = await _call(api_client, bearer_headers, 1)
    assert r.status_code == 503, r.text
    assert r.json()["error"]["code"] == "shot_boundary_unavailable"
    assert upstream["consumed"] == []


@pytest.mark.asyncio
async def test_an_upstream_error_is_502_carrying_its_status_and_code(
        api_client, bearer_headers, upstream, sb_service):
    upstream["status"] = 500
    upstream["reply"] = {"error": {"code": "inference_failed", "message": "CUDA out of memory"}}
    r = await _call(api_client, bearer_headers, 1)
    assert r.status_code == 502, r.text
    err = r.json()["error"]
    assert err["code"] == "shot_boundary_failed"
    assert "500" in err["message"] and "inference_failed" in err["message"]
    assert upstream["consumed"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", [
    _floats([0.1, 0.2]),                 # 3 帧只回了 2 个值
    _floats([0.1, 0.2, 0.3, 0.4]),       # 多了
    b"\x00\x00\x00",                     # 不是 4 的整数倍
    _floats([0.1, float("nan"), 0.3]),   # 含非数
    _floats([0.1, 1.5, 0.3]),            # 概率越界
])
async def test_an_answer_that_does_not_match_the_frames_is_502_not_passed_through(
        api_client, bearer_headers, upstream, sb_service, reply):
    upstream["reply"] = reply
    r = await _call(api_client, bearer_headers, 3)
    assert r.status_code == 502, r.text
    assert r.json()["error"]["code"] == "bad_upstream_response"
    assert upstream["consumed"] == []


@pytest.mark.asyncio
async def test_quota_exhausted_is_402(api_client, bearer_headers, upstream, sb_service):
    sf = api_client.app.state.async_session_factory
    async with sf() as s:
        grant = (await s.execute(select(ApiKeyGrant).where(
            ApiKeyGrant.service_id == sb_service.id))).scalars().first()
        s.add(ResourcePack(grant_id=grant.id, name="spent", total_units=5, used_units=5))
        await s.commit()
    r = await _call(api_client, bearer_headers, 1)
    assert r.status_code == 402, r.text
    assert upstream["calls"] == []


@pytest.mark.asyncio
async def test_a_key_without_a_grant_is_refused(api_client, bearer_headers, upstream):
    sf = api_client.app.state.async_session_factory
    async with sf() as s:
        s.add(ServiceInstance(source_type="model", source_name="transnetv2", name=SB,
                              type="inference", status="active", category="shot_boundary"))
        await s.commit()
    r = await _call(api_client, bearer_headers, 1)
    assert r.status_code in (403, 404), r.text
    assert upstream["calls"] == []


@pytest.mark.asyncio
async def test_an_inactive_service_is_403(api_client, bearer_headers, upstream, sb_service):
    sf = api_client.app.state.async_session_factory
    async with sf() as s:
        svc = await s.get(ServiceInstance, sb_service.id)
        svc.status = "inactive"
        await s.commit()
    r = await _call(api_client, bearer_headers, 1)
    assert r.status_code == 403, r.text
    assert upstream["calls"] == []


@pytest.mark.asyncio
async def test_admin_session_without_a_key_works_and_is_not_charged(
        api_client, upstream, sb_service):
    r = await _call(api_client, None, 1)
    assert r.status_code == 200, r.text
    assert upstream["consumed"] == []


@pytest.fixture
async def limited_pool(api_client, monkeypatch):
    app = api_client.app
    url = app.state.async_session_factory.kw["bind"].url
    engine = create_async_engine(url, pool_size=4, max_overflow=0)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(database, "_session_factory", factory)
    monkeypatch.delitem(app.dependency_overrides, database.get_async_session)
    try:
        yield engine, factory
    finally:
        await engine.dispose()


async def test_busy_auth_pool_returns_retryable_503(
    api_client, bearer_headers, limited_pool, upstream,
):
    from contextlib import AsyncExitStack

    engine, _ = limited_pool
    async with AsyncExitStack() as stack:
        for _ in range(engine.pool.size()):
            await stack.enter_async_context(engine.connect())
        result = await asyncio.wait_for(_call(api_client, bearer_headers, 1), timeout=8)
    assert result.status_code == 503
    assert result.json()["error"]["code"] == "auth_db_busy"
    assert result.headers["Retry-After"] == "3"
    assert not upstream["calls"]


@pytest.mark.parametrize("concurrency", [32, 64, 128])
async def test_slow_inference_leaves_pool_available_for_shots(
    api_client, bearer_headers, sb_service, monkeypatch, concurrency, limited_pool,
):
    engine, factory = limited_pool
    async with factory() as session:
        key = (await session.scalars(select(InstanceApiKey))).one()
        grant = await session.scalar(select(ApiKeyGrant).where(ApiKeyGrant.service_id == sb_service.id))
        session.add(ResourcePack(grant_id=grant.id, name="shots", total_units=5, used_units=0))
        key.key_hash = bcrypt.hashpw(api_client.raw_key.encode(), bcrypt.gensalt(4)).decode()
        await session.commit()

    waiting = asyncio.Event()
    release = asyncio.Event()
    entered = 0
    real_post = httpx.AsyncClient.post

    async def post(client, url, **kwargs):
        nonlocal entered
        if "test-vllm.invalid" not in url:
            return await real_post(client, url, **kwargs)
        if url.endswith("/probabilities"):
            assert engine.pool.checkedout() == 0
            return httpx.Response(200, content=_floats([0.25]))
        entered += 1
        if entered == concurrency:
            waiting.set()
        await release.wait()
        return httpx.Response(200, json={"usage": {"total_tokens": 1}, "data": [], "choices": []})

    monkeypatch.setattr(httpx.AsyncClient, "post", post)

    async def infer(i):
        if i % 2:
            return await api_client.post("/v1/embeddings", headers=bearer_headers,
                                         json={"model": "qwen3.5", "input": "test"})
        return await api_client.post("/v1/chat/completions", headers=bearer_headers,
                                     json={"model": "qwen3.5", "messages": []})

    tasks = [asyncio.create_task(infer(i)) for i in range(concurrency)]
    try:
        await asyncio.wait_for(waiting.wait(), timeout=20)
        assert engine.pool.checkedout() == 0
        shot = await _call(api_client, bearer_headers, 1)
        assert shot.status_code == 200, shot.text
    finally:
        release.set()
        results = await asyncio.gather(*tasks, return_exceptions=True)
    for result in results:
        assert isinstance(result, httpx.Response), repr(result)
        assert result.status_code == 200, result.text
    async with factory() as session:
        assert await session.scalar(select(func.count()).select_from(LLMUsage)) == concurrency
        assert await session.scalar(select(ResourcePack.used_units)) == 1
