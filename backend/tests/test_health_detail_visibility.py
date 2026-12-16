"""/health 的细节只给已登录管理员和本机直连进程;其他人只看到 status。"""
import pytest
from httpx import ASGITransport, AsyncClient

from src.api import admin_session
from src.api.main import create_app

DETAIL_KEYS = {"database", "gpus", "models_loaded", "load_failures", "startup", "runners", "comfy"}


async def _get(peer: str, headers: dict | None = None, cookies: dict | None = None) -> dict:
    app = create_app()
    transport = ASGITransport(app=app, client=(peer, 50000))
    async with AsyncClient(transport=transport, base_url="http://test", cookies=cookies) as client:
        resp = await client.get("/health", headers=headers or {})
    assert resp.status_code == 200
    return resp.json()


@pytest.fixture
def login_on(monkeypatch):
    monkeypatch.setattr(admin_session, "is_login_required", lambda: True)
    monkeypatch.setattr(admin_session, "verify_token", lambda token: token == "good")


@pytest.mark.asyncio
async def test_public_caller_through_the_local_proxy_sees_status_only(login_on):
    body = await _get("127.0.0.1", headers={"X-Forwarded-For": "203.0.113.7"})
    assert set(body) == {"status"}


@pytest.mark.asyncio
async def test_lan_caller_sees_status_only(login_on):
    body = await _get("192.168.88.50")
    assert set(body) == {"status"}


@pytest.mark.asyncio
@pytest.mark.parametrize("header", ["X-Forwarded-For", "CF-Connecting-IP", "Forwarded", "X-Real-IP"])
async def test_any_forwarding_header_marks_the_caller_as_not_local(login_on, header):
    body = await _get("127.0.0.1", headers={header: "203.0.113.7"})
    assert set(body) == {"status"}


@pytest.mark.asyncio
async def test_process_on_this_host_sees_details(login_on):
    body = await _get("127.0.0.1")
    assert DETAIL_KEYS <= set(body)


@pytest.mark.asyncio
async def test_logged_in_admin_through_the_proxy_sees_details(login_on):
    body = await _get(
        "127.0.0.1",
        headers={"X-Forwarded-For": "203.0.113.7"},
        cookies={admin_session.COOKIE_NAME: "good"},
    )
    assert DETAIL_KEYS <= set(body)


@pytest.mark.asyncio
async def test_degraded_status_is_still_visible_without_details(login_on):
    from types import SimpleNamespace

    app = create_app()
    app.state.model_manager = SimpleNamespace(loaded_model_ids=[], _load_failures={"m": "boom"})
    transport = ASGITransport(app=app, client=("203.0.113.7", 50000))
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        body = (await client.get("/health")).json()
    assert body == {"status": "degraded"}


@pytest.mark.asyncio
async def test_everyone_sees_details_when_login_is_off():
    body = await _get("203.0.113.7")
    assert DETAIL_KEYS <= set(body)
