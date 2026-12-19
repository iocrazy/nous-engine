"""训练工坊 AI 反推经引擎里的 model 服务调用(`NOUS_TRAINING_CAPTION_MODEL` = 服务名)。"""
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from src.api import chat_invoke
from src.api import training_caption as tc
from src.api.routes import training_datasets as routes
from src.models.service_instance import ServiceInstance
from src.services import usage_service

from .test_training_datasets import BASE, current, seed

SERVICE = "nous-vision-test"


async def caption_url(client, tmp_path, monkeypatch):
    dataset_id, ids = await seed(client, tmp_path, monkeypatch, count=1)
    await client.patch(f"{BASE}/{dataset_id}/samples/{ids[0]}", json={"caption": ""})
    monkeypatch.setenv("NOUS_TRAINING_CAPTION_MODEL", SERVICE)
    return dataset_id, f"{BASE}/{dataset_id}/samples/{ids[0]}/caption"


async def add_service(db_session, source_type="model"):
    db_session.add(ServiceInstance(name=SERVICE, type="inference", status="active",
                                   source_type=source_type, source_name="vl-engine", category="llm"))
    await db_session.commit()


@pytest.mark.asyncio
async def test_caption_names_a_missing_service(db_client, tmp_path, monkeypatch):
    model = AsyncMock(return_value="x")
    monkeypatch.setattr(routes, "caption_with_service", model)
    dataset_id, url = await caption_url(db_client, tmp_path, monkeypatch)
    response = await db_client.post(url, json={"instruction": "描述"})
    assert response.status_code == 409 and SERVICE in response.json()["error"]["message"]
    model.assert_not_awaited()
    assert (await current(db_client, dataset_id))[0]["caption_error"] is None  # 配置问题,不记在素材上


@pytest.mark.asyncio
async def test_caption_rejects_a_service_that_is_not_a_model(db_client, db_session, tmp_path, monkeypatch):
    await add_service(db_session, source_type="workflow")
    model = AsyncMock(return_value="x")
    monkeypatch.setattr(routes, "caption_with_service", model)
    _, url = await caption_url(db_client, tmp_path, monkeypatch)
    assert (await db_client.post(url, json={"instruction": "描述"})).status_code == 409
    model.assert_not_awaited()


@pytest.mark.asyncio
async def test_caption_uses_the_named_service(db_client, db_session, tmp_path, monkeypatch):
    await add_service(db_session)
    model = AsyncMock(return_value=" 一只猫 ")
    monkeypatch.setattr(routes, "caption_with_service", model)
    dataset_id, url = await caption_url(db_client, tmp_path, monkeypatch)
    assert (await db_client.post(url, json={"instruction": "描述"})).json() == {"state": "saved"}
    _session, _mgr, service, images, question = model.await_args.args
    assert service.name == SERVICE and len(images) == 1 and question == "描述"
    sample = (await current(db_client, dataset_id))[0]
    assert sample["caption"] == "一只猫" and sample["caption_error"] is None


@pytest.mark.asyncio
async def test_caption_with_unloaded_model_says_so(db_client, db_session, tmp_path, monkeypatch):
    await add_service(db_session)
    monkeypatch.setattr(routes, "caption_with_service", AsyncMock(side_effect=tc.CaptionModelNotReady(SERVICE)))
    dataset_id, url = await caption_url(db_client, tmp_path, monkeypatch)
    response = await db_client.post(url, json={"instruction": "描述"})
    assert response.status_code == 503 and "未加载" in response.json()["error"]["message"]
    assert (await current(db_client, dataset_id))[0]["caption_error"] == "反推模型未加载"


def manager(adapter):
    mgr = MagicMock()
    mgr.get_adapter = MagicMock(return_value=adapter)
    return mgr


def instance():
    return SimpleNamespace(id=7, name=SERVICE, source_name="vl-engine", source_id=None)


@pytest.mark.asyncio
async def test_caption_with_service_posts_to_the_loaded_engine(monkeypatch):
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url), json.loads(request.content)))
        return httpx.Response(200, json={"choices": [{"message": {"content": "变化", "reasoning_content": "想"}}],
                                         "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}})

    real = httpx.AsyncClient
    monkeypatch.setattr(chat_invoke.httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler)))
    usage = AsyncMock()
    monkeypatch.setattr(usage_service, "record_llm_usage", usage)
    adapter = SimpleNamespace(is_loaded=True, base_url="http://engine:18082", max_model_len=8192, upstream_model="up")
    mgr = manager(adapter)
    assert await tc.caption_with_service(None, mgr, instance(), ["data:a", "data:b"], "说说变化") == "变化"
    url, body = seen[0]
    assert url == "http://engine:18082/v1/chat/completions" and body["model"] == "up"
    assert body["messages"] == [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:a"}},
        {"type": "image_url", "image_url": {"url": "data:b"}},
        {"type": "text", "text": "前 1 张是输入图,最后一张是输出图。说说变化"}]}]
    assert usage.await_args.kwargs["instance_id"] == 7 and usage.await_args.kwargs["api_key_id"] is None
    assert usage.await_args.kwargs["agent_id"] == tc.USAGE_SOURCE == "training-caption"
    mgr.add_reference.assert_called_once()
    mgr.remove_reference.assert_called_once()


def test_single_image_gets_no_prefix():
    assert tc.caption_messages(["data:a"], "q")[0]["content"][-1] == {"type": "text", "text": "q"}
    assert tc.caption_messages(["a", "b", "c"], "q")[0]["content"][-1]["text"] == "前 2 张是输入图,最后一张是输出图。q"


@pytest.mark.asyncio
async def test_caption_with_service_never_loads_the_model():
    mgr = manager(None)
    with pytest.raises(tc.CaptionModelNotReady):
        await tc.caption_with_service(None, mgr, instance(), ["data:a"], "q")
    mgr.load_model.assert_not_called()


@pytest.mark.asyncio
async def test_caption_with_service_hides_upstream_failure(monkeypatch):
    real = httpx.AsyncClient
    monkeypatch.setattr(chat_invoke.httpx, "AsyncClient", lambda **kw: real(
        transport=httpx.MockTransport(lambda request: httpx.Response(500, text="secret"))))
    adapter = SimpleNamespace(is_loaded=True, base_url="http://engine", max_model_len=8192)
    with pytest.raises(tc.CaptionUpstreamError) as caught:
        await tc.caption_with_service(None, manager(adapter), instance(), ["data:a"], "q")
    assert "secret" not in str(caught.value)
