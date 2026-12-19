import io
import json
from unittest.mock import MagicMock, patch

import pytest
from sqlalchemy import select

from src.api.routes import engines
from src.config import load_model_configs
from src.models.api_gateway import ApiKeyGrant
from src.models.instance_api_key import InstanceApiKey
from src.models.service_instance import ServiceInstance
from src.services.inference import llm_vllm

ENGINE = "wemm_video_35ba3b_nvfp4"
SERVICE = "nous-wemm-video-35b-a3b-nvfp4"
URL = f"/v1/services/{SERVICE}/warmup"


@pytest.mark.asyncio
async def test_wemm_video_launch(tmp_path, monkeypatch):
    cfg = load_model_configs()[ENGINE]
    assert cfg["gpu"] == 1 and not cfg["resident"] and cfg["ttl_seconds"] == 600
    adapter = llm_vllm.WeMMVideoAdapter(paths=cfg["paths"], **cfg["params"])
    monkeypatch.setattr(llm_vllm, "runtime_path", lambda name: tmp_path / name)
    venv = tmp_path / "wemm-video/v031"
    for path in ("bin/python", "lib/python3.12/site-packages/vllm/model_executor/models/wemm_omni.py"):
        target = venv / path
        target.parent.mkdir(parents=True)
        target.touch()
    auto = dict(port=12345, tp=1, cards=[1], max_model_len=4096, utilization=.7, quantization=None,
                dtype=None, max_num_seqs=1, gpu_total_gb=95.6, gpu_free_gb=50.0, model_size_gb=25, is_audio=True)
    proc = MagicMock(returncode=1, stdout=io.StringIO("ValueError: mock\n"))
    proc.poll.return_value = 1
    with patch.object(llm_vllm.VLLMAdapter, "_auto_configure", return_value=auto), \
         patch.object(llm_vllm.subprocess, "Popen", return_value=proc) as spawn, \
         patch.object(adapter, "_kill_process"):
        with pytest.raises(RuntimeError, match="vLLM failed to start"):
            await adapter.load("cuda:1")
    cmd = spawn.call_args.args[0]
    assert cmd[0] == str(venv / "bin/python")
    assert spawn.call_args.kwargs["env"]["VIRTUAL_ENV"] == str(venv)
    assert spawn.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "1"
    assert "--tool-call-parser" not in cmd and "--no-enable-prefix-caching" in cmd
    assert cmd[cmd.index("--host") + 1] == "127.0.0.1"
    assert cmd[cmd.index("--quantization") + 1] == "modelopt_mixed"
    assert cmd[cmd.index("--max-model-len") + 1] == "65536"
    assert cmd[cmd.index("--max-num-seqs") + 1] == "4"
    assert cmd.count("--limit-mm-per-prompt") == 1
    assert json.loads(cmd[cmd.index("--limit-mm-per-prompt") + 1])["video"] == 2


@pytest.mark.asyncio
async def test_warmup_grant_and_readiness(api_client, bearer_headers, monkeypatch):
    manager = api_client.app.state.model_manager
    manager.is_loaded.return_value = False
    monkeypatch.setattr(engines, "_loading_states", {})
    spawned = []

    def schedule(coro):
        coro.close()
        spawned.append(True)

    monkeypatch.setattr(engines, "_spawn_bg", schedule)
    async with api_client.app.state.async_session_factory() as session:
        service = ServiceInstance(source_type="model", source_name=ENGINE, name=SERVICE, type="llm", category="llm")
        session.add(service)
        await session.commit()
        key = (await session.scalars(select(InstanceApiKey))).first()
        assert (await api_client.post(URL, headers=bearer_headers)).status_code in (403, 404)
        session.add(ApiKeyGrant(api_key_id=key.id, service_id=service.id, status="active"))
        await session.commit()
        for _ in range(2):
            response = await api_client.post(URL, headers=bearer_headers)
            assert response.status_code == 202, response.text
            assert response.headers["retry-after"] == "5"
        assert spawned == [True]
        engines._loading_states[ENGINE] = {"status": "failed", "detail": "sensitive"}
        failed = await api_client.post(URL, headers=bearer_headers)
        assert failed.status_code == 503 and "sensitive" not in failed.text
        assert (await api_client.post(URL + "?retry=true", headers=bearer_headers)).status_code == 202
        manager.is_loaded.return_value = True
        assert (await api_client.post(URL, headers=bearer_headers)).json() == {"model": SERVICE, "status": "ready"}
        service.source_name = "wemm_embedding_2b"
        await session.commit()
        assert (await api_client.post(URL, headers=bearer_headers)).status_code == 403


@pytest.mark.asyncio
async def test_warmup_is_not_stuck_after_a_busy_card(api_client, bearer_headers, monkeypatch):
    """卡忙(GpuBusyError)只让那一次加载失败:紧接着的一次 warmup 回 503 `gpu_busy`(带原因)报给
    调用方,再下一次直接开始新的加载,不要求 retry=true;真正的加载失败照旧粘住(503,直到 retry=true)。"""
    from src.errors import GpuBusyError

    manager = api_client.app.state.model_manager
    manager.is_loaded.return_value = False
    monkeypatch.setattr(engines, "_loading_states", {})
    monkeypatch.setenv("NOUS_COMFY_GPU", "1")  # 报给调用方的卡号
    spawned = []

    def schedule(coro):
        coro.close()
        spawned.append(True)

    monkeypatch.setattr(engines, "_spawn_bg", schedule)

    async def busy(name):
        raise GpuBusyError(name, "等 ComfyUI 渲染结束超过 600 秒,没有加载", kind="timeout")

    manager.load_model = busy
    await engines._load_in_background(ENGINE, manager)
    assert engines._loading_states[ENGINE]["status"] == "failed"  # 引擎列表仍说明这次为什么没加载

    async with api_client.app.state.async_session_factory() as session:
        service = ServiceInstance(source_type="model", source_name=ENGINE, name=SERVICE, type="llm", category="llm")
        session.add(service)
        await session.commit()
        key = (await session.scalars(select(InstanceApiKey))).first()
        session.add(ApiKeyGrant(api_key_id=key.id, service_id=service.id, status="active"))
        await session.commit()
        busy_reply = await api_client.post(URL, headers=bearer_headers)
        assert busy_reply.status_code == 503, busy_reply.text
        error = busy_reply.json()["error"]
        assert error["code"] == "gpu_busy"
        assert error["message"] == "等 GPU 1 上的加载或渲染超时,稍后重新唤醒"  # API key 只看到哪一类
        assert spawned == []  # 这一次只报告,不开始加载
        assert ENGINE not in engines._loading_states  # 报过一次就清掉
        response = await api_client.post(URL, headers=bearer_headers)
        assert response.status_code == 202, response.text
        assert spawned == [True]

        async def broken(name):
            raise RuntimeError("CUDA OOM")

        manager.load_model = broken
        await engines._load_in_background(ENGINE, manager)
        assert (await api_client.post(URL, headers=bearer_headers)).status_code == 503


@pytest.mark.asyncio
async def test_warmup_busy_reason_is_generic_for_keys_and_full_for_admin(
        api_client, bearer_headers, monkeypatch):
    """服务对外网开放:API key 调用方看不到 GPU 1 上别的模型名和显存数字(它没有那些服务的授权),
    只知道是「被占满」还是「等超时」;管理员会话照旧拿到完整原因。"""
    from src.errors import GpuBusyError

    manager = api_client.app.state.model_manager
    manager.is_loaded.return_value = False
    monkeypatch.setattr(engines, "_loading_states", {})
    monkeypatch.setattr(engines, "_spawn_bg", lambda coro: coro.close())
    monkeypatch.setenv("NOUS_COMFY_GPU", "1")  # 报给调用方的卡号
    full = ("GPU 1 共 95.6G,让不了的引擎模型占 43.0G,腾完也放不下(要 38.0G);"
            "这张卡上的引擎模型正忙,没有让位:fishaudio_drama3")

    async def busy(name):
        raise GpuBusyError(name, full, kind="full")

    manager.load_model = busy
    async with api_client.app.state.async_session_factory() as session:
        service = ServiceInstance(source_type="model", source_name=ENGINE, name=SERVICE, type="llm", category="llm")
        session.add(service)
        await session.commit()
        key = (await session.scalars(select(InstanceApiKey))).first()
        session.add(ApiKeyGrant(api_key_id=key.id, service_id=service.id, status="active"))
        await session.commit()

        await engines._load_in_background(ENGINE, manager)
        assert full in engines._loading_states[ENGINE]["detail"]  # 引擎列表仍有完整原因
        reply = await api_client.post(URL, headers=bearer_headers)
        assert reply.status_code == 503, reply.text
        error = reply.json()["error"]
        assert error["code"] == "gpu_busy"
        assert error["message"] == "GPU 1 被其他任务占满,稍后重新唤醒"
        assert "fishaudio_drama3" not in reply.text and "G," not in reply.text
        assert "GiB" not in reply.text and "95.6" not in reply.text

        await engines._load_in_background(ENGINE, manager)
        admin = await api_client.post(URL)  # 无 Authorization:测试里管理员闸门关着 = 管理员会话
        assert admin.status_code == 503, admin.text
        assert full in admin.json()["error"]["message"]
