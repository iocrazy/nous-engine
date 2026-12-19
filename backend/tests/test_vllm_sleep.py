"""vLLM 休眠(spec 2026-12-19 wemm-video-sleep-on-yield,Task 1:适配器层 + yaml)。

CI 安全:全程 mock,**绝不真起 vLLM / 碰 GPU**(conftest 另有 Popen 护栏)。
走 load() 的用例用假 Popen(已退出、returncode=1),验的是最终 argv / env;
HTTP 一律经 `httpx.MockTransport` 换掉 `adapter._client`。
"""
import io
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import yaml

from src.services.inference import llm_vllm
from src.services.inference.base import InferenceAdapter
from src.services.inference.llm_vllm import VLLMAdapter, WeMMVideoAdapter

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def _dead_popen():
    proc = MagicMock()
    proc.poll.return_value = 1
    proc.returncode = 1
    proc.stdout = io.StringIO("boom\n")
    proc.pid = 424242
    return proc


async def _capture_launch(adapter) -> tuple[list[str], dict]:
    captured: dict = {}

    def _fake_popen(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["env"] = kwargs.get("env") or {}
        return _dead_popen()

    auto = {
        "port": 19999, "tp": 1, "max_model_len": 4096,
        "utilization": 0.5, "quantization": None, "dtype": None,
        "max_num_seqs": 4, "model_size_gb": 0.0, "cards": [1],
        "gpu_total_gb": 95.6, "gpu_free_gb": 60.0,
    }
    with patch.object(adapter, "_runtime", return_value=(Path("/fake/venv/bin/python"), "v0.31.0")), \
            patch.object(adapter, "_health_check", new_callable=AsyncMock, return_value=False), \
            patch.object(adapter, "_auto_configure", return_value=auto), \
            patch.object(llm_vllm.subprocess, "Popen", side_effect=_fake_popen), \
            patch.object(adapter, "_kill_process"):
        with pytest.raises(RuntimeError, match="vLLM failed to start"):
            await adapter.load("cuda:1")
    return captured["cmd"], captured["env"]


@pytest.mark.parametrize("cls", [VLLMAdapter, WeMMVideoAdapter])
async def test_sleep_flag_and_env_only_when_enabled(tmp_path, monkeypatch, cls):
    monkeypatch.delenv("VLLM_SERVER_DEV_MODE", raising=False)
    on = cls(paths={"main": str(tmp_path)}, sleep_on_yield=True, sleep_ram_gb=26)
    cmd, env = await _capture_launch(on)
    assert cmd.count("--enable-sleep-mode") == 1
    assert env["VLLM_SERVER_DEV_MODE"] == "1"
    assert on.sleep_ram_gb == 26.0
    assert cmd[cmd.index("--host") + 1] == "127.0.0.1"  # 开发模式的调试接口只听回环地址

    off = cls(paths={"main": str(tmp_path)})
    cmd, env = await _capture_launch(off)
    assert "--enable-sleep-mode" not in cmd
    assert "VLLM_SERVER_DEV_MODE" not in env
    assert off.sleep_ram_gb == 0.0


async def test_sleep_refuses_a_non_loopback_host(tmp_path):
    adapter = VLLMAdapter(paths={"main": str(tmp_path)}, sleep_on_yield=True,
                          vllm_args={"host": "0.0.0.0"})
    with pytest.raises(ValueError, match="127.0.0.1"):
        await _capture_launch(adapter)


def test_sleep_kwargs_are_explicit_not_swallowed():
    import inspect
    params = inspect.signature(VLLMAdapter.__init__).parameters
    assert "sleep_on_yield" in params and "sleep_ram_gb" in params


def test_base_adapter_does_not_sleep():
    assert InferenceAdapter.sleep_ram_gb == 0.0
    assert isinstance(InferenceAdapter.__dict__["supports_sleep"], property)


def test_supports_sleep_requires_managed_process(tmp_path):
    a = VLLMAdapter(paths={"main": str(tmp_path)}, sleep_on_yield=True)
    assert a.supports_sleep is False  # 还没起进程
    a._process = MagicMock()
    a._managed = True
    assert a.supports_sleep is True and a.unload_frees_gpu is True
    a._managed = False  # 连上别人起的 vLLM:只断连接,不能休眠
    assert a.supports_sleep is False and a.unload_frees_gpu is False

    plain = VLLMAdapter(paths={"main": str(tmp_path)})
    plain._process = MagicMock()
    assert plain.unload_frees_gpu is True
    assert plain.supports_sleep is False  # 没开 sleep_on_yield


def test_process_alive(tmp_path, monkeypatch):
    a = VLLMAdapter(paths={"main": str(tmp_path)})
    assert a.process_alive() is False
    a._process = MagicMock()
    a._process.poll.return_value = None
    assert a.process_alive() is True
    a._process.poll.return_value = 0
    assert a.process_alive() is False

    a._process = None
    a._adopted_pid = 4242
    seen = []
    monkeypatch.setattr(llm_vllm.os, "kill", lambda pid, sig: seen.append((pid, sig)))
    assert a.process_alive() is True and seen == [(4242, 0)]

    def gone(pid, sig):
        raise ProcessLookupError

    monkeypatch.setattr(llm_vllm.os, "kill", gone)
    assert a.process_alive() is False


def _with_transport(adapter, handler):
    adapter._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    adapter._base_url = adapter.base_url = "http://localhost:19999"
    return adapter


def _recorder(is_sleeping, status=200):
    seen: list[tuple[str, str, float | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        timeout = request.extensions.get("timeout", {}).get("read")
        seen.append((request.method, str(request.url.raw_path, "ascii"), timeout))
        if request.url.path == "/is_sleeping":
            return httpx.Response(200, json={"is_sleeping": is_sleeping})
        return httpx.Response(status)

    return seen, handler


async def test_sleep_posts_level_1_and_checks_state(tmp_path):
    seen, handler = _recorder(is_sleeping=True)
    a = _with_transport(VLLMAdapter(paths={"main": str(tmp_path)}), handler)
    await a.sleep()
    assert [(m, p) for m, p, _ in seen] == [("POST", "/sleep?level=1"), ("GET", "/is_sleeping")]
    assert seen[0][2] == 120

    seen, handler = _recorder(is_sleeping=False)
    a = _with_transport(VLLMAdapter(paths={"main": str(tmp_path)}), handler)
    with pytest.raises(RuntimeError):
        await a.sleep()
    assert [(m, p) for m, p, _ in seen] == [("POST", "/sleep?level=1"), ("GET", "/is_sleeping")]

    seen, handler = _recorder(is_sleeping=True, status=500)
    a = _with_transport(VLLMAdapter(paths={"main": str(tmp_path)}), handler)
    with pytest.raises(httpx.HTTPStatusError):
        await a.sleep()


async def test_repeat_sleep_needs_no_new_ram(tmp_path):
    """备份用的锁页内存唤醒后不还(生产机实测 RSS 不降),再睡复用 → 只有第一次要新占内存;
    失败的休眠不算睡过。"""
    _, ok = _recorder(is_sleeping=True)
    a = _with_transport(VLLMAdapter(paths={"main": str(tmp_path)}, sleep_on_yield=True, sleep_ram_gb=28), ok)
    assert a.sleep_ram_needed_gb == 28.0
    _, bad = _recorder(is_sleeping=False)
    a._client = _with_transport(VLLMAdapter(paths={"main": str(tmp_path)}), bad)._client
    with pytest.raises(RuntimeError):
        await a.sleep()
    assert a.sleep_ram_needed_gb == 28.0
    a._client = _with_transport(VLLMAdapter(paths={"main": str(tmp_path)}), ok)._client
    await a.sleep()
    assert a.sleep_ram_needed_gb == 0.0


async def test_wake_up_checks_state(tmp_path):
    seen, handler = _recorder(is_sleeping=False)
    a = _with_transport(VLLMAdapter(paths={"main": str(tmp_path)}), handler)
    await a.wake_up()
    assert [(m, p) for m, p, _ in seen] == [("POST", "/wake_up"), ("GET", "/is_sleeping")]
    assert seen[0][2] == 60

    _, handler = _recorder(is_sleeping=True)
    a = _with_transport(VLLMAdapter(paths={"main": str(tmp_path)}), handler)
    with pytest.raises(RuntimeError):
        await a.wake_up()

    _, handler = _recorder(is_sleeping=False, status=500)
    a = _with_transport(VLLMAdapter(paths={"main": str(tmp_path)}), handler)
    with pytest.raises(httpx.HTTPStatusError):
        await a.wake_up()


def test_wemm_video_yaml_sleeps_on_yield():
    data = yaml.safe_load((CONFIGS / "models.d/wemm_video_35ba3b_nvfp4.yaml").read_text())
    assert data["params"]["sleep_on_yield"] is True
    assert data["params"]["sleep_ram_gb"] == 28
    assert data["params"]["vllm_args"]["host"] == "127.0.0.1"
