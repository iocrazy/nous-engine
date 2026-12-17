"""ShotBoundaryAdapter 单测 —— 全 mock subprocess/health,不起真服务、不碰 GPU。"""
from __future__ import annotations

import signal
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.services.inference.base import InferenceAdapter, MediaModality
from src.services.inference.shot_boundary import ShotBoundaryAdapter

_UUID = "GPU-2fd7c91c-af39-7b02-66b9-988331ce3bd7"
_SHA = "a" * 64


def _make(tmp_path, **kw):
    kw.setdefault("gpu_uuid", _UUID)
    kw.setdefault("sha256", _SHA)
    return ShotBoundaryAdapter(paths={"main": str(tmp_path)}, **kw)


def _proc(poll=None, pid=4242, lines=()):
    p = MagicMock()
    p.poll.return_value = poll
    p.returncode = poll
    p.pid = pid
    p.stdout = iter(lines)
    return p


def test_adapter_is_inference_adapter(tmp_path):
    a = _make(tmp_path)
    assert isinstance(a, InferenceAdapter)
    assert a.modality == MediaModality.VIDEO
    assert a.estimated_vram_mb > 0
    assert not a.is_loaded and a.base_url is None and a.pid is None


@pytest.mark.parametrize("missing", ["gpu_uuid", "sha256"])
def test_the_card_and_the_checksum_are_required(tmp_path, missing):
    """没有默认卡:漏写 gpu_uuid 时静默落到别的卡上(ComfyUI 的那张)比起不来更糟。"""
    with pytest.raises(ValueError, match=missing):
        _make(tmp_path, **{missing: None})


def test_argv_runs_the_server_module_with_this_interpreter(tmp_path):
    a = _make(tmp_path, max_frames=1234)
    argv = a._build_argv(18931)
    assert argv[:3] == [sys.executable, "-m", "src.services.shot_boundary.server"]
    pairs = dict(zip(argv[3::2], argv[4::2]))
    assert pairs == {
        "--weights": str(tmp_path / "transnetv2-pytorch-weights.pth"),
        "--sha256": _SHA,
        "--host": "127.0.0.1",
        "--port": "18931",
        "--max-frames": "1234",
    }


def test_a_relative_model_path_resolves_under_the_models_root(tmp_path, monkeypatch):
    from src.config import get_settings
    monkeypatch.setattr(get_settings(), "LOCAL_MODELS_PATH", str(tmp_path / "root"))
    a = ShotBoundaryAdapter(paths={"main": "vision/TransNetV2"}, gpu_uuid=_UUID, sha256=_SHA)
    weights = a._build_argv(1)[4]
    assert weights == str(tmp_path / "root" / "vision/TransNetV2" / "transnetv2-pytorch-weights.pth")


def test_env_pins_the_card_by_uuid_and_bypasses_the_proxy(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    env = _make(tmp_path)._build_env()
    assert env["CUDA_VISIBLE_DEVICES"] == _UUID
    assert env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert env["NO_PROXY"] == "127.0.0.1,localhost"


@pytest.mark.asyncio
async def test_load_spawns_in_its_own_group_from_the_backend_dir_and_waits_for_health(tmp_path):
    a = _make(tmp_path)
    health = [False, True]

    async def _health():
        return health.pop(0)

    with patch("subprocess.Popen", return_value=_proc()) as popen, \
         patch.object(a, "_health_check", side_effect=_health), \
         patch.object(a, "_free_port", return_value=18931), \
         patch("asyncio.sleep", new_callable=AsyncMock):
        await a.load("cuda:1")          # device index 被忽略:钉卡走 UUID

    assert a.is_loaded and a.base_url == "http://127.0.0.1:18931" and a._port == 18931
    assert a.pid == 4242
    kw = popen.call_args.kwargs
    assert kw["start_new_session"] is True
    assert kw["env"]["CUDA_VISIBLE_DEVICES"] == _UUID
    # `-m src.…` 要能 import:cwd 必须是 backend 目录(src 的父目录)。
    assert (Path(kw["cwd"]) / "src" / "services" / "shot_boundary" / "server.py").is_file()


@pytest.mark.asyncio
async def test_a_child_that_exits_fails_the_load_with_its_last_output(tmp_path):
    a = _make(tmp_path)
    proc = _proc(poll=2, lines=("shot_boundary: weights_corrupt: /x sha256 dead, want beef\n",))
    with patch("subprocess.Popen", return_value=proc), \
         patch.object(a, "_health_check", new_callable=AsyncMock, return_value=False), \
         patch("asyncio.sleep", new_callable=AsyncMock), \
         patch.object(a, "_kill_process") as kill:
        with pytest.raises(RuntimeError, match="weights_corrupt"):
            await a.load("cuda:0")
    assert not a.is_loaded
    kill.assert_called()


@pytest.mark.asyncio
async def test_a_child_that_never_gets_healthy_is_killed_and_the_load_fails(tmp_path):
    a = _make(tmp_path, startup_timeout=0)
    with patch("subprocess.Popen", return_value=_proc()), \
         patch.object(a, "_health_check", new_callable=AsyncMock, return_value=False), \
         patch("asyncio.sleep", new_callable=AsyncMock), \
         patch.object(a, "_kill_process") as kill:
        with pytest.raises(RuntimeError, match="did not become healthy"):
            await a.load("cuda:0")
    assert not a.is_loaded
    kill.assert_called()


def test_unload_kills_the_whole_process_group(tmp_path):
    import src.services.safe_signal as ss

    a = _make(tmp_path)
    a._model = True
    proc = MagicMock()
    proc.pid = 525252
    a._process = proc
    sent: list = []
    with patch.object(ss, "safe_killpg",
                      side_effect=lambda pid, sig, **kw: sent.append((pid, sig)) or True):
        a.unload()
    assert sent[0] == (525252, signal.SIGTERM)
    proc.wait.assert_called()                   # 等到退出 = 等显存释放
    assert not a.is_loaded and a._process is None and a.base_url is None


def test_unload_escalates_to_sigkill_when_the_group_does_not_exit(tmp_path):
    import src.services.safe_signal as ss

    a = _make(tmp_path)
    a._model = True
    proc = MagicMock()
    proc.pid = 525253
    proc.wait.side_effect = [subprocess.TimeoutExpired("x", 1), None]
    a._process = proc
    sent: list = []
    with patch.object(ss, "safe_killpg",
                      side_effect=lambda pid, sig, **kw: sent.append(sig) or True):
        a.unload()
    assert sent == [signal.SIGTERM, signal.SIGKILL]


def test_kill_refuses_pgid_le_1(tmp_path):
    a = _make(tmp_path)
    a._model = True
    proc = MagicMock()
    proc.pid = 1
    a._process = proc
    a.unload()                                  # 真 safe_killpg:拒发
    proc.wait.assert_not_called()
    assert a._process is None


@pytest.mark.asyncio
async def test_health_check_is_get_health_200(tmp_path):
    a = _make(tmp_path)
    a.base_url = "http://127.0.0.1:18931"
    resp = MagicMock()
    resp.status_code = 200
    with patch.object(a._client, "get", new_callable=AsyncMock, return_value=resp) as g:
        assert await a._health_check()
    assert g.call_args.args[0] == "http://127.0.0.1:18931/health"


@pytest.mark.asyncio
async def test_health_check_is_false_when_the_port_is_dead(tmp_path):
    a = _make(tmp_path)
    a.base_url = "http://127.0.0.1:18931"
    with patch.object(a._client, "get", new_callable=AsyncMock, side_effect=OSError("refused")):
        assert not await a._health_check()


@pytest.mark.asyncio
async def test_infer_is_not_the_data_path(tmp_path):
    with pytest.raises(NotImplementedError):
        await _make(tmp_path).infer(MagicMock())


def test_the_conftest_guard_blocks_a_real_spawn_of_this_server(tmp_path):
    a = _make(tmp_path)
    with pytest.raises(AssertionError, match="BLOCKED real inference-server spawn"):
        subprocess.Popen(a._build_argv(18931))
