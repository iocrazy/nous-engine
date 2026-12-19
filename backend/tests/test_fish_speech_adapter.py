"""FishSpeechAdapter 单测 —— 全 mock subprocess/httpx,不起真服务、不碰 GPU。"""
from __future__ import annotations

import base64
import io
import signal
import wave
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from src.services.inference import runtime_install
from src.services.inference.base import AudioRequest, InferenceAdapter, MediaModality
from src.services.inference.tts_fish import FishSpeechAdapter, FishSpeechError

_UUID = "GPU-d24ed424-5712-55e9-9b95-77d997ac80dc"


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    """一个已准备好的 fish-speech 运行目录(current -> v3.0.0)。"""
    root = tmp_path / "runtimes" / "fish-speech"
    version = root / "v3.0.0"
    (version / ".venv" / "bin").mkdir(parents=True)
    (version / ".venv" / "bin" / "python").touch()
    (version / "tools").mkdir()
    (version / "tools" / "api_server.py").touch()
    (version / ".nous-prepared").touch()
    (root / "current").symlink_to("v3.0.0", target_is_directory=True)
    monkeypatch.setattr(runtime_install.PreparedRuntimeInstaller, "root", root)
    return version


def _make(tmp_path, **kw):
    kw.setdefault("gpu_uuid", _UUID)
    return FishSpeechAdapter(paths={"main": str(tmp_path / "model")}, **kw)


def _proc(poll=None, pid=4242, lines=()):
    p = MagicMock()
    p.poll.return_value = poll
    p.returncode = poll
    p.pid = pid
    p.stdout = iter(lines)
    return p


def _wav(seconds: float = 1.0, rate: int = 44100) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(seconds * rate))
    return buf.getvalue()


def _loaded(tmp_path, handler) -> FishSpeechAdapter:
    a = _make(tmp_path)
    a._model = True
    a.base_url = "http://127.0.0.1:18094"
    a._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return a


# ---------------------------------------------------------------- 构造与命令行

def test_adapter_is_an_audio_inference_adapter(tmp_path):
    a = _make(tmp_path)
    assert isinstance(a, InferenceAdapter)
    assert a.modality == MediaModality.AUDIO
    assert a.runtime_id == "fish-speech"
    assert a.estimated_vram_mb == 44000
    assert not a.is_loaded and a.base_url is None and a.pid is None


def test_the_card_is_required(tmp_path):
    """没有默认卡:漏写 gpu_uuid 就起不来,而不是 44 GiB 静默落到推理服务那张卡上。"""
    with pytest.raises(ValueError, match="gpu_uuid"):
        _make(tmp_path, gpu_uuid=None)


def test_argv_runs_the_official_server_from_the_runtime(tmp_path, runtime):
    argv = _make(tmp_path)._build_argv(18094)
    assert argv == [
        str(runtime / ".venv" / "bin" / "python"), "tools/api_server.py",
        "--listen", "127.0.0.1:18094",
        "--llama-checkpoint-path", str(tmp_path / "model"),
        "--device", "cuda:0",
    ]


def test_a_relative_model_path_resolves_under_the_models_root(tmp_path, runtime, monkeypatch):
    from src.config import get_settings
    monkeypatch.setattr(get_settings(), "LOCAL_MODELS_PATH", str(tmp_path / "root"))
    a = FishSpeechAdapter(paths={"main": "speech/fishaudio-drama-3"}, gpu_uuid=_UUID)
    assert a._build_argv(1)[5] == str(tmp_path / "root" / "speech/fishaudio-drama-3")


def test_env_pins_the_card_by_uuid_and_stays_offline(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    env = _make(tmp_path)._build_env()
    assert env["CUDA_VISIBLE_DEVICES"] == _UUID
    assert env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert env["HF_HUB_OFFLINE"] == "1" and env["TRANSFORMERS_OFFLINE"] == "1"
    assert env["NO_PROXY"] == "127.0.0.1,localhost"


# ---------------------------------------------------------------- 生命周期

@pytest.mark.asyncio
async def test_load_spawns_in_its_own_group_from_the_runtime_dir(tmp_path, runtime):
    a = _make(tmp_path)
    health = [False, True]

    async def _health():
        return health.pop(0)

    with patch("subprocess.Popen", return_value=_proc()) as popen, \
         patch.object(a, "_health_check", side_effect=_health), \
         patch.object(a, "_free_port", return_value=18094), \
         patch("asyncio.sleep", new_callable=AsyncMock):
        await a.load("cuda:0")          # device index 被忽略:钉卡走 UUID

    assert a.is_loaded and a.base_url == "http://127.0.0.1:18094" and a.pid == 4242
    kw = popen.call_args.kwargs
    assert kw["start_new_session"] is True
    assert kw["env"]["CUDA_VISIBLE_DEVICES"] == _UUID
    assert Path(kw["cwd"]) == runtime      # `tools/api_server.py` 是相对运行目录的
    assert a.runtime_version == "v3.0.0"


@pytest.mark.asyncio
async def test_load_without_a_prepared_runtime_says_so_and_spawns_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime_install.PreparedRuntimeInstaller, "root", tmp_path / "nowhere")
    a = _make(tmp_path)
    with patch("subprocess.Popen") as popen:
        with pytest.raises(RuntimeError, match="未准备"):
            await a.load("cuda:0")
    popen.assert_not_called()
    assert not a.is_loaded


@pytest.mark.asyncio
async def test_a_child_that_exits_fails_the_load_with_its_last_output(tmp_path, runtime):
    a = _make(tmp_path)
    proc = _proc(poll=1, lines=("torch.OutOfMemoryError: CUDA out of memory.\n",))
    with patch("subprocess.Popen", return_value=proc), \
         patch.object(a, "_health_check", new_callable=AsyncMock, return_value=False), \
         patch("asyncio.sleep", new_callable=AsyncMock), \
         patch.object(a, "_kill_process") as kill:
        with pytest.raises(RuntimeError, match="OutOfMemoryError"):
            await a.load("cuda:0")
    assert not a.is_loaded and a.base_url is None
    kill.assert_called()


@pytest.mark.asyncio
async def test_a_child_that_never_gets_healthy_is_killed(tmp_path, runtime):
    """起到一半超时不能留下占着 44 GiB 的孤儿。"""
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
    a.base_url = "http://127.0.0.1:1"
    proc = MagicMock()
    proc.pid = 525252
    a._process = proc
    sent: list = []
    with patch.object(ss, "safe_killpg",
                      side_effect=lambda pid, sig, **kw: sent.append((pid, sig)) or True):
        a.unload()
    assert sent[0] == (525252, signal.SIGTERM)
    proc.wait.assert_called()
    assert not a.is_loaded and a._process is None and a.base_url is None


# ---------------------------------------------------------------- 请求

@pytest.mark.asyncio
async def test_speak_posts_the_payload_and_returns_the_audio(tmp_path):
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["json"] = __import__("json").loads(request.content)
        return httpx.Response(200, content=b"RIFFxxxx")

    a = _loaded(tmp_path, handler)
    payload = {"text": "<|speaker:0|>你好<|speaker:1|>你好", "format": "wav"}
    assert await a.speak(payload) == b"RIFFxxxx"
    assert seen["url"] == "http://127.0.0.1:18094/v1/tts"
    assert seen["json"] == payload


@pytest.mark.asyncio
async def test_speak_reports_what_the_server_refused(tmp_path):
    a = _loaded(tmp_path, lambda r: httpx.Response(413, text="Text is too long, max length is 10"))
    with pytest.raises(FishSpeechError) as e:
        await a.speak({"text": "x" * 11})
    assert e.value.status == 413
    assert "Text is too long" in e.value.detail


@pytest.mark.asyncio
async def test_speak_on_an_unloaded_adapter_is_refused(tmp_path):
    with pytest.raises(RuntimeError, match="not loaded"):
        await _make(tmp_path).speak({"text": "hi"})


@pytest.mark.asyncio
async def test_infer_without_a_reference_uses_the_models_own_voice(tmp_path):
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["json"] = __import__("json").loads(request.content)
        return httpx.Response(200, content=_wav(1.0))

    a = _loaded(tmp_path, handler)
    result = await a.infer(AudioRequest(request_id="r1", text="你好"))
    assert seen["json"] == {"text": "你好", "format": "wav"}
    assert result.media_type == "audio/wav"
    assert result.metadata == {"sample_rate": 44100, "duration_seconds": 1.0, "format": "wav"}
    assert result.usage.audio_seconds == 1.0


@pytest.mark.asyncio
async def test_infer_sends_the_reference_clip_with_its_transcript(tmp_path):
    clip = tmp_path / "ref.wav"
    clip.write_bytes(_wav(0.5))
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["json"] = __import__("json").loads(request.content)
        return httpx.Response(200, content=_wav(2.0))

    a = _loaded(tmp_path, handler)
    result = await a.infer(AudioRequest(
        request_id="r2", text="你好", reference_audio=str(clip), reference_text="参考文字稿"))
    refs = seen["json"]["references"]
    assert len(refs) == 1 and refs[0]["text"] == "参考文字稿"
    assert base64.b64decode(refs[0]["audio"]) == clip.read_bytes()
    assert result.metadata["duration_seconds"] == 2.0


@pytest.mark.asyncio
async def test_infer_with_a_missing_reference_clip_never_reaches_the_server(tmp_path):
    called = []
    a = _loaded(tmp_path, lambda r: called.append(r) or httpx.Response(200, content=_wav()))
    with pytest.raises(FileNotFoundError):
        await a.infer(AudioRequest(
            request_id="r3", text="你好", reference_audio=str(tmp_path / "gone.wav")))
    assert called == []


@pytest.mark.asyncio
async def test_infer_rejects_an_answer_that_is_not_wav(tmp_path):
    a = _loaded(tmp_path, lambda r: httpx.Response(200, content=b"<html>oops</html>"))
    with pytest.raises(FishSpeechError, match="WAV"):
        await a.infer(AudioRequest(request_id="r4", text="你好"))


# ---------------------------------------------------------------- 在途计数(GPU 1 让位)

@pytest.mark.asyncio
async def test_fish_counts_requests_in_flight(tmp_path):
    """speak / infer 进行中 active_requests() 报在途数,结束(含出错)回到 0 ——
    GPU 1 让位据此判断它在忙,不再只能按 last_used 猜。"""
    import asyncio

    entered = asyncio.Event()
    release = asyncio.Event()
    answer = {"status": 200}

    async def handler(request: httpx.Request) -> httpx.Response:
        entered.set()
        await release.wait()
        return httpx.Response(answer["status"], content=_wav(0.1))

    a = _loaded(tmp_path, handler)
    assert await a.active_requests() == 0

    task = asyncio.create_task(a.speak({"text": "hi"}))
    await entered.wait()
    assert await a.active_requests() == 1
    release.set()
    await task
    assert await a.active_requests() == 0

    entered.clear()
    release.clear()
    task = asyncio.create_task(a.infer(AudioRequest(request_id="r5", text="你好")))
    await entered.wait()
    assert await a.active_requests() == 1
    release.set()
    await task
    assert await a.active_requests() == 0

    answer["status"] = 500
    with pytest.raises(FishSpeechError):
        await a.speak({"text": "hi"})
    assert await a.active_requests() == 0
    with pytest.raises(FileNotFoundError):
        await a.infer(AudioRequest(
            request_id="r6", text="你好", reference_audio=str(tmp_path / "gone.wav")))
    assert await a.active_requests() == 0
