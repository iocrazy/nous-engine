"""FishSpeechAdapter — 把 Fish 官方推理服务端(fish-speech `tools/api_server.py`)纳入
ModelManager 统一生命周期,用来跑 Fish Audio Drama 3。

为什么是官方服务端而不是 SGLang-Omni(本机 MOSS ASR 用的那个):2026-12-17 真机实测,
SGLang-Omni main 对 Drama 3 只支持单角色,官方服务端支持 0–15 号角色且显存少 4 GiB。
完整对比见 docs/superpowers/specs/2026-12-17-tts-all-in-one-design.md。

契约与 `shot_boundary.ShotBoundaryAdapter` 同款(load / unload / base_url / pid / is_loaded),
差异:

1. 子进程跑在**独立运行时**里:`$NOUS_RUNTIME_ROOT/fish-speech/current`(由
   `infra/prepare-fish-speech-runtime.sh` 准备,钉提交),cwd 是该目录 —— `tools/api_server.py`
   是相对它的路径,服务端自己也按 cwd 找配置。
2. 两个请求入口:
   - `infer(AudioRequest)`:通用 TTS 契约(单段参考音),画布 `tts_engine` 节点等现有调用方直接可用;
   - `speak(payload)`:原样转给 `/v1/tts`,多角色 / 多段参考 / 采样参数都走它。
3. `gpu_uuid` **必填、没有缺省**:这个模型占 ~43 GiB,漏写时静默落到别的卡上比起不来更糟。

钉卡用 UUID 而不是 ModelManager 传进来的 device index(理由同 asr_sglang):torch 默认
FASTEST_FIRST 枚举不跟 PCI 序。进程内只可见这一张卡,所以 `--device cuda:0` 就是它。
"""
from __future__ import annotations

import asyncio
import base64
import io
import logging
import os
import signal
import socket
import subprocess
import threading
import time
import wave
from collections import deque
from pathlib import Path
from typing import Any

import httpx

from src.services.inference.base import (
    AudioRequest,
    InferenceAdapter,
    InferenceRequest,
    InferenceResult,
    MediaModality,
    UsageMeter,
)

logger = logging.getLogger(__name__)

SERVER_SCRIPT = "tools/api_server.py"


class FishSpeechError(RuntimeError):
    """服务端拒绝了请求,或答了不是音频的东西。`status` 是它的 HTTP 状态码。"""

    def __init__(self, status: int, detail: str):
        super().__init__(f"fish-speech server answered HTTP {status}: {detail}")
        self.status = status
        self.detail = detail


def wav_info(data: bytes) -> tuple[int, float]:
    """(采样率, 秒数)。不是 WAV 就抛 FishSpeechError —— 不拿 0 秒时长糊弄调用方。"""
    try:
        with wave.open(io.BytesIO(data)) as w:
            rate = w.getframerate()
            return rate, round(w.getnframes() / rate, 3)
    except (wave.Error, EOFError, ZeroDivisionError) as e:
        raise FishSpeechError(200, f"answer is not a WAV file ({e}): {data[:40]!r}") from e


class FishSpeechAdapter(InferenceAdapter):
    """load()   → 起官方服务端子进程(独立进程组)→ 等 /v1/health 200
    unload() → safe_killpg 杀整进程组(SIGTERM → 等退出 → 超时 SIGKILL)→ 释放显存
    """

    runtime_id = "fish-speech"
    runtime_name = "Fish Speech"
    modality = MediaModality.AUDIO
    # 2026-12-17 Pro 6000 实测:进程实占 43,225 MiB(torch 峰值 42.9 GiB,含 12 句长对白)。
    # 与 configs/models.d/fishaudio_drama3.yaml 的 vram_mb 同一个数。
    estimated_vram_mb = 44000

    def __init__(
        self,
        paths: dict[str, str],
        device: str = "cuda",
        *,
        gpu_uuid: str | None = None,
        startup_timeout: int = 600,
        kill_timeout: int = 30,
        request_timeout: int = 600,
        **kwargs: Any,
    ):
        super().__init__(paths=paths, device=device)
        if not gpu_uuid:
            raise ValueError("FishSpeechAdapter: params.gpu_uuid is required (no default card)")
        self._gpu_uuid = gpu_uuid
        self._startup_timeout = startup_timeout
        self._kill_timeout = kill_timeout
        self._request_timeout = request_timeout

        self._port = 0
        self.base_url: str | None = None
        self.runtime_version: str | None = None
        self._process: subprocess.Popen | None = None
        # trust_env=False:只连本机子进程,绕开本机代理(同 vLLM / SGLang adapter)。
        self._client: httpx.AsyncClient | None = httpx.AsyncClient(
            limits=httpx.Limits(max_connections=10), trust_env=False)
        self._stdout_tail: deque[str] = deque(maxlen=200)
        self._drain_thread: threading.Thread | None = None
        # 在途请求数(speak / infer 进入 +1、finally −1),给 GPU 1 让位判断在忙用。
        # 只在事件循环里改,不用锁。
        self._in_flight = 0

    # ------------------------------------------------------------------
    # 子进程构建
    # ------------------------------------------------------------------

    @staticmethod
    def _runtime_dir() -> Path:
        from src.services.inference.runtime_install import FISH_SPEECH_RUNTIME  # noqa: PLC0415

        return FISH_SPEECH_RUNTIME.selected_directory()

    def _model_dir(self) -> Path:
        from src.config import get_settings  # noqa: PLC0415

        main = Path(self.paths.get("main", ""))
        if not main.is_absolute():
            main = Path(get_settings().LOCAL_MODELS_PATH) / main
        return main

    def _build_argv(self, port: int) -> list[str]:
        return [
            str(self._runtime_dir() / ".venv" / "bin" / "python"), SERVER_SCRIPT,
            "--listen", f"127.0.0.1:{port}",
            "--llama-checkpoint-path", str(self._model_dir()),
            "--device", "cuda:0",
        ]

    def _build_env(self) -> dict[str, str]:
        env = dict(os.environ)
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = self._gpu_uuid
        # 权重是本地全量检出;强制离线,免得经本机代理去探 huggingface.co 拖慢冷启。
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env["NO_PROXY"] = "127.0.0.1,localhost"
        return env

    @staticmethod
    def _free_port() -> int:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------

    async def load(self, device: str | None = None) -> None:
        """起子进程并等健康。**忽略 device index**:钉卡由 gpu_uuid 负责。"""
        runtime = self._runtime_dir()
        if not (runtime / SERVER_SCRIPT).is_file() or not (runtime / ".venv/bin/python").is_file():
            raise RuntimeError(
                f"Fish Speech 运行时未准备({runtime}):先在生产机跑 "
                "infra/prepare-fish-speech-runtime.sh")
        port = self._free_port()
        self._port = port
        self.base_url = f"http://127.0.0.1:{port}"
        logger.info("Starting fish-speech server on GPU %s port %d", self._gpu_uuid, port)
        self._process = subprocess.Popen(
            self._build_argv(port),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=self._build_env(),
            cwd=str(runtime),
            start_new_session=True,  # 独立进程组 → unload 时 killpg 收整组
        )
        self.runtime_version = runtime.name
        self._stdout_tail.clear()
        self._drain_thread = threading.Thread(
            target=self._drain_stdout, name=f"fish-speech-stdout-{port}", daemon=True)
        self._drain_thread.start()

        start = time.monotonic()
        try:
            while True:
                if self._process.poll() is not None:
                    if self._drain_thread is not None:
                        self._drain_thread.join(timeout=1.0)
                    tail = "".join(self._stdout_tail)[-600:]
                    raise RuntimeError(
                        f"fish-speech server failed to start "
                        f"(exit {self._process.returncode}): {tail}")
                if await self._health_check():
                    self._model = True
                    logger.info(
                        "fish-speech server ready in %.1fs at %s",
                        time.monotonic() - start, self.base_url)
                    return
                if time.monotonic() - start >= self._startup_timeout:
                    raise RuntimeError(
                        f"fish-speech server did not become healthy within "
                        f"{self._startup_timeout}s")
                await asyncio.sleep(2)
        except BaseException:
            # 含取消:起到一半被取消也不能留下占着 ~43 GiB 的孤儿。
            self._kill_process()
            self.base_url = None
            raise

    def unload(self) -> None:
        if self._process is not None:
            logger.info("Unloading fish-speech server (port %s)", self._port)
            self._kill_process()
        self._model = None
        self.base_url = None
        self._close_client()

    def _kill_process(self) -> None:
        from src.services.safe_signal import safe_killpg  # noqa: PLC0415

        proc = self._process
        if proc is None:
            return
        try:
            # safe_killpg 拒 pgid<=1(广播防护),拒了就不等。
            if safe_killpg(proc.pid, signal.SIGTERM):
                try:
                    proc.wait(timeout=self._kill_timeout)  # 等退出 = 等显存释放
                except subprocess.TimeoutExpired:
                    logger.warning(
                        "fish-speech server 未在 %ds 内退出,升级 SIGKILL", self._kill_timeout)
                    safe_killpg(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=5)
        except Exception as e:  # noqa: BLE001 — kill best-effort,不冒泡挡 unload
            logger.warning("Error killing fish-speech server: %s", e)
        finally:
            self._process = None

    def _close_client(self) -> None:
        """unload 是 sync 且可能在 to_thread 线程里跑(同 ShotBoundaryAdapter._close_client)。"""
        client = self._client
        if client is None:
            return
        self._client = None
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        try:
            if loop is not None and loop.is_running():
                loop.create_task(client.aclose())
            else:
                asyncio.run(client.aclose())
        except Exception:  # noqa: BLE001 — 关闭 best-effort
            pass

    def _drain_stdout(self) -> None:
        """后台线程持续读子进程输出进有界 deque,防 PIPE 填满阻塞子进程。"""
        proc = self._process
        if proc is None or proc.stdout is None:
            return
        try:
            for line in proc.stdout:
                self._stdout_tail.append(line)
        except Exception:  # noqa: BLE001
            pass

    @property
    def pid(self) -> int | None:
        return self._process.pid if self._process is not None else None

    async def _health_check(self) -> bool:
        client = self._client
        if client is None or not self.base_url:
            return False
        try:
            resp = await client.get(f"{self.base_url}/v1/health", timeout=3)
            return resp.status_code == 200
        except Exception:  # noqa: BLE001 — 探活:任何失败都是「不健康」
            return False

    # ------------------------------------------------------------------
    # 请求
    # ------------------------------------------------------------------

    async def active_requests(self) -> int:
        """本适配器发出、还没收到答复的请求数(spec 2026-12-18 gpu1-yield)。

        官方服务端不报队列;所有请求都从这个适配器出去(画布节点、语音多合一),所以自己数
        就是准的。>0 时 GPU 1 让位不会卸它,不论 last_used 多久以前。
        """
        return self._in_flight

    async def speak(self, payload: dict[str, Any]) -> bytes:
        """把 payload 原样交给服务端的 `/v1/tts`,返回音频字节。

        payload 是官方的 ServeTTSRequest:`text`(可带 `<|speaker:N|>` 与方括号标签)、
        `references: [{audio: <base64>, text, speaker?}]`、`format`、`temperature`、`top_p`、
        `max_new_tokens` 等。校验留给服务端,它答非 200 时抛 FishSpeechError。
        """
        self._in_flight += 1
        try:
            return await self._post_tts(payload)
        finally:
            self._in_flight -= 1

    async def _post_tts(self, payload: dict[str, Any]) -> bytes:
        client = self._client
        if not self.is_loaded or client is None or not self.base_url:
            raise RuntimeError("fish-speech server is not loaded")
        resp = await client.post(
            f"{self.base_url}/v1/tts", json=payload, timeout=self._request_timeout)
        if resp.status_code != 200:
            raise FishSpeechError(resp.status_code, resp.text[:300])
        return resp.content

    async def infer(self, req: InferenceRequest) -> InferenceResult:
        if not isinstance(req, AudioRequest):
            raise TypeError(f"FishSpeechAdapter expects AudioRequest, got {type(req).__name__}")
        # 整个 infer(含读参考音)算一个在途请求;里面走 _post_tts,不经 speak,不重复计数。
        self._in_flight += 1
        try:
            return await self._infer_audio(req)
        finally:
            self._in_flight -= 1

    async def _infer_audio(self, req: AudioRequest) -> InferenceResult:
        payload: dict[str, Any] = {"text": req.text, "format": "wav"}
        if req.reference_audio:
            clip = await asyncio.to_thread(Path(req.reference_audio).read_bytes)
            payload["references"] = [{
                "audio": base64.b64encode(clip).decode(),
                "text": req.reference_text or "",
            }]
        t0 = time.monotonic()
        audio = await self._post_tts(payload)
        sample_rate, seconds = wav_info(audio)
        return InferenceResult(
            media_type="audio/wav",
            data=audio,
            metadata={"sample_rate": sample_rate, "duration_seconds": seconds, "format": "wav"},
            usage=UsageMeter(
                audio_seconds=seconds, latency_ms=int((time.monotonic() - t0) * 1000)),
        )
