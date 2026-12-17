"""ShotBoundaryAdapter — 把 TransNetV2 镜头边界子进程纳入 ModelManager 统一生命周期。

契约与 `asr_sglang.SGLangOmniAdapter` 同款(load / unload / health / base_url / _port / pid /
is_loaded),数据也不走 `infer()`:`POST /v1/shot-boundaries`(routes/shot_boundaries.py)
直连本适配器的 `base_url`。差异:

1. 子进程是本仓库自己的 `python -m src.services.shot_boundary.server`,用 backend 自己的
   解释器(`sys.executable`;生产 venv 装了 inference extra,有 torch),不是独立 venv。
2. 端口每次 load 现取一个空闲的,不做「接管已在跑的实例」—— 没有固定端口可认,
   上一个子进程由 unload 的 killpg 收掉。
3. `gpu_uuid` 与 `sha256` **必填、没有缺省**。SGLangOmniAdapter 给了缺省 UUID 并靠一条测试
   盯着它与 yaml 一致;这里干脆不给,漏写就在构造时报错,而不是静默落到别的卡上。

钉卡用 UUID 而不是 ModelManager 传进来的 device index,理由同 asr_sglang 差异点 2:
torch 默认 FASTEST_FIRST 枚举不跟 PCI 序,裸 index 会落到哪张卡不可预期。
"""
from __future__ import annotations

import asyncio
import logging
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import httpx

from src.services.inference.base import (
    InferenceAdapter,
    InferenceRequest,
    InferenceResult,
    MediaModality,
)

logger = logging.getLogger(__name__)

SERVER_MODULE = "src.services.shot_boundary.server"


def _backend_dir() -> Path:
    """`src` 的父目录 —— 子进程的 cwd,`-m src.…` 才 import 得到。
    backend/src/services/inference/shot_boundary.py → parents[3] = backend。"""
    return Path(__file__).resolve().parents[3]


class ShotBoundaryAdapter(InferenceAdapter):
    """load()   → 起子进程(独立进程组)→ 等 /health 200
    unload() → safe_killpg 杀整进程组(SIGTERM → 等退出 → 超时 SIGKILL)→ 释放显存
    infer()  → 未实现(数据面直连 base_url 的 /v1/probabilities)
    """

    runtime_id = "shot-boundary"
    runtime_name = "TransNetV2"
    modality = MediaModality.VIDEO
    # 2026-12-17 Pro 5000 实测进程占用 674 MiB(一次一个 100 帧窗口,fp32),留余量。
    # 与 configs/models.d/transnetv2.yaml 的 vram_mb 同一个数。
    estimated_vram_mb = 800

    def __init__(
        self,
        paths: dict[str, str],
        device: str = "cuda",
        *,
        gpu_uuid: str | None = None,
        sha256: str | None = None,
        weights_file: str = "transnetv2-pytorch-weights.pth",
        max_frames: int = 200_000,
        startup_timeout: int = 120,
        kill_timeout: int = 15,
        **kwargs: Any,
    ):
        super().__init__(paths=paths, device=device)
        if not gpu_uuid:
            raise ValueError("ShotBoundaryAdapter: params.gpu_uuid is required (no default card)")
        if not sha256:
            raise ValueError("ShotBoundaryAdapter: params.sha256 (of the weights file) is required")
        self._gpu_uuid = gpu_uuid
        self._sha256 = sha256
        self._weights_file = weights_file
        self._max_frames = int(max_frames)
        self._startup_timeout = startup_timeout
        self._kill_timeout = kill_timeout

        self._port = 0
        self.base_url: str | None = None
        self._process: subprocess.Popen | None = None
        # trust_env=False:只连本机子进程,绕开本机代理(同 vLLM / SGLang adapter)。
        self._client: httpx.AsyncClient | None = httpx.AsyncClient(
            timeout=30, limits=httpx.Limits(max_connections=10), trust_env=False)
        self._stdout_tail: deque[str] = deque(maxlen=200)
        self._drain_thread: threading.Thread | None = None

    # ------------------------------------------------------------------
    # 子进程构建
    # ------------------------------------------------------------------

    def _weights_path(self) -> Path:
        from src.config import get_settings  # noqa: PLC0415

        main = Path(self.paths.get("main", ""))
        if not main.is_absolute():
            main = Path(get_settings().LOCAL_MODELS_PATH) / main
        return main / self._weights_file

    def _build_argv(self, port: int) -> list[str]:
        return [
            sys.executable, "-m", SERVER_MODULE,
            "--weights", str(self._weights_path()),
            "--sha256", self._sha256,
            "--host", "127.0.0.1",
            "--port", str(port),
            "--max-frames", str(self._max_frames),
        ]

    def _build_env(self) -> dict[str, str]:
        env = dict(os.environ)
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = self._gpu_uuid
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
        port = self._free_port()
        self._port = port
        self.base_url = f"http://127.0.0.1:{port}"
        argv = self._build_argv(port)
        logger.info("Starting shot-boundary server on GPU %s port %d", self._gpu_uuid, port)
        self._process = subprocess.Popen(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=self._build_env(),
            cwd=str(_backend_dir()),
            start_new_session=True,  # 独立进程组 → unload 时 killpg 收整组
        )
        self._stdout_tail.clear()
        self._drain_thread = threading.Thread(
            target=self._drain_stdout, name=f"shot-boundary-stdout-{port}", daemon=True)
        self._drain_thread.start()

        start = time.monotonic()
        try:
            while True:
                if self._process.poll() is not None:
                    if self._drain_thread is not None:
                        self._drain_thread.join(timeout=1.0)
                    tail = "".join(self._stdout_tail)[-400:]
                    raise RuntimeError(
                        f"shot-boundary server failed to start "
                        f"(exit {self._process.returncode}): {tail}")
                if await self._health_check():
                    self._model = True
                    logger.info(
                        "shot-boundary server ready in %.1fs at %s",
                        time.monotonic() - start, self.base_url)
                    return
                if time.monotonic() - start >= self._startup_timeout:
                    raise RuntimeError(
                        f"shot-boundary server did not become healthy within "
                        f"{self._startup_timeout}s")
                await asyncio.sleep(1)
        except BaseException:
            # 含取消:起到一半被取消也不能留下占着显存的孤儿。
            self._kill_process()
            self.base_url = None
            raise

    def unload(self) -> None:
        if self._process is not None:
            logger.info("Unloading shot-boundary server (port %s)", self._port)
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
                        "shot-boundary server 未在 %ds 内退出,升级 SIGKILL", self._kill_timeout)
                    safe_killpg(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=5)
        except Exception as e:  # noqa: BLE001 — kill best-effort,不冒泡挡 unload
            logger.warning("Error killing shot-boundary server: %s", e)
        finally:
            self._process = None

    def _close_client(self) -> None:
        """unload 是 sync 且可能在 to_thread 线程里跑(同 SGLangOmniAdapter._close_client)。"""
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
            resp = await client.get(f"{self.base_url}/health", timeout=3)
            return resp.status_code == 200
        except Exception:  # noqa: BLE001 — 探活:任何失败都是「不健康」
            return False

    async def infer(self, req: InferenceRequest) -> InferenceResult:
        raise NotImplementedError(
            "ShotBoundaryAdapter 不经 infer():/v1/shot-boundaries 直连 base_url 的 "
            "/v1/probabilities(见 routes/shot_boundaries.py)")
