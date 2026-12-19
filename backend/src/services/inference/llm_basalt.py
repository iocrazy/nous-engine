from __future__ import annotations

import asyncio
import logging
import re
import subprocess
import time
from typing import Any

import httpx

from src.services.inference.local_chat import LocalChatAdapter

logger = logging.getLogger(__name__)
_CONTROL = "/usr/local/lib/nous-engine/basalt-control"


class ManagedBasaltAdapter(LocalChatAdapter):
    runtime_name = "Basalt"
    runtime_id = "basalt"
    service_name = "basalt"
    supports_gpu_selection = False
    unload_frees_gpu = True  # unload 停它的 systemd 实例

    def __init__(
        self,
        paths: dict[str, str],
        device: str = "cuda",
        *,
        basalt_url: str,
        basalt_instance: str,
        basalt_model: str,
        basalt_gpu: int,
        max_model_len: int = 8192,
        vram_reserve_mib: int = 24576,
        startup_timeout: float = 600,
        startup_poll_interval: float = 2,
        **kwargs: Any,
    ):
        if not re.fullmatch(r"[a-z0-9](?:[a-z0-9_-]{0,62}[a-z0-9])?", basalt_instance):
            raise ValueError("Basalt 实例名无效")
        if not basalt_model.strip():
            raise ValueError("Basalt 模型别名不能为空")
        super().__init__(paths, device, base_url=basalt_url, **kwargs)
        self.upstream_model = basalt_model
        self._instance = basalt_instance
        self._gpu = basalt_gpu
        self._context = max_model_len
        self._reserve_mib = vram_reserve_mib
        self._startup_timeout = startup_timeout
        self._startup_poll_interval = startup_poll_interval

    def _control(self, action: str) -> None:
        command = ["sudo", "-n", _CONTROL, action, self._instance]
        if action == "start":
            command.extend([str(self._context), str(self._reserve_mib)])
        try:
            subprocess.run(
                command,
                capture_output=True, text=True, timeout=120, check=True,
            )
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"Basalt {action} 失败：{(exc.stderr or exc.stdout).strip()[-500:]}") from exc
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f"Basalt {action} 失败：{exc}") from exc

    def _validate_ready_model(self, status: dict[str, Any]) -> None:
        super()._validate_ready_model(status)
        if status.get("api_key"):
            raise ValueError("托管 Basalt 必须在回环地址提供无密钥接口")

    async def load(self, device: str | None = None) -> None:
        expected = f"cuda:{self._gpu}"
        if (device or self.device) != expected:
            raise RuntimeError(f"Basalt 实例 {self._instance} 固定使用 {expected}")
        start = asyncio.create_task(asyncio.to_thread(self._control, "start"))
        try:
            await asyncio.shield(start)
            deadline = time.monotonic() + self._startup_timeout
            while True:
                try:
                    await super().load(device)
                    break
                except RuntimeError as exc:
                    if time.monotonic() >= deadline:
                        raise RuntimeError(f"Basalt 启动超时：{exc}") from exc
                    await asyncio.to_thread(self._control, "check")
                    await asyncio.sleep(self._startup_poll_interval)
            if self.max_model_len != self._context:
                raise RuntimeError(f"Basalt 实际上下文 {self.max_model_len} 与配置 {self._context} 不符")
            try:
                response = await self._require_client().get(f"{self.base_url}/v1/status", timeout=3)
                status = response.raise_for_status().json()
                version = status.get("engine") if isinstance(status, dict) else None
                self.runtime_version = version if isinstance(version, str) else None
            except (httpx.HTTPError, ValueError):
                self.runtime_version = None
        except BaseException:
            try:
                await start
                await asyncio.to_thread(self._control, "stop")
            except Exception:
                logger.exception("Failed to clean up Basalt instance %s", self._instance)
            finally:
                self._model = None
                await self._require_client().aclose()
                self._client = None
            raise

    def unload(self) -> None:
        if self.is_loaded:
            self._control("stop")
        super().unload()
