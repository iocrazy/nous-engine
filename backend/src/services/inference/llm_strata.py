"""External and managed Strata adapters."""
from __future__ import annotations

import asyncio
import re
import subprocess
import time
from typing import Any

from src.services.inference.local_chat import LocalChatAdapter
from src.services.inference.runtime_catalog import strata_version


class StrataAdapter(LocalChatAdapter):
    runtime_id = "strata"
    runtime_name = "Strata"
    service_name = "strata"

    def __init__(self, paths: dict[str, str], device: str = "cuda", *, strata_base_url: str, **kwargs: Any):
        super().__init__(paths, device, base_url=strata_base_url, **kwargs)


_STRATA_INSTANCE_RE = re.compile(r"[a-z0-9](?:[a-z0-9_-]{0,62}[a-z0-9])?")
_STRATA_CONTROL_HELPER = "/usr/local/lib/nous-engine/strata-control"


class StrataConfigurationError(RuntimeError):
    pass


class StrataSystemdController:
    """Call the root-owned, argument-validating Strata service helper."""

    def __init__(
        self,
        instance: str,
        *,
        command_timeout: float = 120,
        _run: Any = subprocess.run,
    ) -> None:
        if _STRATA_INSTANCE_RE.fullmatch(instance) is None:
            raise ValueError(
                "strata_instance 只允许小写字母、数字、下划线和连字符，长度 1-64"
            )
        self.instance = instance
        self.command_timeout = command_timeout
        self._run = _run

    def _invoke(self, action: str) -> None:
        try:
            result = self._run(
                ["sudo", "-n", _STRATA_CONTROL_HELPER, action, self.instance],
                capture_output=True,
                text=True,
                timeout=self.command_timeout,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f"Strata systemd {action} 调用失败: {exc}") from exc
        if result.returncode != 0:
            detail = (result.stderr or result.stdout or "无输出").strip()[-500:]
            raise RuntimeError(
                f"Strata systemd {action} 失败(退出码 {result.returncode}): {detail}"
            )

    def start(self) -> None:
        self._invoke("start")

    def stop(self) -> None:
        self._invoke("stop")


class ManagedStrataAdapter(StrataAdapter):
    """Manage a dedicated Strata systemd instance and proxy its local API."""

    def __init__(
        self,
        paths: dict[str, str],
        device: str = "cuda",
        *,
        strata_base_url: str,
        strata_instance: str,
        max_model_len: int | None = None,
        strata_context_presets: dict[str | int, str] | None = None,
        startup_timeout: float = 900,
        startup_poll_interval: float = 2,
        shutdown_timeout: float = 120,
        _controller: StrataSystemdController | None = None,
        **kwargs: Any,
    ) -> None:
        presets: dict[int, str] = {}
        for raw_context, instance in (strata_context_presets or {}).items():
            try:
                context = int(raw_context)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Strata 上下文档位非法: {raw_context!r}") from exc
            if context <= 0 or isinstance(raw_context, bool):
                raise ValueError(f"Strata 上下文档位必须是正整数: {raw_context!r}")
            if not isinstance(instance, str):
                raise ValueError(f"Strata 实例名必须是字符串: {instance!r}")
            presets[context] = instance

        if max_model_len is not None:
            if isinstance(max_model_len, bool) or max_model_len <= 0:
                raise ValueError("max_model_len 必须是正整数")
            if presets and max_model_len not in presets:
                raise ValueError(
                    f"Strata 不支持 {max_model_len} token 上下文;可选: {sorted(presets)}"
                )
            strata_instance = presets.get(max_model_len, strata_instance)

        super().__init__(
            paths=paths,
            device=device,
            strata_base_url=strata_base_url,
            **kwargs,
        )
        self._expected_max_model_len = max_model_len
        if max_model_len is not None:
            self.max_model_len = max_model_len
        if startup_timeout <= 0 or startup_poll_interval <= 0 or shutdown_timeout <= 0:
            raise ValueError("Strata 启停超时和轮询间隔必须大于 0")
        self._startup_timeout = startup_timeout
        self._startup_poll_interval = startup_poll_interval
        self._controller = _controller or StrataSystemdController(
            strata_instance,
            command_timeout=shutdown_timeout,
        )

    async def load(self, device: str | None = None) -> None:
        try:
            await asyncio.to_thread(self._controller.start)
        except Exception:
            await self._require_client().aclose()
            self._client = None
            raise
        deadline = time.monotonic() + self._startup_timeout
        last_error = "服务尚未就绪"
        try:
            while time.monotonic() < deadline:
                try:
                    await super().load(device)
                    if (
                        self._expected_max_model_len is not None
                        and self.max_model_len != self._expected_max_model_len
                    ):
                        raise StrataConfigurationError(
                            "Strata 实例上下文与所选档位不一致:"
                            f"期望 {self._expected_max_model_len},实际 {self.max_model_len}"
                        )
                    self.runtime_version = strata_version()
                    return
                except StrataConfigurationError:
                    raise
                except RuntimeError as exc:
                    last_error = str(exc)
                await asyncio.sleep(self._startup_poll_interval)
            raise RuntimeError(
                f"Strata 在 {self._startup_timeout:g}s 内未就绪: {last_error}"
            )
        except BaseException:
            self._model = None
            try:
                await asyncio.to_thread(self._controller.stop)
            except Exception:
                pass
            await self._require_client().aclose()
            self._client = None
            raise

    def unload(self) -> None:
        self._controller.stop()
        super().unload()
