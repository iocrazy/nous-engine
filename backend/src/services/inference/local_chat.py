"""Transport for local OpenAI-compatible chat servers."""
from __future__ import annotations

import asyncio
import ipaddress
import json
import time
import urllib.parse
from collections.abc import AsyncIterator
from typing import Any

import httpx

from src.services.inference.base import (
    InferenceAdapter,
    InferenceRequest,
    InferenceResult,
    MediaModality,
    StreamEvent,
    TextRequest,
    UsageMeter,
)


class LocalChatAdapter(InferenceAdapter):
    """Connect ModelManager to a local chat runtime."""

    modality = MediaModality.TEXT
    # unload 只关 HTTP 连接,服务进程不归它管:卸了腾不出显存(GPU 1 让位不挑它)。
    # 自己启停服务的子类(ManagedStrataAdapter / ManagedBasaltAdapter)改回 True。
    unload_frees_gpu = False
    runtime_name: str
    service_name: str
    runtime_version: str | None = None
    upstream_model: str | None = None

    def __init__(
        self,
        paths: dict[str, str],
        device: str = "cuda",
        *,
        base_url: str,
        request_timeout: float = 300,
        _transport: httpx.AsyncBaseTransport | None = None,
        **kwargs: Any,
    ):
        super().__init__(paths=paths, device=device)
        self._base_url = base_url.rstrip("/")
        self.base_url = self._base_url
        self.max_model_len = 4096
        self._validate_base_url()
        self._client: httpx.AsyncClient | None = httpx.AsyncClient(
            timeout=request_timeout,
            limits=httpx.Limits(max_connections=10),
            transport=_transport,
            trust_env=False,
        )

    def _validate_base_url(self) -> None:
        parsed = urllib.parse.urlparse(self._base_url)
        host = parsed.hostname
        try:
            is_loopback = host == "localhost" or ipaddress.ip_address(host or "").is_loopback
        except ValueError:
            is_loopback = False
        if (
            parsed.scheme != "http"
            or not is_loopback
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path not in ("", "/")
            or parsed.params
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError(
                f"{self.runtime_name} 地址必须是无认证、无路径的本机 HTTP 地址，"
                f"收到: {self._base_url}"
            )

    def _require_client(self) -> httpx.AsyncClient:
        if self._client is None:
            raise RuntimeError(f"{self.runtime_name} adapter 已卸载")
        return self._client

    async def load(self, device: str | None = None) -> None:
        """Connect when the runtime reports a loaded model."""
        self._validate_base_url()
        client = self._require_client()
        try:
            resp = await client.get(f"{self._base_url}/health", timeout=3)
        except httpx.HTTPError as exc:
            raise RuntimeError(f"无法连接 {self.runtime_name}: {exc}") from exc
        if resp.status_code != 200:
            raise RuntimeError(f"{self.runtime_name} health check failed ({resp.status_code})")
        try:
            status = resp.json()
        except ValueError as exc:
            raise RuntimeError(f"{self.runtime_name} /health 返回了无效 JSON") from exc
        if not isinstance(status, dict) or status.get("service") != self.service_name:
            raise RuntimeError(f"目标端点不是 {self.runtime_name} 服务")
        if status.get("loaded") is not True:
            raise RuntimeError(f"{self.runtime_name} 模型尚未加载")
        max_context = status.get("max_context")
        if isinstance(max_context, int) and not isinstance(max_context, bool) and max_context > 0:
            self.max_model_len = max_context
        self._validate_ready_model(status)
        self._model = True

    def _validate_ready_model(self, status: dict[str, Any]) -> None:
        if self.upstream_model is not None and status.get("model") != self.upstream_model:
            raise ValueError(f"{self.runtime_name} 加载了不同模型：{status.get('model')!r}")

    def unload(self) -> None:
        """Close the connection to the runtime."""
        self._model = None
        client = self._client
        self._client = None
        if client is None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        try:
            if loop is not None and loop.is_running():
                loop.create_task(client.aclose())
            else:
                asyncio.run(client.aclose())
        except Exception:  # noqa: BLE001
            pass

    def _build_payload(self, req: TextRequest) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": req.model,
            "messages": [message.model_dump(mode="json") for message in req.messages],
            "temperature": req.temperature,
            "max_tokens": req.max_tokens,
            **req.extra,
        }
        if self.upstream_model is not None:
            payload["model"] = self.upstream_model
        payload.setdefault("reasoning_effort", "high" if req.enable_thinking else "none")
        return payload

    async def infer(self, req: InferenceRequest) -> InferenceResult:
        if not isinstance(req, TextRequest):
            raise TypeError(f"{self.runtime_name} adapter expects TextRequest, got {type(req).__name__}")
        self._validate_base_url()
        client = self._require_client()
        started = time.monotonic()
        resp = await client.post(
            f"{self._base_url}/v1/chat/completions",
            json=self._build_payload(req),
        )
        latency_ms = int((time.monotonic() - started) * 1000)
        if resp.status_code != 200:
            try:
                detail = resp.json().get("error", {}).get("message", resp.text[:300])
            except ValueError:
                detail = resp.text[:300]
            raise RuntimeError(f"{self.runtime_name} API error ({resp.status_code}): {detail}")

        body = resp.json()
        if isinstance(body, dict) and (body.get("object") == "error" or body.get("error")):
            error = body.get("message") or body.get("error") or "unknown error"
            if isinstance(error, dict):
                error = error.get("message") or str(error)
            raise RuntimeError(f"{self.runtime_name} API error (200 body): {error}")
        raw_usage = body.get("usage") or {}
        return InferenceResult(
            media_type="application/json",
            data=resp.content,
            metadata={"raw": body},
            usage=UsageMeter(
                input_tokens=raw_usage.get("prompt_tokens"),
                output_tokens=raw_usage.get("completion_tokens"),
                latency_ms=latency_ms,
            ),
        )

    async def infer_stream(self, req: InferenceRequest) -> AsyncIterator[StreamEvent]:
        if not isinstance(req, TextRequest):
            raise TypeError(f"{self.runtime_name} adapter expects TextRequest, got {type(req).__name__}")
        self._validate_base_url()
        client = self._require_client()
        payload = self._build_payload(req)
        payload["stream"] = True
        stream_options = dict(payload.get("stream_options") or {})
        stream_options["include_usage"] = True
        payload["stream_options"] = stream_options

        last_usage: dict[str, Any] | None = None
        async with client.stream(
            "POST",
            f"{self._base_url}/v1/chat/completions",
            json=payload,
        ) as resp:
            if resp.status_code != 200:
                body = await resp.aread()
                yield StreamEvent(
                    type="error",
                    payload={
                        "status_code": resp.status_code,
                        "body": body[:300].decode("utf-8", errors="replace"),
                    },
                )
                return
            try:
                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    text = line[5:].strip()
                    if text == "[DONE]":
                        break
                    try:
                        chunk = json.loads(text)
                    except json.JSONDecodeError:
                        continue
                    if chunk.get("usage"):
                        last_usage = chunk["usage"]
                    choices = chunk.get("choices") or []
                    delta = choices[0].get("delta") if choices else None
                    if delta:
                        yield StreamEvent(type="delta", payload=delta)
            except httpx.HTTPError as exc:
                yield StreamEvent(
                    type="error",
                    payload={
                        "error": f"stream interrupted: {type(exc).__name__}: {exc}",
                        "usage": last_usage or {},
                    },
                )
                return
        yield StreamEvent(type="done", payload={"usage": last_usage or {}})
