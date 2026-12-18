"""POST /v1/shot-boundaries —— 镜头边界检测(TransNetV2)。

    POST /v1/shot-boundaries?model=<服务名>&frames=<n>
    Content-Type: application/octet-stream
    <n 帧 48×27 RGB24 首尾相接,每帧 3888 字节>

    200 {"model": <服务名>, "frames": n, "probabilities": [n 个 0..1 的数,保留 4 位小数]}

`probabilities[i]` 是「第 i 帧是一次转场的最后一帧」的概率(模型的 single-frame 头,已过 sigmoid)。
怎么把概率变成切点(阈值、合并相邻帧、最短镜头)是调用方的事,这里不做。

为什么是原始字节而不是 JSON:5 分钟 30 fps 的视频是 9000 帧 ≈ 35 MB,base64 再胖三分之一还要
多一次编解码。帧数走查询参数是为了在读请求体之前就能拒掉过大的请求。

公共层与 /v1/rerank 相同:bearer key 或 admin 会话 → 服务解析与授权 → 配额预检 → 该服务的
已加载端点(未加载即刻 503 model_not_ready,绝不在请求路径上加载)。上游是
ShotBoundaryAdapter 子进程的 /v1/probabilities(回环)。

错误(都是标准错误外壳,`error.code` 可编程):
- 400 `bad_frame_count`:frames 不是 ≥ 1 的整数
- 400 `bad_body_length`:请求体字节数 ≠ frames × 3888
- 400 `not_a_shot_boundary_model`:该服务不是这一类
- 413 `too_many_frames`:frames > MAX_FRAMES
- 503 `model_not_ready`:模型未加载
- 503 `shot_boundary_unavailable`:子进程连不上 / 超时(模型标着已加载但进程没了也在这里)
- 502 `shot_boundary_failed`:子进程答了非 200(message 带它的状态码与错误码)
- 502 `bad_upstream_response`:答案的个数与帧数对不上、含非数或越界 —— 不透传

计量:成功一次记 1 次调用(meter_dim=calls);失败不记。不写 LLM 用量表(没有 token)。
"""
from __future__ import annotations

import logging
import math
from typing import Any

import httpx
import numpy as np
from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.chat_invoke import post_consume_quota, preflight_quota, resolve_chat_endpoint
from src.api.service_access import Auth, auth_bearer_or_admin_session, resolve_service_for_call
from src.errors import BadGatewayError, InvalidRequestError, NousError, ServiceUnavailableError
from src.models.database import get_async_session
from src.services.shot_boundary.windows import FRAME_BYTES

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1", tags=["shot-boundaries"])

SHOT_BOUNDARY_CATEGORY = "shot_boundary"
#: 与子进程的 --max-frames 缺省值同一个数(约 111 分钟的 30 fps 视频,请求体 ≈ 780 MB)。
MAX_FRAMES = 200_000
#: 实测约 12,000 帧/秒;按 500 帧/秒给预算,留 20 倍余量给排队(子进程串行)。
_BUDGET_FRAMES_PER_S = 500
_MIN_TIMEOUT_S = 30


class _TooManyFrames(NousError):
    type = "invalid_request_error"
    http_status = 413


def upstream_timeout_s(frames: int) -> int:
    return max(_MIN_TIMEOUT_S, math.ceil(frames / _BUDGET_FRAMES_PER_S))


def _frame_count(raw: str) -> int:
    try:
        n = int(raw)
    except ValueError:
        n = 0
    if n < 1 or str(n) != raw.strip():
        raise InvalidRequestError(
            f"frames must be an integer >= 1, got {raw!r}", code="bad_frame_count", param="frames")
    if n > MAX_FRAMES:
        raise _TooManyFrames(
            f"{n} frames; the limit is {MAX_FRAMES}", code="too_many_frames", param="frames")
    return n


async def _read_exactly(request: Request, expected: int) -> bytes:
    """读请求体,多一个字节就停 —— 不让声明 3 帧的请求把 1 GB 读进内存。"""
    declared = request.headers.get("content-length")
    if declared is not None and declared.isdigit() and int(declared) != expected:
        raise InvalidRequestError(
            f"body is {declared} bytes; {expected // FRAME_BYTES} frames need {expected}",
            code="bad_body_length")
    buf = bytearray()
    async for chunk in request.stream():
        buf.extend(chunk)
        if len(buf) > expected:
            break
    if len(buf) != expected:
        raise InvalidRequestError(
            f"body is {'more than ' if len(buf) > expected else ''}{len(buf)} bytes; "
            f"{expected // FRAME_BYTES} frames need {expected}",
            code="bad_body_length")
    return bytes(buf)


def _probabilities(content: bytes, frames: int) -> list[float]:
    if len(content) != frames * 4:
        raise BadGatewayError(
            f"shot-boundary server returned {len(content)} bytes for {frames} frames "
            f"(want {frames * 4})", code="bad_upstream_response")
    values = np.frombuffer(content, dtype="<f4")
    if not np.isfinite(values).all() or values.min() < 0.0 or values.max() > 1.0:
        raise BadGatewayError(
            "shot-boundary server returned values outside [0, 1]", code="bad_upstream_response")
    return [round(float(v), 4) for v in values]


def _upstream_error(resp: httpx.Response) -> str:
    try:
        err = (resp.json() or {}).get("error") or {}
        return f"{err.get('code') or 'unknown'}: {str(err.get('message') or '')[:200]}"
    except Exception:  # noqa: BLE001 — 错误体不是 JSON 也要报出来
        return resp.text[:200]


@router.post("/shot-boundaries", response_model=None)
async def shot_boundaries(
    request: Request,
    model: str = Query(..., min_length=1),
    frames: str = Query(...),
    auth: Auth = Depends(auth_bearer_or_admin_session),
    session: AsyncSession = Depends(get_async_session),
) -> dict[str, Any]:
    """每帧一个切点概率。"""
    n = _frame_count(frames)
    instance, api_key = await resolve_service_for_call(session, auth, model)
    if instance.source_type != "model" or instance.category != SHOT_BOUNDARY_CATEGORY:
        raise InvalidRequestError(
            f"service {model!r} 不是镜头边界模型(category={instance.category})",
            code="not_a_shot_boundary_model", param="model",
        )
    if api_key is not None:
        await preflight_quota(session, api_key.id, instance.id)

    model_mgr = getattr(request.app.state, "model_manager", None)
    endpoint = await resolve_chat_endpoint(
        session, model_mgr=model_mgr, instance=instance, api_key=api_key, requested_model=model,
    )
    await session.close()
    body = await _read_exactly(request, n * FRAME_BYTES)

    url = f"{endpoint.base_url.rstrip('/')}/v1/probabilities"
    try:
        # trust_env=False:只连本机子进程,绕开本机代理(同各 adapter)。
        async with httpx.AsyncClient(trust_env=False) as client:
            resp = await client.post(
                url, content=body,
                headers={"X-Frame-Count": str(n), "Content-Type": "application/octet-stream"},
                timeout=upstream_timeout_s(n),
            )
    except httpx.HTTPError as e:
        logger.warning("shot-boundary server unreachable (%s): %s", endpoint.engine_name, e)
        raise ServiceUnavailableError(
            f"shot-boundary server unreachable: {type(e).__name__}: {e}",
            code="shot_boundary_unavailable",
        ) from e
    if resp.status_code != 200:
        raise BadGatewayError(
            f"shot-boundary server answered HTTP {resp.status_code}: {_upstream_error(resp)}",
            code="shot_boundary_failed",
        )
    values = _probabilities(resp.content, n)
    if api_key is not None:
        await post_consume_quota(api_key.id, instance.id, 1)
    return {"model": model, "frames": n, "probabilities": values}
