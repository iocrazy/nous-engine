"""镜头边界子进程服务:加载 TransNetV2,收原始帧,回每帧切点概率。

由 `ShotBoundaryAdapter`(src/services/inference/shot_boundary.py)拉起,只监听回环;
对外入口是主进程的 `POST /v1/shot-boundaries`(鉴权、配额、未加载 503 都在那边)。

    python -m src.services.shot_boundary.server \\
        --weights <权重文件> --sha256 <十六进制> --host 127.0.0.1 --port <端口>

接口:
- `GET  /health` → 200 `{"status": "ok"}`(模型已在设备上才会起到这一步)。
- `POST /v1/probabilities`,头 `X-Frame-Count: n`,体 = n 帧 48×27 RGB24 首尾相接
  → 200 `application/octet-stream`,n 个小端 float32;头 `X-Frame-Count: n`。
  400 `{"error": {"code", "message"}}`:`bad_frame_count`(缺失 / 非整数 / < 1)、
  `bad_body_length`(字节数 ≠ n × 3888)、`too_many_frames`(n > 上限);
  500 `inference_failed`(模型前向抛错 —— 绝不回一段不完整的结果)。

一次只跑一个推理(asyncio.Lock),显存占用因此固定;前向放线程里,不堵事件循环。

本文件顶层**不 import torch**:`build_app` 要在不装 inference extra 的测试环境里可导入,
torch 与网络定义只在 `main()` 里加载。
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import logging
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from src.services.shot_boundary.windows import (
    FRAME_BYTES,
    FRAME_H,
    FRAME_W,
    probabilities,
)

logger = logging.getLogger("shot_boundary.server")

DEFAULT_MAX_FRAMES = 200_000


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status)


def build_app(
    run_window: Callable[[np.ndarray], np.ndarray], *, max_frames: int = DEFAULT_MAX_FRAMES,
) -> FastAPI:
    """`run_window`:uint8[100, 27, 48, 3] → float32[100]。测试注入假实现,生产是 GPU 前向。"""
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    lock = asyncio.Lock()

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/probabilities")
    async def probabilities_route(request: Request) -> Response:
        raw = request.headers.get("x-frame-count", "")
        try:
            n = int(raw)
        except ValueError:
            return _error(400, "bad_frame_count", f"X-Frame-Count must be an integer, got {raw!r}")
        if n > max_frames:
            return _error(400, "too_many_frames", f"{n} frames; the limit is {max_frames}")
        if n < 1:
            return _error(400, "bad_frame_count", f"X-Frame-Count must be >= 1, got {n}")
        body = await request.body()
        if len(body) != n * FRAME_BYTES:
            return _error(
                400, "bad_body_length",
                f"body is {len(body)} bytes; {n} frames need {n * FRAME_BYTES}")
        frames = np.frombuffer(body, dtype=np.uint8).reshape(n, FRAME_H, FRAME_W, 3)
        async with lock:
            try:
                out = await asyncio.to_thread(probabilities, frames, run_window)
            except Exception as e:  # noqa: BLE001 — 前向的任何失败都类型化成 500,不漏半截结果
                logger.exception("inference failed (%d frames)", n)
                return _error(500, "inference_failed", f"{type(e).__name__}: {e}")
        return Response(
            content=np.ascontiguousarray(out, dtype="<f4").tobytes(),
            media_type="application/octet-stream",
            headers={"X-Frame-Count": str(n)},
        )

    return app


def _load_run_window(weights: Path) -> Callable[[np.ndarray], np.ndarray]:
    import torch  # noqa: PLC0415 — 只在子进程里

    from src.services.shot_boundary.transnetv2 import TransNetV2  # noqa: PLC0415

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TransNetV2()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval().to(device)

    def run_window(window: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            x = torch.from_numpy(window).to(device)[None]
            one_hot, _ = model(x)
            return torch.sigmoid(one_hot)[0, :, 0].float().cpu().numpy()

    # 预热一次:第一次前向含 cudnn 选算法 / 显存分配,别让它落在第一个真实请求上;
    # 也让「模型在这块卡上跑不起来」在 /health 变绿之前就暴露。
    run_window(np.zeros((100, FRAME_H, FRAME_W, 3), dtype=np.uint8))
    logger.info("TransNetV2 ready on %s", device)
    return run_window


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--sha256", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--max-frames", type=int, default=DEFAULT_MAX_FRAMES)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    if not args.weights.is_file():
        print(f"shot_boundary: weights_missing: {args.weights}", file=sys.stderr)
        return 2
    actual = sha256_of(args.weights)
    if actual != args.sha256.lower():
        print(
            f"shot_boundary: weights_corrupt: {args.weights} sha256 {actual}, "
            f"want {args.sha256}", file=sys.stderr)
        return 2

    import uvicorn  # noqa: PLC0415

    app = build_app(_load_run_window(args.weights), max_frames=args.max_frames)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning", access_log=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
