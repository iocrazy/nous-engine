"""镜头边界子进程服务的 HTTP 面(注入假的 run_window,不 import torch)。"""
from __future__ import annotations

import asyncio
import threading
import time

import httpx
import numpy as np
import pytest

from src.services.shot_boundary import server as srv
from src.services.shot_boundary.windows import FRAME_BYTES, WINDOW


def _echo(win: np.ndarray) -> np.ndarray:
    return win[:, 0, 0, 0].astype(np.float32) / 255.0


def _body(n: int) -> bytes:
    frames = np.zeros((n, 27, 48, 3), dtype=np.uint8)
    frames[:] = (np.arange(n) % 256).astype(np.uint8)[:, None, None, None]
    return frames.tobytes()


def _client(run_window=_echo, max_frames=1000) -> httpx.AsyncClient:
    app = srv.build_app(run_window, max_frames=max_frames)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://sb")


async def _post(client, n, body=None, header=True):
    headers = {"Content-Type": "application/octet-stream"}
    if header:
        headers["X-Frame-Count"] = str(n)
    return await client.post("/v1/probabilities", content=_body(n) if body is None else body,
                             headers=headers)


@pytest.mark.asyncio
async def test_health():
    async with _client() as c:
        r = await c.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


@pytest.mark.asyncio
@pytest.mark.parametrize("n", [1, 60, 250])
async def test_probabilities_round_trip_as_little_endian_float32(n):
    async with _client() as c:
        r = await _post(c, n)
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "application/octet-stream"
    assert r.headers["x-frame-count"] == str(n)
    out = np.frombuffer(r.content, dtype="<f4")
    assert out.shape == (n,)
    np.testing.assert_allclose(out, (np.arange(n) % 256) / 255.0, atol=1e-6)


@pytest.mark.asyncio
@pytest.mark.parametrize("n,body,header,code", [
    (0, b"", True, "bad_frame_count"),
    (3, None, False, "bad_frame_count"),          # 没带 X-Frame-Count
    (3, b"\x00" * (3 * FRAME_BYTES - 1), True, "bad_body_length"),
    (3, b"\x00" * (4 * FRAME_BYTES), True, "bad_body_length"),
    (1001, b"", True, "too_many_frames"),
])
async def test_bad_requests_are_400_with_a_code(n, body, header, code):
    async with _client() as c:
        r = await _post(c, n, body=body, header=header)
    assert r.status_code == 400
    assert r.json() == {"error": {"code": code, "message": r.json()["error"]["message"]}}
    assert r.json()["error"]["message"]


@pytest.mark.asyncio
async def test_a_non_numeric_frame_count_is_bad_frame_count():
    async with _client() as c:
        r = await c.post("/v1/probabilities", content=_body(2),
                         headers={"X-Frame-Count": "two"})
    assert r.status_code == 400 and r.json()["error"]["code"] == "bad_frame_count"


@pytest.mark.asyncio
async def test_a_failing_model_is_500_with_a_code_not_a_partial_answer():
    def boom(win):
        raise RuntimeError("CUDA out of memory")

    async with _client(boom) as c:
        r = await _post(c, 5)
    assert r.status_code == 500
    assert r.json()["error"]["code"] == "inference_failed"
    assert "CUDA out of memory" in r.json()["error"]["message"]


@pytest.mark.asyncio
async def test_concurrent_requests_are_serialised_and_both_succeed():
    active, peak = 0, 0
    lock = threading.Lock()

    def slow(win):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.02)
        with lock:
            active -= 1
        return _echo(win)

    async with _client(slow) as c:
        a, b = await asyncio.gather(_post(c, 120), _post(c, 120))
    assert a.status_code == b.status_code == 200
    assert peak == 1
    assert len(a.content) == len(b.content) == 120 * 4


def test_sha256_of_file(tmp_path):
    p = tmp_path / "w.bin"
    p.write_bytes(b"abc")
    assert srv.sha256_of(p) == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")


def test_window_constant_matches_the_model_window():
    assert WINDOW == 100


def test_missing_weights_exit_2_before_loading_anything(tmp_path, capsys):
    rc = srv.main(["--weights", str(tmp_path / "nope.pth"), "--sha256", "0" * 64, "--port", "1"])
    assert rc == 2
    assert "weights_missing" in capsys.readouterr().err


def test_wrong_sha_exit_2_before_loading_anything(tmp_path, capsys):
    p = tmp_path / "w.pth"
    p.write_bytes(b"truncated")
    rc = srv.main(["--weights", str(p), "--sha256", "0" * 64, "--port", "1"])
    assert rc == 2
    assert "weights_corrupt" in capsys.readouterr().err
