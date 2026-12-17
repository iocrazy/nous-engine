"""镜头边界服务的滑窗核心(纯 numpy,不 import torch —— CI 不装 inference extra)。"""
from __future__ import annotations

import numpy as np
import pytest

from src.services.shot_boundary import windows as w


def _frames(n: int) -> np.ndarray:
    """第 i 帧所有像素 = i % 256,于是 run_window 可以从像素读回帧号。"""
    out = np.zeros((n, w.FRAME_H, w.FRAME_W, 3), dtype=np.uint8)
    out[:] = (np.arange(n) % 256).astype(np.uint8)[:, None, None, None]
    return out


def _echo(window: np.ndarray) -> np.ndarray:
    assert window.shape == (w.WINDOW, w.FRAME_H, w.FRAME_W, 3)
    assert window.dtype == np.uint8
    return window[:, 0, 0, 0].astype(np.float32) / 255.0


def test_constants():
    assert (w.FRAME_W, w.FRAME_H, w.FRAME_BYTES) == (48, 27, 3888)
    assert (w.WINDOW, w.STEP, w.PAD) == (100, 50, 25)


@pytest.mark.parametrize("n", [1, 7, 49, 50, 51, 99, 100, 101, 250, 3000])
def test_every_frame_gets_its_own_value_from_exactly_one_window(n):
    out = w.probabilities(_frames(n), _echo)
    assert out.shape == (n,) and out.dtype == np.float32
    np.testing.assert_allclose(out, (np.arange(n) % 256) / 255.0, atol=1e-6)


@pytest.mark.parametrize("n,expected", [(1, 1), (50, 1), (51, 2), (100, 2), (101, 3), (3000, 60)])
def test_window_count(n, expected):
    calls = []
    w.probabilities(_frames(n), lambda win: (calls.append(1), _echo(win))[1])
    assert len(calls) == expected == len(w.window_starts(n))


def test_padding_repeats_the_first_and_last_frame():
    frames = _frames(60) + 10            # 像素 10..69
    first = w.padded_window(frames, 0)
    assert (first[: w.PAD, 0, 0, 0] == 10).all()         # 头部 25 帧 = 首帧
    assert first[w.PAD, 0, 0, 0] == 10 and first[w.PAD + 1, 0, 0, 0] == 11
    last = w.padded_window(frames, w.window_starts(60)[-1])
    assert last[-1, 0, 0, 0] == 69                        # 尾部补末帧
    assert last.shape == (w.WINDOW, w.FRAME_H, w.FRAME_W, 3)


def test_only_one_window_is_materialised_at_a_time():
    seen = []

    def run(win):
        seen.append(win.nbytes)
        return _echo(win)

    w.probabilities(_frames(3000), run)
    assert set(seen) == {w.WINDOW * w.FRAME_BYTES}


@pytest.mark.parametrize("bad", [
    np.zeros((0, 27, 48, 3), dtype=np.uint8),
    np.zeros((5, 27, 48), dtype=np.uint8),
    np.zeros((5, 48, 27, 3), dtype=np.uint8),
    np.zeros((5, 27, 48, 3), dtype=np.float32),
])
def test_bad_input_is_a_value_error(bad):
    with pytest.raises(ValueError):
        w.probabilities(bad, _echo)


def test_a_window_runner_returning_the_wrong_length_is_a_value_error():
    with pytest.raises(ValueError):
        w.probabilities(_frames(10), lambda win: np.zeros(99, dtype=np.float32))
