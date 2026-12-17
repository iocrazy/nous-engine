"""TransNetV2 的滑窗规则 —— 纯 numpy,不 import torch(CI 不装 inference extra)。

模型一次看 100 帧,只有中间 50 帧(下标 25..74)的输出可用。所以整段视频按步长 50 取窗口,
头部补 25 份首帧,尾部补末帧直到凑满最后一个窗口,每一帧恰好从一个窗口里取值。

帧格式固定:48×27 RGB24,每帧 3888 字节。调用方(nous-app 的 ffmpeg)按这个尺寸出帧。

内存:一次只物化一个窗口(100 × 3888 字节),不把补齐后的整段视频拼出来 —— 输入可以是
np.memmap 或一段 bytes 上的 frombuffer 视图。
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

FRAME_W, FRAME_H = 48, 27
FRAME_BYTES = FRAME_W * FRAME_H * 3
WINDOW, STEP, PAD = 100, 50, 25


def _check(frames: np.ndarray) -> int:
    if frames.ndim != 4 or frames.shape[1:] != (FRAME_H, FRAME_W, 3):
        raise ValueError(
            f"frames must be [n, {FRAME_H}, {FRAME_W}, 3], got {tuple(frames.shape)}")
    if frames.dtype != np.uint8:
        raise ValueError(f"frames must be uint8, got {frames.dtype}")
    if frames.shape[0] == 0:
        raise ValueError("frames is empty")
    return int(frames.shape[0])


def window_starts(n: int) -> list[int]:
    """每个窗口在「补齐后序列」里的起点。第 k 个窗口产出原始帧 [k*STEP, (k+1)*STEP)。"""
    if n <= 0:
        return []
    return list(range(0, n, STEP))


def padded_window(frames: np.ndarray, start: int) -> np.ndarray:
    """补齐后序列的 [start, start+WINDOW) —— 补齐后下标 p 对应原始帧 clamp(p - PAD, 0, n-1)。"""
    n = frames.shape[0]
    idx = np.clip(np.arange(start, start + WINDOW) - PAD, 0, n - 1)
    return np.ascontiguousarray(frames[idx])


def probabilities(
    frames: np.ndarray, run_window: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """每帧一个切点概率,float32[n]。

    `run_window`:uint8[100, 27, 48, 3] → float32[100](该窗口每帧的概率)。
    输入形状/类型不对、空输入、或 run_window 返回的长度不是 100 → ValueError
    (绝不返回一段长度对不上的结果让调用方去猜)。
    """
    n = _check(frames)
    out = np.empty(n, dtype=np.float32)
    for start in window_starts(n):
        probs = np.asarray(run_window(padded_window(frames, start)), dtype=np.float32)
        if probs.shape != (WINDOW,):
            raise ValueError(f"run_window returned shape {probs.shape}, want ({WINDOW},)")
        take = min(STEP, n - start)
        out[start:start + take] = probs[PAD:PAD + take]
    return out
