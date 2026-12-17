"""手动:vendored TransNetV2 与上游包逐帧比对(需要 torch + transnetv2-pytorch==1.0.5,CI 不跑)。

    uv run --no-project --python 3.12 --with torch --with numpy --with transnetv2-pytorch==1.0.5 \\
        python tests/manual/verify_shot_boundary_vendor.py

2026-12-17 实测(CPU):300 帧随机输入与 60 红 + 60 蓝,最大绝对差均为 0.0;红蓝只有第 59 帧 > 0.5。
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import transnetv2_pytorch as tp  # noqa: E402

from src.services.shot_boundary import windows as w  # noqa: E402
from src.services.shot_boundary.transnetv2 import TransNetV2  # noqa: E402


def _runner(model):
    def run(win):
        with torch.inference_mode():
            one, _ = model(torch.from_numpy(win)[None])
            return torch.sigmoid(one)[0, :, 0].numpy()
    return run


def main() -> int:
    ref = tp.TransNetV2(device="cpu").eval()
    weights = os.path.join(os.path.dirname(tp.__file__), "transnetv2-pytorch-weights.pth")
    mine = TransNetV2()
    mine.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    rng = np.random.default_rng(0)
    rand = rng.integers(0, 255, (300, 27, 48, 3), dtype=np.uint8)
    rb = np.zeros((120, 27, 48, 3), dtype=np.uint8)
    rb[:60, ..., 0] = 255
    rb[60:, ..., 2] = 255
    ok = True
    for name, frames in (("random300", rand), ("red60+blue60", rb)):
        a = w.probabilities(frames, _runner(ref))
        b = w.probabilities(frames, _runner(mine))
        diff = float(np.abs(a - b).max())
        print(name, "max abs diff", diff, "frames > 0.5:", np.nonzero(b > 0.5)[0].tolist())
        ok = ok and diff < 1e-5
    ok = ok and np.nonzero(w.probabilities(rb, _runner(mine)) > 0.5)[0].tolist() == [59]
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
