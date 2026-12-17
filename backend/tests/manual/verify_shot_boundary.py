"""手动:对真引擎的 /v1/shot-boundaries 做冒烟 + 计时(真模型,非 CI)。

    uv run python tests/manual/verify_shot_boundary.py \\
        --base-url http://127.0.0.1:8000 --key sk-... [--model nous-transnetv2]

断言:60 帧红 + 60 帧蓝,只有第 59 帧 > 0.5;同色 120 帧最大值 < 0.1;声明帧数与体不符 → 400
bad_body_length。再报 9000 帧随机输入的耗时(≈ 5 分钟 30 fps 的视频)。
"""
from __future__ import annotations

import argparse
import sys
import time

import httpx
import numpy as np

FRAME = (27, 48, 3)


def _post(client: httpx.Client, base: str, key: str, model: str, frames: np.ndarray, declared=None):
    return client.post(
        f"{base}/v1/shot-boundaries",
        params={"model": model, "frames": str(len(frames) if declared is None else declared)},
        content=frames.tobytes(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/octet-stream"},
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--model", default="nous-transnetv2")
    args = ap.parse_args()
    base = args.base_url.rstrip("/")
    ok = True
    with httpx.Client(trust_env=False, timeout=300) as client:
        rb = np.zeros((120, *FRAME), dtype=np.uint8)
        rb[:60, ..., 0] = 255
        rb[60:, ..., 2] = 255
        r = _post(client, base, args.key, args.model, rb)
        if r.status_code != 200:
            print("FAIL red/blue:", r.status_code, r.text[:300])
            return 1
        probs = np.asarray(r.json()["probabilities"])
        hits = np.nonzero(probs > 0.5)[0].tolist()
        print("red/blue frames > 0.5:", hits, "max", float(probs.max()))
        ok = ok and hits == [59] and len(probs) == 120

        flat = np.full((120, *FRAME), 128, dtype=np.uint8)
        probs = np.asarray(_post(client, base, args.key, args.model, flat).json()["probabilities"])
        print("flat max:", float(probs.max()))
        ok = ok and float(probs.max()) < 0.1

        bad = _post(client, base, args.key, args.model, flat, declared=119)
        print("mismatch:", bad.status_code, bad.json().get("error", {}).get("code"))
        ok = ok and bad.status_code == 400 and bad.json()["error"]["code"] == "bad_body_length"

        rng = np.random.default_rng(0)
        big = rng.integers(0, 255, (9000, *FRAME), dtype=np.uint8)
        t0 = time.monotonic()
        r = _post(client, base, args.key, args.model, big)
        dt = time.monotonic() - t0
        print(f"9000 frames: HTTP {r.status_code} in {dt:.2f}s = {9000 / dt:,.0f} frames/s end to end")
        ok = ok and r.status_code == 200 and len(r.json()["probabilities"]) == 9000
    print("OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
