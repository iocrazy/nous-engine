"""手动:真起 Fish Audio Drama 3(FishSpeechAdapter)并跑四个请求(真模型,非 CI)。

    cd backend && uv run python tests/manual/verify_fish_drama3.py \\
        [--reference ../assets/voices/default_zh_female.wav --reference-text 希望你以后能够做的比我还好呦。]
        [--out-dir /tmp/drama3]

**会在 GPU 1(Pro 6000)上占 ~43 GiB,先确认 ComfyUI 没在渲染。** 跑完自动卸载。
脚本按 configs/models.d/fishaudio_drama3.yaml 构造适配器,所以改了 yaml 或换了运行时提交
(infra/prepare-fish-speech-runtime.sh)之后跑它:能不能起、四条路出不出声、占多少显存。

断言:每个请求都返回 44.1 kHz 的 WAV;两角色对白比单句长;服务端拒绝的请求报得出状态码。
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import subprocess
import sys
import time
from pathlib import Path

import yaml

BACKEND = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND))

from src.services.inference.base import AudioRequest  # noqa: E402
from src.services.inference.tts_fish import (  # noqa: E402
    FishSpeechAdapter,
    FishSpeechError,
    wav_info,
)

YAML = BACKEND / "configs" / "models.d" / "fishaudio_drama3.yaml"
LINE = "那年冬天来得特别早，街上的人都裹紧了衣服匆匆赶路，谁也没有停下来多看一眼。"


def _gpu_used_mib(uuid: str) -> int:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=uuid,memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True).stdout
    for row in out.splitlines():
        u, used = (x.strip() for x in row.split(","))
        if u == uuid:
            return int(used)
    raise SystemExit(f"nvidia-smi 里没有 {uuid}")


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", type=Path, default=BACKEND.parent / "assets/voices/default_zh_female.wav")
    ap.add_argument("--reference-text", default="希望你以后能够做的比我还好呦。")
    ap.add_argument("--out-dir", type=Path)
    args = ap.parse_args()

    doc = yaml.safe_load(YAML.read_text())
    uuid = doc["params"]["gpu_uuid"]
    before = _gpu_used_mib(uuid)
    adapter = FishSpeechAdapter(paths=doc["paths"], **doc["params"])
    ok = True
    t0 = time.monotonic()
    await adapter.load()
    try:
        print(f"loaded in {time.monotonic() - t0:.0f}s, runtime {adapter.runtime_version}, "
              f"pid {adapter.pid}; card {before} -> {_gpu_used_mib(uuid)} MiB")

        async def run(name: str, coro) -> float:
            nonlocal ok
            t = time.monotonic()
            audio = await coro
            rate, seconds = wav_info(audio)
            print(f"{name}: {seconds:.2f}s audio @ {rate} Hz in {time.monotonic() - t:.2f}s")
            ok = ok and rate == 44100 and seconds > 0.5
            if args.out_dir:
                args.out_dir.mkdir(parents=True, exist_ok=True)
                (args.out_dir / f"{name}.wav").write_bytes(audio)
            return seconds

        async def via_infer(req: AudioRequest) -> bytes:
            return (await adapter.infer(req)).data

        plain = await run("plain", via_infer(AudioRequest(request_id="v1", text=LINE)))
        await run("clone", via_infer(AudioRequest(
            request_id="v2", text=LINE, reference_audio=str(args.reference),
            reference_text=args.reference_text)))

        ref = {"audio": base64.b64encode(args.reference.read_bytes()).decode(),
               "text": args.reference_text}
        dialog = await run("dialog", adapter.speak({
            "text": f"<|speaker:0|>{LINE}<|speaker:1|>你要是早点说，[sighs] 我们也不至于走到这一步。"
                    f"<|speaker:0|>现在说这些，[laughs] 还有什么用。",
            "references": [dict(ref, speaker=1)], "format": "wav"}))
        ok = ok and dialog > plain
        await run("long_dialog", adapter.speak({
            "text": "".join(f"<|speaker:{i % 2}|>第{i + 1}句：{LINE}" for i in range(12)),
            "references": [dict(ref, speaker=1)], "format": "wav"}))

        try:
            await adapter.speak({"text": "x", "format": "no-such-format"})
            print("FAIL: a bad format was accepted")
            ok = False
        except FishSpeechError as e:
            print("bad format refused:", e.status)
        print(f"card after requests: {_gpu_used_mib(uuid)} MiB "
              f"(model ≈ {_gpu_used_mib(uuid) - before} MiB; yaml vram_mb = {doc['vram_mb']})")
        ok = ok and _gpu_used_mib(uuid) - before <= doc["vram_mb"]
    finally:
        adapter.unload()
    await asyncio.sleep(3)
    print(f"card after unload: {_gpu_used_mib(uuid)} MiB (was {before})")
    print("OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
