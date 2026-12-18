"""手动:用 nous-tts-all-in-one 的请求规则真跑 Drama 3 的三种模式(真模型,非 CI)。

    cd backend && uv run python tests/manual/verify_tts_all_in_one.py [--out-dir /tmp/tts-suite]

**会在 GPU 1(Pro 6000)上占 ~43 GiB,先确认 ComfyUI 没在渲染。** 跑完自动卸载。
不经过数据库和 HTTP:入参走 `tts_suite.parse_request` / `build_fish_payload`(服务里的同一份
代码),音色库用内存里的片段顶替。改了这两个函数、或往 `tts_suite.MODELS` 里加模型之后跑它。

断言:每种模式都返回 44.1 kHz 的 WAV;一个音色带两段参考音时服务端照收;对白比单句长;
同一个 seed 两次出的音频一样长(seed 确实传到了模型)。
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import sys
import time
from pathlib import Path

import yaml

BACKEND = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND))

from src.services import tts_suite as ts  # noqa: E402
from src.services.inference.tts_fish import FishSpeechAdapter, wav_info  # noqa: E402

YAML = BACKEND / "configs" / "models.d" / "fishaudio_drama3.yaml"
LINE = "那年冬天来得特别早，街上的人都裹紧了衣服匆匆赶路。"


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", type=Path,
                    default=BACKEND.parent / "assets/voices/default_zh_female.wav")
    ap.add_argument("--reference-text", default="希望你以后能够做的比我还好呦。")
    ap.add_argument("--out-dir", type=Path)
    args = ap.parse_args()

    doc = yaml.safe_load(YAML.read_text())
    adapter = FishSpeechAdapter(paths=doc["paths"], **doc["params"])
    clip = ts.Reference(audio=args.reference.read_bytes(), text=args.reference_text)
    ok = True
    await adapter.load()
    try:
        async def run(name: str, data: dict, voices: dict) -> tuple[float, bytes]:
            nonlocal ok
            payload = ts.build_fish_payload(ts.parse_request(data), voices)
            t = time.monotonic()
            audio = await adapter.speak(payload)
            rate, seconds = wav_info(audio)
            print(f"{name}: {seconds:.2f}s audio @ {rate} Hz in {time.monotonic() - t:.2f}s "
                  f"({len(payload.get('references', []))} reference clips)")
            ok = ok and rate == 44100 and seconds > 0.5
            if args.out_dir:
                args.out_dir.mkdir(parents=True, exist_ok=True)
                (args.out_dir / f"{name}.wav").write_bytes(audio)
            return seconds, audio

        read, read_audio = await run("read", {"mode": "read", "text": LINE, "seed": 7}, {})
        again, _ = await run("read_same_seed", {"mode": "read", "text": LINE, "seed": 7}, {})
        if abs(read - again) > 0.01:
            print(f"FAIL: the same seed gave {read}s then {again}s")
            ok = False
        # 第二个音色:拿刚生成的那句当参考音(模型默认音色),逐字稿就是它的文本。
        other = ts.Reference(audio=read_audio, text=LINE)
        voices = {"甲": [clip, clip], "乙": [other]}
        await run("clone_two_clips", {"mode": "clone", "text": LINE, "voice": "甲"}, voices)
        await run("clone_inline", {
            "mode": "clone", "text": LINE, "reference_text": args.reference_text,
            "reference_audio": "data:audio/wav;base64,"
                               + base64.b64encode(clip.audio).decode()}, {})
        dialog, _ = await run("dialog", {
            "mode": "dialog", "voices": "甲,乙", "temperature": 0.7, "top_p": 0.7,
            "text": f"<|speaker:0|>{LINE}<|speaker:1|>你要是早点说，[sighs] 我们也不至于走到这一步。"
                    f"<|speaker:0|>现在说这些，[laughs] 还有什么用。"}, voices)
        ok = ok and dialog > read
        await run("dialog_one_voice_blank", {
            "mode": "dialog", "voices": ",乙",
            "text": f"<|speaker:0|>{LINE}<|speaker:1|>我知道。"}, voices)
    finally:
        adapter.unload()
    print("OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
