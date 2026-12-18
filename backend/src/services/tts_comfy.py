"""Drama 3 的第二条路:经 ComfyUI 里的 `NousDrama3Speak` 节点生成(节点见 `comfy_nodes/nous_drama3/`)。

这里只管「请求 → ComfyUI 的图」和「跑完取回音频」;渲染的串行化、可中断等待与
`running_render` 由桥的 `render_serialized` 负责,和出图走同一条队。
"""
from __future__ import annotations

import hashlib
import json
import secrets

from src.services import tts_suite
from src.services.comfy.client import ComfyError
from src.services.comfy.outputs import collect_outputs, history_error

NODE_CLASS = "NousDrama3Speak"
GRAPH_NODE_ID = "1"
#: 只有这个模型有 ComfyUI 节点。
MODEL = tts_suite.DRAMA3
_SEED_SPACE = 2**31


def reference_filename(audio: bytes) -> str:
    """按内容取名:同一段参考音反复用只在 ComfyUI 的输入目录里留一份。"""
    return f"nous_tts_{hashlib.sha256(audio).hexdigest()[:24]}.wav"


def build_graph(req: tts_suite.SuiteRequest, references: list[dict], node_info: dict) -> dict:
    """请求 → 只有一个节点的 ComfyUI 图。

    `references`:已上传的参考片段,`[{"file", "text", "speaker"?}]`。
    `node_info`:ComfyUI 报的节点定义;请求没给的参数用它里面的默认值,不在这边另抄一份。
    """
    required = (node_info.get("input") or {}).get("required") or {}
    inputs: dict = {}
    for name, spec in required.items():
        options = spec[1] if isinstance(spec, list) and len(spec) > 1 and isinstance(spec[1], dict) else {}
        if "default" in options:
            inputs[name] = options["default"]
    inputs.update(req.sampling)
    inputs["text"] = req.text
    # 没给种子就在这里抽一个:节点的种子是必填项。超出节点范围的种子折进范围内,仍然是确定的。
    inputs["seed"] = (req.sampling["seed"] % _SEED_SPACE if "seed" in req.sampling
                      else secrets.randbelow(_SEED_SPACE))
    if references:
        inputs["references"] = json.dumps(references, ensure_ascii=False)
    return {GRAPH_NODE_ID: {"class_type": NODE_CLASS, "inputs": inputs}}


async def speak(client, req: tts_suite.SuiteRequest,
                references: list[tuple[tts_suite.Reference, int | None]],
                node_info: dict, task_id) -> bytes:
    """上传参考音 → 提交 → 等完成 → 取回 WAV 字节。失败抛 ComfyError。"""
    from src.services.nodes.comfy_bridge import render_serialized

    uploaded: list[dict] = []
    for clip, speaker in references:
        name = await client.upload_image(reference_filename(clip.audio), clip.audio, "audio/wav")
        entry: dict = {"file": name, "text": clip.text}
        if speaker is not None:
            entry["speaker"] = speaker
        uploaded.append(entry)
    graph = build_graph(req, uploaded, node_info)
    history, _ = await render_serialized(client, graph, task_id)
    failure = history_error(history)
    if failure is not None:
        raise ComfyError(failure)
    audio = [o for o in collect_outputs(history, graph) if o.kind == "audio"]
    if not audio:
        raise ComfyError("ComfyUI 没有产出音频(可能被中断)")
    return await client.download(
        {"filename": audio[0].filename, "subfolder": audio[0].subfolder, "type": audio[0].file_type})
