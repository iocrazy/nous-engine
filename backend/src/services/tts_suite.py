"""`nous-tts-all-in-one`:一个服务、按模式和模型出语音(对应图像侧的 nous-qwen21-all-in-one)。

本模块是纯定义 + 纯函数:服务的快照 / 入参契约、各模型支持哪些模式、把一次请求翻成
模型服务端的请求体。不碰数据库、不碰模型 —— 那是 `nodes/tts_suite.py` 的事。

加一个模型 = 在 `MODELS` 里登记它支持的模式,并在节点里接上它的调用;登记之前必须真机验证过,
没验证过的模型不进清单(清单里的每一项都得是「现在点了就能出声」的)。
"""
from __future__ import annotations

import base64
import re
from dataclasses import dataclass, field

from src.services.comfy.upload_inputs import UploadInputError, decode_data_uri

SERVICE_NAME = "nous-tts-all-in-one"
SOURCE_TYPE = "builtin"
SOURCE_NAME = "tts_all_in_one"
NODE_ID = "tts"
NODE_TYPE = "tts_suite"

MODE_READ = "read"       # 无参考音,模型默认音色
MODE_CLONE = "clone"     # 一个音色(音色库或随请求带的参考音)
MODE_DIALOG = "dialog"   # 多角色,文本里用 <|speaker:N|> 分角色
MODES: tuple[str, ...] = (MODE_READ, MODE_CLONE, MODE_DIALOG)

DRAMA3 = "fishaudio_drama3"
#: 模型 → 支持的模式。只登记真机验证过的(2026-12-17:Drama 3 三种模式都验过)。
MODELS: dict[str, tuple[str, ...]] = {DRAMA3: MODES}
DEFAULT_MODEL = DRAMA3

MAX_TEXT_CHARS = 8000
MAX_SPEAKERS = 16
MAX_INLINE_REFERENCE_BYTES = 10 * 1024 * 1024
_SPEAKER_TAG = re.compile(r"<\|speaker:(\d+)\|>")


class SuiteInputError(ValueError):
    """调用方的入参不合法。节点把它原样作为任务的失败原因。"""


@dataclass(frozen=True)
class Reference:
    audio: bytes
    text: str


@dataclass(frozen=True)
class SuiteRequest:
    mode: str
    model: str
    text: str
    #: clone:至多一个名字;dialog:按角色序号排列,空串 = 该角色不给参考音。
    voice_names: tuple[str, ...] = ()
    inline_reference: Reference | None = None
    sampling: dict = field(default_factory=dict)


def _clean(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def _number(data: dict, key: str, low: float, high: float) -> float | None:
    value = data.get(key)
    if value is None or value == "":
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SuiteInputError(f"{key}: 需要数字")
    if not low <= value <= high:
        raise SuiteInputError(f"{key}: 取值范围 {low}–{high}")
    return float(value)


def _integer(data: dict, key: str, low: int, high: int) -> int | None:
    value = data.get(key)
    if value is None or value == "":
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise SuiteInputError(f"{key}: 需要整数")
    if not low <= value <= high:
        raise SuiteInputError(f"{key}: 取值范围 {low}–{high}")
    return value


def _flag(data: dict, key: str) -> bool | None:
    value = data.get(key)
    if value is None or value == "":
        return None
    if not isinstance(value, bool):
        raise SuiteInputError(f"{key}: 需要 true 或 false")
    return value


def parse_request(data: dict) -> SuiteRequest:
    """节点收到的入参 → 校验过的请求。不合法抛 SuiteInputError。"""
    mode = _clean(data.get("mode")) or MODE_READ
    if mode not in MODES:
        raise SuiteInputError(f"mode: 只能是 {list(MODES)}")
    model = _clean(data.get("model")) or DEFAULT_MODEL
    if model not in MODELS:
        raise SuiteInputError(f"model: 只能是 {list(MODELS)}")
    if mode not in MODELS[model]:
        raise SuiteInputError(f"model {model} 不支持 {mode} 模式")

    text = _clean(data.get("text"))
    if not text:
        raise SuiteInputError("text: 不能为空")
    if len(text) > MAX_TEXT_CHARS:
        raise SuiteInputError(f"text: 最多 {MAX_TEXT_CHARS} 个字符,收到 {len(text)}")
    speakers = sorted({int(n) for n in _SPEAKER_TAG.findall(text)})
    if speakers and speakers[-1] >= MAX_SPEAKERS:
        raise SuiteInputError(f"text: 角色序号最大 {MAX_SPEAKERS - 1}")

    voice = _clean(data.get("voice"))
    voices = [name.strip() for name in _clean(data.get("voices")).split(",")] if _clean(
        data.get("voices")) else []
    reference_audio = _clean(data.get("reference_audio"))
    reference_text = _clean(data.get("reference_text"))

    voice_names: tuple[str, ...] = ()
    inline: Reference | None = None
    if mode == MODE_DIALOG:
        if not speakers:
            raise SuiteInputError("text: 对白模式要用 <|speaker:0|>、<|speaker:1|> … 标出每句是谁说的")
        if len(voices) > MAX_SPEAKERS:
            raise SuiteInputError(f"voices: 最多 {MAX_SPEAKERS} 个")
        voice_names = tuple(voices)
    elif mode == MODE_CLONE:
        if len(speakers) > 1:
            raise SuiteInputError("text: 克隆模式只有一个角色,多角色请用对白模式")
        if voice and reference_audio:
            raise SuiteInputError("voice 和 reference_audio 只能给一个")
        if voice:
            voice_names = (voice,)
        elif reference_audio:
            if not reference_text:
                raise SuiteInputError("reference_text: 给了参考音就必须给它的逐字稿")
            try:
                audio, _ext, _mime = decode_data_uri("reference_audio", "audio", reference_audio)
            except UploadInputError as e:
                raise SuiteInputError(str(e)) from e
            if len(audio) > MAX_INLINE_REFERENCE_BYTES:
                raise SuiteInputError(
                    f"reference_audio: 最大 {MAX_INLINE_REFERENCE_BYTES // 1024 // 1024} MB")
            inline = Reference(audio=audio, text=reference_text)
        else:
            raise SuiteInputError("克隆模式要给 voice(音色库里的名字)或 reference_audio")
    elif len(speakers) > 1:
        raise SuiteInputError("text: 朗读模式只有一个角色,多角色请用对白模式")

    sampling: dict = {}
    temperature = _number(data, "temperature", 0.1, 1.0)
    if temperature is not None:
        sampling["temperature"] = temperature
    top_p = _number(data, "top_p", 0.1, 1.0)
    if top_p is not None:
        sampling["top_p"] = top_p
    # top_k 下限是 1:0 在服务端表示「不设上限」,只有启动时开了参考音采样才合法,否则是 400。
    for key, low, high in (("top_k", 1, 200), ("max_new_tokens", 64, 2048)):
        number = _integer(data, key, low, high)
        if number is not None:
            sampling[key] = number
    # 服务端还收 chunk_length 和 normalize,但 2026-12-18 真机对比它们对 Drama 3 的输出逐字节无影响,不开放。
    if _flag(data, "single_chunk"):
        sampling["single_chunk"] = True
    seed = data.get("seed")
    if seed is not None and seed != "":
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise SuiteInputError("seed: 需要非负整数")
        sampling["seed"] = seed
    return SuiteRequest(mode=mode, model=model, text=text, voice_names=voice_names,
                        inline_reference=inline, sampling=sampling)


def collect_references(req: SuiteRequest,
                       voices: dict[str, list[Reference]]) -> list[tuple[Reference, int | None]]:
    """这条请求用到的参考片段,按顺序,每段带它属于哪个角色(只有对白模式才有)。

    `voices`:音色名 → 它的参考片段。名字不在里面 = 音色库里没有,抛 SuiteInputError。
    两条加载路径(引擎直连 / ComfyUI 托管)都从这里取,参考音的规则只有这一份。
    """
    references: list[tuple[Reference, int | None]] = []
    if req.inline_reference is not None:
        references.append((req.inline_reference, None))
    for index, name in enumerate(req.voice_names):
        if not name:
            continue
        clips = voices.get(name)
        if clips is None:
            raise SuiteInputError(f"音色库里没有「{name}」")
        if not clips:
            raise SuiteInputError(f"音色「{name}」还没有参考片段")
        references.extend((clip, index if req.mode == MODE_DIALOG else None) for clip in clips)
    return references


def build_fish_payload(req: SuiteRequest, voices: dict[str, list[Reference]]) -> dict:
    """请求 + 已取出的音色 → Fish 服务端 `/v1/tts` 的 JSON 请求体(音频是 base64)。"""
    references: list[dict] = []
    for clip, speaker in collect_references(req, voices):
        ref: dict = {"audio": base64.b64encode(clip.audio).decode(), "text": clip.text}
        if speaker is not None:
            ref["speaker"] = speaker
        references.append(ref)
    payload: dict = {"text": req.text, "format": "wav", **req.sampling}
    if references:
        payload["references"] = references
    return payload


def snapshot() -> dict:
    return {"nodes": [{"id": NODE_ID, "type": NODE_TYPE, "data": {}}], "edges": []}


def _input(key: str, label: str, type_: str = "string", *, required: bool = False,
           default: object = None, **constraints: object) -> dict:
    item: dict = {"key": key, "node_id": NODE_ID, "input_name": key, "type": type_,
                  "label": label, "required": required}
    if default is not None:
        item["default"] = default
    if constraints:
        item["constraints"] = constraints
    return item


def exposed_inputs() -> list[dict]:
    return [
        _input("mode", "模式", required=True, default=MODE_READ, enum=list(MODES), widget="radio",
               option_meta=[{"value": MODE_READ, "label": "朗读"},
                            {"value": MODE_CLONE, "label": "音色克隆"},
                            {"value": MODE_DIALOG, "label": "多角色对白"}]),
        _input("model", "模型", default=DEFAULT_MODEL, enum=list(MODELS)),
        _input("text", "文本", required=True),
        _input("voice", "音色(音色库里的名字)", visible_when={"mode": MODE_CLONE}),
        _input("reference_audio", "参考音(不用音色库时)", "audio",
               visible_when={"mode": MODE_CLONE}),
        _input("reference_text", "参考音的逐字稿", visible_when={"mode": MODE_CLONE}),
        _input("voices", "各角色的音色(按 0、1、2… 的顺序,逗号分隔,可留空)",
               visible_when={"mode": MODE_DIALOG}),
        # 默认值 = Fish 官方 SDK 的默认(不给的话滑块会把下限 0.1 当成值发出去)。
        _input("temperature", "温度", "number", default=0.7, min=0.1, max=1.0, step=0.05),
        _input("top_p", "Top P", "number", default=0.7, min=0.1, max=1.0, step=0.05),
        _input("seed", "随机种子", "integer", min=0),
        _input("top_k", "Top K(留空 = 30)", "integer", min=1, max=200),
        _input("max_new_tokens", "每块最多生成的帧数(留空 = 模型默认;太小会把音频截断)", "integer", min=64, max=2048),
        _input("single_chunk", "整段一次生成(不切块,语气更连贯,文本长时更占显存)", "boolean"),
    ]


def exposed_outputs() -> list[dict]:
    return [{"key": "audio_url", "node_id": NODE_ID, "input_name": "audio_url",
             "type": "audio", "label": "音频"}]
