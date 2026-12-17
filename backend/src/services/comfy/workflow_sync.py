"""Map explicitly selected, unconnected ComfyUI widgets to existing API inputs."""

import hashlib
import json
import math
import re
from datetime import datetime, timezone
from urllib.parse import quote

import httpx

from src.models.comfy_template import ComfySync, ComfyTemplate
from src.services.comfy.client import get_comfy_client

FIELDS = {
    "PrimitiveStringMultiline": {"value": str},
    "PrimitiveString": {"value": str},
    "PrimitiveBoolean": {"value": bool},
    "ComfySwitchNode": {"switch": bool},
    "ImageScaleToTotalPixels": {"megapixels": float, "resolution_steps": int},
    "SetGeneralLLMServiceConnector|Mie": {"model_select": str},
}


def valid_path(path: str) -> bool:
    return (path.endswith(".json") and not any(c in path for c in "\\%\x00?#:")
            and all(part not in ("", ".", "..") for part in path.split("/")))


async def read_saved(path: str | None = None):
    if path is not None and not valid_path(path):
        raise ValueError("工作流路径无效")
    url = "/api/userdata?dir=workflows&recurse=true&split=false" if path is None else (
        "/api/userdata/" + quote("workflows/" + path, safe="")
    )
    try:
        async with httpx.AsyncClient(base_url=get_comfy_client().base_url, trust_env=False, timeout=6) as client:
            async with client.stream("GET", url) as response:
                response.raise_for_status()
                data = bytearray()
                async for chunk in response.aiter_bytes():
                    data.extend(chunk)
                    if len(data) > 16 * 1024 * 1024:
                        raise ValueError("工作流超过 16 MiB")
        body = json.loads(data)
    except (httpx.HTTPError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError("无法读取 ComfyUI 工作流，请检查连接和文件") from exc
    if path is None and isinstance(body, list):
        return sorted(p for p in body if isinstance(p, str) and valid_path(p))
    if path is not None and isinstance(body, dict) and isinstance(body.get("nodes"), list):
        return body
    raise ValueError("请选择 ComfyUI 保存的原画布 JSON")


def digest(data) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def valid_value(value, kind, name):
    if kind is str:
        return (isinstance(value, str) and 0 < len(value.strip()) <= 65536
                and (name != "model_select" or re.fullmatch(r"nous-[a-z0-9-]+", value)))
    if kind is bool:
        return type(value) is bool
    if type(value) not in (int, float) or not 0 < value <= 128 or not math.isfinite(value):
        return False
    return kind is float or type(value) is int


def inspect_canvas(canvas: dict, workflow: dict, mapping: list) -> dict:
    protected = {(str(m.get("comfy_node_id")), m.get("comfy_input")) for m in mapping}
    fields = {}
    structure = []
    ids = set()
    for node in canvas["nodes"]:
        if not isinstance(node, dict) or not isinstance(node.get("id"), (str, int)):
            raise ValueError("画布节点缺少 ID")
        key = str(node["id"])
        if key in ids:
            raise ValueError("画布节点 ID 重复")
        ids.add(key)
        kind = node.get("type")
        inputs = node.get("inputs") or []
        structure.append([key, kind, node.get("mode"), inputs])
        target = workflow.get(key)
        if not target or kind != target.get("class_type") or kind not in FIELDS or node.get("mode", 0) != 0:
            continue
        widgets = [i for i in inputs if isinstance(i, dict) and isinstance(i.get("widget"), dict)]
        values = node.get("widgets_values")
        # Extra widgets such as "after generate" make positional matching ambiguous.
        if not isinstance(values, list) or len(values) != len(widgets):
            continue
        for spec, value in zip(widgets, values, strict=True):
            name = spec.get("name")
            if spec.get("link") is not None or name != spec["widget"].get("name") or (key, name) in protected:
                continue
            expected = FIELDS[kind].get(name)
            current = target["inputs"].get(name)
            if not expected or not valid_value(value, expected, name):
                continue
            if not (valid_value(current, expected, name) or (expected is str and current == "")):
                continue
            fields[f"{key}.{name}"] = {
                "node": key, "input": name, "title": str(node.get("title") or kind)[:120],
                "current": current, "incoming": value,
            }
    return {"digest": digest(canvas), "structure": digest([canvas.get("id"), structure, canvas.get("links")]),
            "fields": fields}


def apply_values(tpl: ComfyTemplate, state: ComfySync, values: dict, *, undo=False):
    workflow = dict(tpl.workflow_json)
    previous = {}
    now = datetime.now(timezone.utc)
    for field, value in values.items():
        node, name = field.rsplit(".", 1)
        target = workflow[node]
        inputs = target["inputs"]
        if inputs[name] == value:
            continue
        previous[field] = inputs[name]
        workflow[node] = {**target, "inputs": {**inputs, name: value}}
    if previous:
        if not undo:
            state.history = [{"at": now.isoformat(), "previous": previous}, *(state.history or [])[:9]]
        tpl.workflow_json = workflow
        tpl.updated_at = now
    state.error = None
