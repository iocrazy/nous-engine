"""Bind MOSS dimensions to the main reference image, preset or custom size."""

import json
import sys
from copy import deepcopy


def migrate_moss_ratio(workflow, params):
    graph, fields = deepcopy((workflow, params))
    by_key = {p["key"]: p for p in fields}
    ratio = by_key["moss_aspect_ratio"]
    mp = by_key["moss_megapixels"]
    if (ratio["comfy_node_id"], mp["comfy_node_id"]) != ("405", "405"):
        raise ValueError("当前模板不使用原版 MOSS 画幅节点，或已完成迁移")
    if (
        graph["405"]["class_type"] != "ResolutionSelector"
        or graph["702"]["inputs"]["string_b"] != "reference"
    ):
        raise ValueError("请检查 MOSS 画幅和反推模式节点")
    image = [by_key["image"]["comfy_node_id"], 0]
    original, custom = "原始比例", "自定义宽高"
    modes = {"input_mode": ["text", "reference"]}

    def add(n, kind, title, **inputs):
        if str(n) in graph:
            raise ValueError(f"节点 #{n} 已占用")
        graph[str(n)] = {"class_type": kind, "_meta": {"title": title}, "inputs": inputs}
        return [str(n), 0]

    def switch(n, title, flag, yes, no):
        return add(n, "ComfySwitchNode", title, switch=flag, on_true=yes, on_false=no)

    latent = graph["403"]["inputs"]
    if (latent["width"], latent["height"]) == (["405", 0], ["405", 1]):
        add(
            758,
            "GoohaiRatioAndResolution",
            "MOSS 自定义画幅",
            比例=custom,
            模式="总像素",
            固定边像素=1024,
            百万像素=2,
            长边最小=512,
            长边最大=2048,
            自定宽度=1024,
            自定高度=1024,
            倍数取整=32,
        )
        add(759, "PrimitiveBoolean", "MOSS 使用自定义画幅", value=False)
        for i, axis in enumerate(("width", "height")):
            latent[axis] = switch(760 + i, "MOSS 输出" + axis, ["759", 0], ["758", i + 1], ["405", i])

        def field(key, label, kind, node, port, **extra):
            p = dict(
                key=key,
                label=label,
                type=kind,
                comfy_node_id=str(node),
                comfy_input=port,
                required=False,
                default=graph[str(node)]["inputs"][port],
                visible_when=dict(modes),
                **extra,
            )
            fields.append(p)
            by_key[key] = p

        field("moss_custom_dimensions", "MOSS 使用自定义画幅", "boolean", 759, "value", hidden=True)
        field(
            "moss_size_ratio",
            "MOSS 扩展画幅",
            "string",
            758,
            "比例",
            hidden=True,
            options=[custom, "5:7", "1:2", "2:1"],
        )
        field("moss_size_mp", "MOSS 扩展画幅像素", "number", 758, "百万像素", hidden=True, min=0.25, max=4)
        for axis, label in (("width", "宽度"), ("height", "高度")):
            field(
                "moss_" + axis,
                "MOSS 自定义" + label,
                "integer",
                758,
                "自定" + label,
                min=32,
                max=4096,
                step=32,
            )

    selection = add(774, "PrimitiveString", "MOSS 画幅", value=original)
    pixels = add(775, "PrimitiveFloat", "MOSS 生成像素（MP）", value=mp["default"])
    follow = add(
        776,
        "StringCompare",
        "跟随原图",
        string_a=selection,
        string_b=original,
        mode="Equal",
        case_sensitive=True,
    )
    fixed = add(
        777,
        "RegexReplace",
        "固定画幅与文生图默认值",
        string=selection,
        regex_pattern=f"^({original}|{custom})$",
        replace="16:9 (Widescreen)",
    )
    combo = add(778, "CR String To Combo", "MOSS 固定画幅", text=fixed)
    graph["405"]["inputs"].update(aspect_ratio=combo, megapixels=pixels)
    size = {
        **graph["758"]["inputs"],
        "图像": image,
        "比例": original,
        "模式": "总像素",
        "百万像素": pixels,
        "倍数取整": 16,
    }
    add(779, "GoohaiRatioAndResolution", "从主图和 MP 计算宽高", **size)
    off = add(780, "PrimitiveBoolean", "固定画幅", value=False)
    use_image = switch(781, "仅图片反推跟随原图", ["702", 0], follow, off)
    manual = add(
        782,
        "StringCompare",
        "手动宽高",
        string_a=selection,
        string_b=custom,
        mode="Equal",
        case_sensitive=True,
    )
    use_manual = switch(783, "手动尺寸开关", ["759", 0], ["759", 0], manual)
    for i, axis in enumerate(("width", "height")):
        inputs = graph[str(760 + i)]["inputs"]
        if latent[axis] != [str(760 + i), 0] or inputs != {
            "switch": ["759", 0],
            "on_true": ["758", i + 1],
            "on_false": ["405", i],
        }:
            raise ValueError("MOSS 尺寸连线与预期不符")
        inputs["switch"] = use_manual
        inputs["on_false"] = switch(
            784 + i, "MOSS " + ("宽度", "高度")[i], use_image, ["779", i + 1], ["405", i]
        )
        by_key["moss_" + axis]["visible_when"] = {**modes, "model": "moss-image", "moss_aspect_ratio": custom}

    presets = ratio["options"]
    ratio.update(
        default=original,
        comfy_node_id="774",
        comfy_input="value",
        options=[{"value": original, "label": "跟随原图（文生图默认 16:9）"}, *presets, custom],
    )
    mp.update(comfy_node_id="775", comfy_input="value")
    mp["visible_when"]["moss_aspect_ratio"] = [
        original,
        *(p["value"] if isinstance(p, dict) else p for p in presets),
    ]
    return graph, fields


if __name__ == "__main__":
    current = json.load(sys.stdin)
    graph, fields = migrate_moss_ratio(current["workflow_json"], current["exposed_params"])
    payload = {"workflow": graph, "mapping": {"exposed_params": fields}, "revision": current["revision"]}
    if current.get("canvas_layout"):
        payload["canvas_layout"] = current["canvas_layout"]
    json.dump(payload, sys.stdout, ensure_ascii=False)
