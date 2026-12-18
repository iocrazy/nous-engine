"""编辑数据集的分组规则:纯逻辑,不碰数据库。"""

from dataclasses import dataclass, field

MISSING_OUTPUT = "缺少输出"
EXTRA_OUTPUT = "输出多于一张"
MISSING_CAPTION = "缺少描述"


@dataclass
class Group:
    key: str
    output: dict | None
    inputs: list[dict | None]
    problems: list[str] = field(default_factory=list)


def derive_key(stem: str) -> str:
    return stem.split("_", 1)[0] or stem  # 以 _ 开头时不推出空组键


def build_groups(samples: list[dict], slot_count: int) -> list[Group]:
    buckets: dict[str, list[dict]] = {}
    for sample in sorted(samples, key=lambda item: item["position"]):
        if sample.get("slot") is None:
            continue
        key = sample.get("group_key") or derive_key(sample["stem"])
        buckets.setdefault(key, []).append(sample)

    groups = []
    for key, members in buckets.items():
        outputs = [m for m in members if m["slot"] == 0]
        problems = []
        if not outputs:
            problems.append(MISSING_OUTPUT)
        elif len(outputs) > 1:
            problems.append(EXTRA_OUTPUT)
        inputs: list[dict | None] = []
        for number in range(1, slot_count + 1):
            found = [m for m in members if m["slot"] == number]
            inputs.append(found[0] if found else None)
            if not found:
                problems.append(f"输入 {number} 缺少")
            elif len(found) > 1:
                problems.append(f"输入 {number} 多于一张")
        output = outputs[0] if outputs else None
        if output is not None and not output["caption"].strip():
            problems.append(MISSING_CAPTION)
        groups.append(Group(key=key, output=output, inputs=inputs, problems=problems))
    return groups


def trainable(group: Group, *, allow_blank: bool) -> bool:
    return not [p for p in group.problems if not (allow_blank and p == MISSING_CAPTION)]
