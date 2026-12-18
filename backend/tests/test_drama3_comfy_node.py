"""ComfyUI 里的 Drama 3 节点:不依赖 ComfyUI / torch 的那部分决定,和它的安装约定。

节点本体(`comfy_nodes/nous_drama3/__init__.py`)import 了 comfy 与 torch,CI 里跑不了;
真机验证见 docs/drama3-in-comfyui.md。
"""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
NODE = REPO / "comfy_nodes" / "nous_drama3"
_spec = importlib.util.spec_from_file_location("nous_drama3_policy", NODE / "policy.py")
policy = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(policy)
GIB = policy.GIB


@pytest.mark.parametrize("available_gib, headroom, parks", [
    (100, 24, True),    # 放进内存后还剩 60
    (64, 24, True),     # 正好剩 24
    (63, 24, False),    # 差 1 GiB 就不放
    (55, 24, False),    # 2026-12-18 实测的场景:放了只剩 15 GiB
    (55, 8, True),
    (30, 0, False),     # 连模型本身都放不下
])
def test_the_model_is_parked_in_ram_only_when_enough_ram_stays_free(available_gib, headroom, parks):
    assert policy.can_park_in_ram(available_gib * GIB, headroom) is parks


def test_references_are_parsed_and_blank_means_none():
    assert policy.parse_references("") == [] and policy.parse_references("  ") == []
    refs = policy.parse_references(
        '[{"file": "a.wav", "text": " 你好 "}, {"file": "b.flac", "text": "嗯", "speaker": 3}]')
    assert refs == [{"file": "a.wav", "text": "你好", "speaker": None},
                    {"file": "b.flac", "text": "嗯", "speaker": 3}]


@pytest.mark.parametrize("raw, needle", [
    ("{not json", "JSON"),
    ('{"file": "a.wav"}', "list"),
    ('["a.wav"]', "object"),
    ('[{"file": "../secret.wav", "text": "x"}]', "plain file name"),
    ('[{"file": "/etc/passwd", "text": "x"}]', "plain file name"),
    ('[{"file": "sub/a.wav", "text": "x"}]', "plain file name"),
    ('[{"file": ".hidden", "text": "x"}]', "plain file name"),
    ('[{"file": "", "text": "x"}]', "plain file name"),
    ('[{"file": "a.wav", "text": "  "}]', "transcript"),
    ('[{"file": "a.wav"}]', "transcript"),
    ('[{"file": "a.wav", "text": "x", "speaker": 16}]', "speaker"),
    ('[{"file": "a.wav", "text": "x", "speaker": -1}]', "speaker"),
    ('[{"file": "a.wav", "text": "x", "speaker": true}]', "speaker"),
    ('[{"file": "a.wav", "text": "x", "speaker": "1"}]', "speaker"),
])
def test_bad_references_are_refused(raw, needle):
    with pytest.raises(ValueError, match=needle):
        policy.parse_references(raw)


def test_the_extra_packages_are_pinned_and_never_touch_what_comfyui_already_has():
    lines = [line.strip() for line in (NODE / "requirements.txt").read_text().splitlines()
             if line.strip() and not line.startswith("#")]
    assert lines and all(re.fullmatch(r"[a-z0-9-]+==[0-9][0-9a-z.]*", line) for line in lines)
    names = {line.split("==")[0] for line in lines}
    # 这些是 ComfyUI 自己的包;写进来就会被换版本,现有节点跟着坏。
    assert not names & {"torch", "torchaudio", "torchvision", "transformers", "numpy", "pydantic", "tokenizers"}
    installer = (REPO / "infra" / "install-drama3-comfy-node.sh").read_text()
    assert "--no-deps" in installer


def test_the_comfyui_unit_gives_the_node_what_it_needs():
    unit = (REPO / "infra" / "systemd" / "nous-engine-comfyui.service").read_text()
    exec_start = next(line for line in unit.splitlines() if line.startswith("ExecStart="))
    # 默认分配器下 Drama 3 预热会让整个 ComfyUI 进程 abort。
    assert "--disable-cuda-malloc" in exec_start
    assert "Environment=NOUS_FISH_SPEECH_DIR=" in unit and "Environment=NOUS_DRAMA3_MODEL_DIR=" in unit
