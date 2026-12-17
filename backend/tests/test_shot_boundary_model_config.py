"""configs/models.d/transnetv2.yaml 的不变式(纯配置比对,不起子进程、不碰 GPU)。"""
from __future__ import annotations

import re
from pathlib import Path

import yaml

from src.config import load_model_configs, recommend_vram_budget_gb
from src.services.inference.shot_boundary import ShotBoundaryAdapter
from src.services.workflow_snapshot import _METER_DIM_BY_CATEGORY

MODELS_D = Path(__file__).resolve().parents[1] / "configs" / "models.d"


def _doc(name: str) -> dict:
    return yaml.safe_load((MODELS_D / name).read_text())


def test_the_model_is_registered_with_its_own_type():
    cfg = load_model_configs(apply_overrides=False)["transnetv2"]
    assert cfg["type"] == "shot_boundary"
    assert cfg["adapter"] == "src.services.inference.shot_boundary.ShotBoundaryAdapter"
    assert cfg.get("resident") is True      # 数据面不懒加载:不常驻 = 503 model_not_ready


def test_the_uuid_names_the_same_card_as_the_gpu_index():
    """`gpu: 0` 是 manager 记预留用的,`gpu_uuid` 是子进程真正落的卡。两者说的必须是同一张:
    否则预留记在一张卡上、显存占在另一张上(ComfyUI 独占的那张)。仓库里 index→UUID 的
    另一个真相源是 MOSS ASR 的 yaml(同样钉 gpu: 0 + UUID),拿它对。"""
    mine, moss = _doc("transnetv2.yaml"), _doc("moss_transcribe_diarize.yaml")
    assert mine["gpu"] == moss["gpu"] == 0
    assert mine["params"]["gpu_uuid"] == moss["params"]["gpu_uuid"]


def test_the_declared_vram_is_the_adapters_estimate():
    assert _doc("transnetv2.yaml")["vram_mb"] == ShotBoundaryAdapter.estimated_vram_mb


def test_the_params_construct_the_adapter(tmp_path):
    doc = _doc("transnetv2.yaml")
    assert re.fullmatch(r"[0-9a-f]{64}", doc["params"]["sha256"])
    adapter = ShotBoundaryAdapter(paths={"main": str(tmp_path)}, **doc["params"])
    argv = adapter._build_argv(1)
    assert doc["params"]["sha256"] in argv
    assert adapter._build_env()["CUDA_VISIBLE_DEVICES"] == doc["params"]["gpu_uuid"]


def test_the_type_is_known_to_budget_and_metering():
    # 单次前向、无 KV:与 embedding 同档(权重 × 1.25,下限 1 GB),不是 llm 的 +6 GB。
    assert recommend_vram_budget_gb("shot_boundary", 0.03) == 1.0
    assert recommend_vram_budget_gb("shot_boundary", 4.0) == 5.0
    assert _METER_DIM_BY_CATEGORY["shot_boundary"] == "calls"
