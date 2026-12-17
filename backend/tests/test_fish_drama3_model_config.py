"""configs/models.d/fishaudio_drama3.yaml 的不变式(纯配置比对,不起子进程、不碰 GPU)。"""
from __future__ import annotations

from pathlib import Path

import yaml

from src.config import load_model_configs
from src.services.inference.tts_fish import FishSpeechAdapter

MODELS_D = Path(__file__).resolve().parents[1] / "configs" / "models.d"
#: Pro 6000(nvidia-smi PCI 序的 index 1)。CLAUDE.md「GPU 放置」节是这个 UUID 的出处。
PRO_6000 = "GPU-d24ed424-5712-55e9-9b95-77d997ac80dc"


def _doc(name: str) -> dict:
    return yaml.safe_load((MODELS_D / name).read_text())


def test_the_model_is_registered_as_tts_on_the_official_server():
    cfg = load_model_configs(apply_overrides=False)["fishaudio_drama3"]
    assert cfg["type"] == "tts"
    assert cfg["adapter"] == "src.services.inference.tts_fish.FishSpeechAdapter"
    assert cfg["paths"]["main"] == "speech/fishaudio-drama-3"


def test_it_is_on_demand_and_never_resident():
    """常驻 = 43 GiB 永久压在 ComfyUI 的卡上,ComfyUI 出不了图。"""
    doc = _doc("fishaudio_drama3.yaml")
    assert not doc.get("resident")
    assert doc["ttl_seconds"] == 3600


def test_the_uuid_names_the_same_card_as_the_gpu_index():
    """`gpu: 1` 是 manager 记预留用的,`gpu_uuid` 是子进程真正落的卡,两者必须是同一张。
    反面对照:它绝不能是 MOSS ASR 那张(GPU 0,已无余量)。"""
    doc = _doc("fishaudio_drama3.yaml")
    assert doc["gpu"] == 1 == _doc("qwen3_vl_reranker_8b.yaml")["gpu"]
    assert doc["params"]["gpu_uuid"] == PRO_6000
    moss = _doc("moss_transcribe_diarize.yaml")
    assert moss["gpu"] == 0 and moss["params"]["gpu_uuid"] != PRO_6000


def test_the_declared_vram_is_the_adapters_estimate():
    assert _doc("fishaudio_drama3.yaml")["vram_mb"] == FishSpeechAdapter.estimated_vram_mb


def test_the_params_construct_the_adapter(tmp_path):
    doc = _doc("fishaudio_drama3.yaml")
    adapter = FishSpeechAdapter(paths={"main": str(tmp_path)}, **doc["params"])
    assert adapter._build_env()["CUDA_VISIBLE_DEVICES"] == PRO_6000
