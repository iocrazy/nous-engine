"""Entry point for the version-pinned DiffSynth environment."""

import argparse
import json
from pathlib import Path

LORA_A = ".lora_A.weight"
LORA_B = ".lora_B.weight"


def flatten_rgb(path):
    """读成 RGB;带透明通道的图先铺白底,否则透明区域会露出像素里残留的颜色。"""
    from PIL import Image

    with Image.open(path) as source:
        if source.mode == "RGB":
            return source.copy()
        image = source.convert("RGBA")
    canvas = Image.new("RGBA", image.size, "white")
    canvas.alpha_composite(image)
    return canvas.convert("RGB")


# 社区 LoRA 的键名前缀:ComfyUI 存 diffusion_model.,diffusers 存 transformer.;训练器的模块名不带前缀
LORA_PREFIXES = ("diffusion_model.", "transformer.")
GATE_UP = ".img_mlp.gate_up."


def normalize_lora_keys(state: dict) -> dict:
    """把 ComfyUI / diffusers 格式的 Qwen-Image-2.1 LoRA 键名换成训练器的模块名。

    ComfyUI 加载时把每层 MLP 的 gate_layer 与 proj 按行拼成一个 gate_up(前一半 gate_layer,后一半 proj),
    针对它训练的 LoRA 也写成 gate_up。B 按行拆两半、A 两边共用,融合结果与 ComfyUI 完全一致。
    行数为奇数的 gate_up 不拆,留给 validate_lora_targets 报不匹配。
    """
    out = {}
    for key, value in state.items():
        for prefix in LORA_PREFIXES:
            if key.startswith(prefix):
                key = key[len(prefix):]
                break
        if GATE_UP in key:
            head, tail = key.split(GATE_UP, 1)
            gate, proj = f"{head}.img_mlp.gate_layer.{tail}", f"{head}.img_mlp.proj.{tail}"
            if tail == "lora_A.weight":
                out[gate] = out[proj] = value
                continue
            if tail == "lora_B.weight" and value.shape[0] % 2 == 0:
                half = value.shape[0] // 2
                out[gate], out[proj] = value[:half], value[half:]
                continue
        out[key] = value
    return out


def validate_lora_targets(module, weights) -> int:
    targets = dict(module.named_modules())
    names = {key.removesuffix(LORA_A) for key in weights if key.endswith(LORA_A)}
    names.update(key.removesuffix(LORA_B) for key in weights if key.endswith(LORA_B))
    if not names:
        raise ValueError("Checkpoint 未包含可试载的 LoRA 参数")

    for name in sorted(names):
        down, up = weights.get(name + LORA_A), weights.get(name + LORA_B)
        base = getattr(targets.get(name), "weight", None)
        if down is None or up is None or base is None:
            raise ValueError(f"LoRA 参数与底模不匹配：{name}")
        if len(down.shape) != 2 or len(up.shape) != 2:
            raise ValueError(f"LoRA 参数维度无效：{name}")
        if down.shape[0] <= 0 or down.shape[0] != up.shape[1] or (up.shape[0], down.shape[1]) != tuple(base.shape):
            raise ValueError(f"LoRA 参数尺寸与底模不匹配：{name}")
    return len(names)


def main() -> None:
    import torch
    from diffsynth.pipelines.qwen_image_21 import ModelConfig, QwenImage21Pipeline
    from safetensors.torch import load_file

    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    config = json.loads(parser.parse_args().config.read_text(encoding="utf-8"))
    output = Path(config["output"])
    pipe = QwenImage21Pipeline.from_pretrained(
        torch_dtype=torch.bfloat16, device="cuda",
        model_configs=[ModelConfig(path=path) for path in config["weights"]],
        processor_config=ModelConfig(path=config["processor"]),
    )
    # 旧配置只有 checkpoint 一项:等价于强度 1 的单个 LoRA
    loras = config["loras"] if "loras" in config else [{"path": config["checkpoint"], "strength": 1.0}]
    loader = pipe.lora_loader(device=pipe.device, torch_dtype=pipe.torch_dtype)
    converted = []
    for index, lora in enumerate(loras, start=1):  # 出图前全部校验完:有问题就不浪费一次底模出图
        try:
            state = normalize_lora_keys(loader.convert_state_dict(load_file(lora["path"], device="cpu")))
            matched = validate_lora_targets(pipe.dit, state)
        except KeyError as exc:
            raise ValueError(f"第 {index} 个 LoRA:Checkpoint 的 LoRA 权重不完整") from exc
        except ValueError as exc:
            raise ValueError(f"第 {index} 个 LoRA:{exc}") from exc
        print(f"第 {index} 个 LoRA:已验证 {matched} 个参数目标与底模匹配")
        converted.append((state, lora["strength"]))
    arguments = {
        "seed": config["seed"],
        "width": config["size"],
        "height": config["size"],
        "num_inference_steps": config["steps"],
    }
    edit_images = [flatten_rgb(path) for path in config["edit_images"]]
    if edit_images:
        arguments["edit_image"] = edit_images
    pipe(config["prompt"], **arguments).save(output / "base.png")
    for state, strength in converted:  # 逐个按强度融合进权重
        pipe.load_lora(pipe.dit, state_dict=state, alpha=strength, hotload=False)
    pipe(config["prompt"], **arguments).save(output / "lora.png")


if __name__ == "__main__":
    main()
