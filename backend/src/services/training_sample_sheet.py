"""Entry point for the version-pinned DiffSynth environment: checkpoint(× 强度)× 提示词样图网格。

加载一次模型,先出各提示词的底模图,再逐个 checkpoint(网格对比再逐个强度)融合 LoRA 出图。
load_lora(hotload=False) 把 LoRA 融进权重,clear_lora 撤不掉;所以融合前把目标模块的权重
克隆到 CPU,这个 checkpoint 出完图后原地拷回。
"""

import argparse
import json
import os
from pathlib import Path

try:  # 在训练器 venv 里以脚本运行:同目录模块直接可见
    from training_preview import LORA_A, flatten_rgb, validate_lora_targets
except ImportError:  # 后端测试里作为包导入
    from src.services.training_preview import LORA_A, flatten_rgb, validate_lora_targets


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
    arguments = {
        "seed": config["seed"],
        "width": config["size"],
        "height": config["size"],
        "num_inference_steps": config["steps"],
    }
    edit_images = [flatten_rgb(path) for path in config["edit_images"]]
    if edit_images:
        arguments["edit_image"] = edit_images

    def render(stem: str) -> None:
        for index, prompt in enumerate(config["prompts"]):
            target = output / f"{stem}-p{index}.png"
            partial = output / f".{target.name}"  # 写完再改名:运行中按文件数算进度、接口读图都不会碰到半张
            pipe(prompt, **arguments).save(partial)
            os.replace(partial, target)

    render("base")
    # 网格对比:每个 checkpoint 按这些强度各出一列(文件名带强度序号);自动样图没有这一项,强度 1、文件名不带序号
    strengths = config.get("strengths")
    loader = pipe.lora_loader(device=pipe.device, torch_dtype=pipe.torch_dtype)
    for checkpoint in config["checkpoints"]:
        try:
            converted = loader.convert_state_dict(load_file(checkpoint, device="cpu"))
        except KeyError as exc:
            raise ValueError(f"Checkpoint 的 LoRA 权重不完整:{Path(checkpoint).name}") from exc
        matched = validate_lora_targets(pipe.dit, converted)
        print(f"{Path(checkpoint).name}: 已验证 {matched} 个 LoRA 参数目标与底模匹配", flush=True)
        modules = dict(pipe.dit.named_modules())
        targets = {key.removesuffix(LORA_A) for key in converted if key.endswith(LORA_A)}
        saved = {name: modules[name].weight.detach().to("cpu", copy=True) for name in targets}
        stem = Path(checkpoint).name.removesuffix(".safetensors")
        for k, strength in enumerate(strengths or [None]):
            if strength is None:
                pipe.load_lora(pipe.dit, state_dict=converted, hotload=False)
                render(stem)
            else:
                pipe.load_lora(pipe.dit, state_dict=converted, alpha=strength, hotload=False)
                render(f"{stem}-s{k}")
            modules = dict(pipe.dit.named_modules())
            for name, weight in saved.items():  # 每一列出完都拷回原权重,下一个强度从底模重新融合
                modules[name].weight.data.copy_(weight)
        del saved, converted


if __name__ == "__main__":
    main()
