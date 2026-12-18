"""Entry point for the version-pinned DiffSynth environment: 训练中样图。

用法:python training_entry.py <live_samples.json> <训练器脚本路径> <训练器参数…>

不改训练器源码:先替换训练器保存 checkpoint 的函数与训练循环入口,再用 runpy 原样执行训练器脚本。
训练开始前出一组底模图(base),每次保存 checkpoint 后用内存里正在训练的 pipeline 出图;出图后把调度器
切回训练态。出图的任何异常只打印,不向外抛 —— 训练照常继续,最坏是那一列样图缺失、日志里留一行原因。
"""

import json
import os
import runpy
import sys
import time
import traceback
from pathlib import Path

try:  # 在训练器 venv 里以脚本运行:同目录模块直接可见
    from training_preview import flatten_rgb
except ImportError:  # 后端测试里作为包导入
    from src.services.training_preview import flatten_rgb


def _edit_images(config: dict) -> list:
    """编辑输入图只读一次;放在出图路径里读,读失败也只算这次出图失败。"""
    if "_edit_images" not in config:
        config["_edit_images"] = [flatten_rgb(path) for path in config["edit_images"]]
    return config["_edit_images"]


def render(pipe, stem: str, config: dict) -> None:
    import torch

    started = time.time()
    output = Path(config["output"])
    arguments = {
        "seed": config["seed"],
        "width": config["size"],
        "height": config["size"],
        "num_inference_steps": config["steps"],
    }
    try:
        edit_images = _edit_images(config)
        if edit_images:
            arguments["edit_image"] = edit_images
        with torch.no_grad():
            for index, prompt in enumerate(config["prompts"]):
                target = output / f"{stem}-p{index}.png"
                partial = output / f".{target.name}"  # 写完再改名:接口读图、按文件计数都不会碰到半张
                pipe(prompt, **arguments).save(partial)
                os.replace(partial, target)
    finally:  # 出图中途失败也要切回训练态,否则之后的训练步用的是推理调度
        pipe.scheduler.set_timesteps(1000, training=True)
    print(f"[samples] {stem}: {len(config['prompts'])} images in {time.time() - started:.1f} s", flush=True)


def safe(pipe, stem: str, config: dict) -> None:
    try:
        render(pipe, stem, config)
    except Exception as exc:
        traceback.print_exc()
        print(f"[samples] {stem} failed: {str(exc) or type(exc).__name__}", flush=True)


def main() -> None:
    import diffsynth.diffusion as diffusion
    from diffsynth.diffusion import logger, runner

    config = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    script, arguments = sys.argv[2], sys.argv[3:]

    original_save = logger.ModelLogger.save_model

    def save_model(self, accelerator, model, file_name):
        original_save(self, accelerator, model, file_name)
        if accelerator.is_main_process:
            safe(accelerator.unwrap_model(model).pipe, Path(file_name).name.removesuffix(".safetensors"), config)

    original_launch = runner.launch_training_task

    def launch_training_task(accelerator, dataset, model, model_logger, *args, **kwargs):
        if accelerator.is_main_process:
            safe(model.pipe, "base", config)
        return original_launch(accelerator, dataset, model, model_logger, *args, **kwargs)

    logger.ModelLogger.save_model = save_model
    # 训练脚本 `from diffsynth.diffusion import *`,绑定的是包级属性:两处都换
    runner.launch_training_task = launch_training_task
    diffusion.launch_training_task = launch_training_task

    # 与直接 `python train.py …` 一致:argv[0] 是训练器脚本,sys.path[0] 是它的目录(不是本目录)
    sys.argv = [script, *arguments]
    sys.path[0] = str(Path(script).resolve().parent)
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
