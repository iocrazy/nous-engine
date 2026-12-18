"""Entry point for the version-pinned DiffSynth environment: 训练中样图。

用法:python training_entry.py <live_samples.json> <训练器脚本路径> <训练器参数…>

不改训练器源码:先替换训练器保存 checkpoint 的函数与训练循环入口,再用 runpy 原样执行训练器脚本。
训练开始前出一组底模图(base;续训时不出,那时模型已载入原 checkpoint),每次保存 checkpoint 后用内存里
正在训练的 pipeline 出图;出图后把调度器切回训练态。出图的异常只打印,不向外抛 —— 训练照常继续,最坏是那一列
样图缺失、日志里留一行原因。唯一例外:调度器切不回训练态(TrainingModeLost)会让训练失败,继续训会悄悄训坏。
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


class TrainingModeLost(RuntimeError):
    """出图后没能把调度器切回训练态:继续训练会用推理调度悄悄训坏,必须让训练失败。"""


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
                image = pipe(prompt, **arguments)
                try:
                    image.save(partial)
                except BaseException:
                    partial.unlink(missing_ok=True)
                    raise
                os.replace(partial, target)
    finally:  # 出图中途失败也要切回训练态,否则之后的训练步用的是推理调度
        try:
            pipe.scheduler.set_timesteps(1000, training=True)
        except Exception as exc:
            raise TrainingModeLost(f"出图后无法把调度器切回训练态:{exc}") from exc
    print(f"[samples] {stem}: {len(config['prompts'])} images in {time.time() - started:.1f} s", flush=True)


def safe(pipe, stem: str, config: dict) -> None:
    failed = False
    try:
        render(pipe, stem, config)
    except TrainingModeLost:
        raise
    except Exception as exc:
        traceback.print_exc()
        print(f"[samples] {stem} failed: {str(exc) or type(exc).__name__}", flush=True)
        failed = True
    # 出了 except 块再释放:块内的 traceback 还引用着失败那次出图的张量,那时 empty_cache 还不回它们
    if failed:
        _release_cuda_cache()


def _release_cuda_cache() -> None:
    """出图失败(多半是显存不足)后把这次出图占着的缓存还回去,别挤占接下来的训练步。"""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        traceback.print_exc()


def main() -> None:
    config = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    script, arguments = sys.argv[2], sys.argv[3:]
    # 与直接 `python train.py …` 一致:sys.path[0] 是训练器脚本的目录。必须在 import diffsynth(连带 torch、
    # transformers、accelerate)之前换掉:本目录(backend/src/services)里的 scheduler/、inference/ 等会遮住同名包。
    sys.path[0] = str(Path(script).resolve().parent)

    import diffsynth.diffusion as diffusion
    from diffsynth.diffusion import logger, runner

    original_save = logger.ModelLogger.save_model

    def save_model(self, accelerator, model, file_name):
        original_save(self, accelerator, model, file_name)
        if accelerator.is_main_process:
            safe(accelerator.unwrap_model(model).pipe, Path(file_name).name.removesuffix(".safetensors"), config)

    original_launch = runner.launch_training_task

    def launch_training_task(accelerator, dataset, model, model_logger, *args, **kwargs):
        if accelerator.is_main_process and config.get("base", True):  # 续训时模型已载入原 checkpoint,不是底模
            safe(model.pipe, "base", config)
        return original_launch(accelerator, dataset, model, model_logger, *args, **kwargs)

    logger.ModelLogger.save_model = save_model
    # 训练脚本 `from diffsynth.diffusion import *`,绑定的是包级属性:两处都换
    runner.launch_training_task = launch_training_task
    diffusion.launch_training_task = launch_training_task

    sys.argv = [script, *arguments]  # argv[0] 是训练器脚本,同直接运行
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
