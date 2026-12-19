from __future__ import annotations

import asyncio
import csv
import fcntl
import json
import logging
import math
import os
import re
import shutil
import signal
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from sqlalchemy import func, select, update

from src.models.database import get_session_factory
from src.models.training import TrainingRun
from src.services import training_gpu
from src.services.training_models import MODEL_ID, WEIGHTS, model_components

logger = logging.getLogger(__name__)
RECIPE = {"id": MODEL_ID, "trainer": "diffsynth", "modes": ("image", "edit")}
TRAINER_REVISION = "4f67cdf053341ee19a1995b99f3edce76ec11d1c"
TRAINER_SCRIPT = "examples/qwen_image_21/model_training/train.py"
PREVIEW_SCRIPT = Path(__file__).with_name("training_preview.py")
SAMPLE_SHEET_SCRIPT = Path(__file__).with_name("training_sample_sheet.py")
ENTRY_SCRIPT = Path(__file__).with_name("training_entry.py")
ACTIVE = ("preparing", "running", "cancelling")
ARTIFACT = re.compile(r"(?:step|epoch)-[0-9]+\.safetensors")
# 样图文件名是前后端契约:底模 base-p{i}.png,LoRA {checkpoint 去掉扩展名}-p{i}.png
SAMPLE_IMAGE = re.compile(r"^(?:base|(?:step|epoch)-[0-9]+(?:-s[0-4])?)-p[0-3]\.png$")
GPU_UUID = re.compile(r"GPU-[0-9a-fA-F-]{36}")
MIN_FREE_MIB = 40 * 1024
# 「空闲」允许的已占用量(总量 − 空闲,含驱动自身预留约 0.6 GiB)。训练卡与 ComfyUI 共用:ComfyUI 托管过
# Drama 3 之后,空闲时自己的 CUDA 上下文约 1.6 GiB(2026-12-18 实测,合计 2.2 GiB),2 GiB 的旧值会让队列永远等待。
# 真有模型在卡上时占用是几十 GiB,另有 MIN_FREE_MIB 兜住训练所需的空闲量。
IDLE_VRAM_OVERHEAD_MIB = 4 * 1024
PREVIEW_INPUTS = "preview-inputs"
PREVIEW_INPUT_TOKEN = re.compile(r"[0-9a-f]{32}")
PREVIEW_INPUT_FILE = re.compile(r"([1-4])\.(?:png|jpg|webp)")
PREVIEW_INPUT_TTL = 24 * 3600
RUN_ID = re.compile(r"[0-9a-f]{32}")
# 非默认优化器 → 训练器 --customized_optimizer 的类路径(构造参数 lr、weight_decay);adamw 是训练器默认,不加 flag
OPTIMIZERS = {"adam": "torch.optim.Adam", "sgd": "torch.optim.SGD"}
LORA_LIBRARY = "qwen2.1"
# LoRA 库里可被测试器引用的文件名(相对 NOUS_TRAINING_LORA_ROOT):只认 qwen2.1/ 下一层。文件名只要是单个路径分量
# (不含 / 与 \、不含控制字符、不以 . 开头)即可 —— 括号等标点也行;名字只写进 JSON 配置,不进命令行。另排除:
# 孤立代理(非 UTF-8 文件名经 surrogateescape 解码而来,JSON 编码会 500)、行/段分隔符与 NEL、双向覆盖/隔离控制符
_LORA_BANNED = r"/\\\x00-\x1f\x7f\x85\u2028\u2029\u202a-\u202e\u2066-\u2069\ud800-\udfff"
LORA_FILE = re.compile(rf"qwen2\.1/[^.{_LORA_BANNED}][^{_LORA_BANNED}]*\.safetensors")


@dataclass(frozen=True)
class TrainingConfig:
    data: Path
    trainer: Path | None
    models: Path | None
    gpu: str


def settings() -> TrainingConfig:
    def path(key: str) -> Path | None:
        value = os.getenv(key)
        return Path(value).expanduser().resolve() if value else None

    return TrainingConfig(
        path("NOUS_TRAINING_DATA_DIR") or (Path.home() / ".local/share/nous-engine/training").resolve(),
        path("NOUS_TRAINING_DIFFSYNTH_DIR"),
        path("NOUS_TRAINING_MODEL_ROOT"),
        os.getenv("NOUS_TRAINING_GPU_UUID", ""),
    )


def now() -> datetime:
    return datetime.now(timezone.utc)


async def _read_command(*args: str, timeout: int = 8, env: dict | None = None) -> str:
    proc = await asyncio.create_subprocess_exec(
        *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL, env=env,
    )
    try:
        output, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except (TimeoutError, asyncio.CancelledError):
        if proc.returncode is None:
            proc.kill()
        await proc.wait()
        raise
    if proc.returncode:
        raise ValueError("命令返回失败")
    return output.decode(errors="replace").strip()


def trainer_env(gpu: str) -> dict[str, str]:
    env = {key: os.environ[key] for key in ("HOME", "PATH", "LANG", "LD_LIBRARY_PATH") if key in os.environ}
    return {
        **env, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": gpu,
        "DIFFSYNTH_SKIP_DOWNLOAD": "True", "HF_HUB_OFFLINE": "1",
        "PYTHONUNBUFFERED": "1",
    }


async def preflight(config: TrainingConfig, *, probe_trainer: bool = False) -> dict:
    model, missing = model_components(config.models)
    python = config.trainer / ".venv/bin/python" if config.trainer else None
    script = config.trainer / TRAINER_SCRIPT if config.trainer else None
    trainer_error = None
    if not python or not script or not os.access(python, os.X_OK) or not script.is_file():
        trainer_error = "请配置 DiffSynth-Studio 目录及其独立 .venv"
    else:
        try:
            revision = await _read_command("git", "-C", str(config.trainer), "rev-parse", "HEAD")
            if revision != TRAINER_REVISION:
                trainer_error = "DiffSynth-Studio 版本与训练配方不匹配"
            elif probe_trainer:
                await _read_command(str(python), str(script), "--help", timeout=25, env=trainer_env(""))
        except (OSError, ValueError, TimeoutError):
            trainer_error = "无法确认 DiffSynth-Studio 版本或训练依赖"

    gpu_error = None
    gpu_info = None
    gpu_busy = False
    if not GPU_UUID.fullmatch(config.gpu):
        gpu_error = "请配置专用训练 GPU 的 UUID"
    else:
        try:
            info = await _read_command(
                "nvidia-smi", "--id", config.gpu, "--query-gpu=uuid,name,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            )
            uuid, name, free, total = next(csv.reader([info], skipinitialspace=True))
            if uuid != config.gpu:
                raise ValueError("GPU UUID mismatch")
            gpu_info = {"uuid": uuid, "name": name, "free_mib": int(free), "total_mib": int(total)}
            gpu_busy = int(total) >= MIN_FREE_MIB and (
                int(free) < MIN_FREE_MIB or int(total) - int(free) > IDLE_VRAM_OVERHEAD_MIB
            )
            if int(total) < MIN_FREE_MIB:
                gpu_error = "训练配方要求至少 40 GiB 显存"
            elif gpu_busy:
                gpu_error = "训练 GPU 正在使用，任务会等待设备空闲"
        except (OSError, ValueError, TimeoutError):
            gpu_error = "无法读取训练 GPU 状态"

    storage_error = None
    free_bytes = None
    existing = next((path for path in [config.data, *config.data.parents] if path.exists()), None)
    if existing is not None:
        free_bytes = shutil.disk_usage(existing).free
    if free_bytes is None or free_bytes < 2 * 1024 ** 3 or not os.access(existing, os.W_OK):
        storage_error = "训练目录不可写或可用空间不足"
    can_queue = bool(model) and not any((trainer_error, gpu_error and not gpu_busy, storage_error))
    return {
        "ready": can_queue and not gpu_busy, "can_queue": can_queue, "gpu_busy": gpu_busy,
        "recipe": MODEL_ID, "trainer": RECIPE["trainer"], "revision": TRAINER_REVISION, "model_path": str(model) if model else None,
        "missing": missing, "trainer_path": str(config.trainer) if config.trainer else None,
        "trainer_error": trainer_error, "gpu": gpu_info, "gpu_error": gpu_error,
        "storage_error": storage_error, "free_bytes": free_bytes,
    }


MEMINFO = Path("/proc/meminfo")
HARDWARE_GPU_FIELDS = (
    ("name", "name", str), ("temperature_c", "temperature.gpu", int), ("utilization_percent", "utilization.gpu", int),
    ("power_w", "power.draw", float), ("power_limit_w", "power.limit", float), ("fan_percent", "fan.speed", int),
    ("memory_used_mib", "memory.used", int), ("memory_total_mib", "memory.total", int),
)


# nvidia-smi 卡在 D 态时(2026-09-02 驱动事故)子进程永远不退:读数走异步子进程不占工作线程,
# 且同一时刻最多一个在跑 —— 前一个未结束时新的调用直接得到 gpu: None,不叠加进程。
HARDWARE_WAIT = 10  # 调用方最多等这么久(秒);超时后读数仍在后台,占着「在跑」的名额
_gpu_reading: asyncio.Task | None = None


def _parse_gpu_row(output: str) -> dict | None:
    try:
        row = next(csv.reader([output.strip()], skipinitialspace=True))
        if len(row) != len(HARDWARE_GPU_FIELDS):
            raise ValueError("nvidia-smi 输出列数不符")
        return {
            key: None if value.strip() in ("[N/A]", "N/A", "[Not Supported]") else cast(value.strip())
            for (key, _, cast), value in zip(HARDWARE_GPU_FIELDS, row)
        }
    except (ValueError, StopIteration):
        return None


async def _read_gpu(gpu: str) -> dict | None:
    try:
        output = await _read_command(
            "nvidia-smi", "--id", gpu, "--query-gpu=" + ",".join(field for _, field, _ in HARDWARE_GPU_FIELDS),
            "--format=csv,noheader,nounits",
        )
    except (OSError, ValueError, TimeoutError):
        return None
    return _parse_gpu_row(output)


async def _hardware_gpu(gpu: str) -> dict | None:
    global _gpu_reading
    if not GPU_UUID.fullmatch(gpu):
        return None
    loop = asyncio.get_running_loop()
    if _gpu_reading is not None and not _gpu_reading.done() and _gpu_reading.get_loop() is loop:
        return None  # 上一次读数还没结束
    task = _gpu_reading = loop.create_task(_read_gpu(gpu))
    try:
        return await asyncio.wait_for(asyncio.shield(task), timeout=HARDWARE_WAIT)
    except TimeoutError:
        return None


def _hardware_memory() -> dict | None:
    try:
        values = {}
        for line in MEMINFO.read_text().splitlines():
            key, _, rest = line.partition(":")
            if key in ("MemTotal", "MemAvailable"):
                values[key] = int(rest.split()[0])  # kB
        total, available = values["MemTotal"], values["MemAvailable"]
    except (OSError, ValueError, IndexError, KeyError):
        return None
    return {"used_mib": (total - available) // 1024, "total_mib": total // 1024}


async def hardware(config: TrainingConfig) -> dict:
    """训练卡、CPU、内存的即时读数;读不到的部分为 None,不抛异常。"""
    try:
        load = os.getloadavg()[0]
    except OSError:
        load = 0.0
    return {
        "gpu": await _hardware_gpu(config.gpu),
        "cpu": {"load_1m": float(load), "cores": os.cpu_count() or 1},
        "memory": _hardware_memory(),
    }


def weight_paths(model: Path) -> list:
    paths = [[str(model / item) for item in group] for group in WEIGHTS]
    return [paths[0], paths[1], paths[2][0]]


def prune_preview_inputs(data: Path) -> None:
    """尽力删掉超过 24 小时的预览输入图目录;出错一律忽略(下次上传再试)。"""
    deadline = time.time() - PREVIEW_INPUT_TTL
    try:
        for entry in (data / PREVIEW_INPUTS).iterdir():
            if PREVIEW_INPUT_TOKEN.fullmatch(entry.name) and entry.lstat().st_mtime < deadline:
                shutil.rmtree(entry, ignore_errors=True)
    except OSError:
        pass


def save_preview_inputs(data: Path, images: list[tuple[str, bytes]]) -> str:
    """把已校验过的 (扩展名, 内容) 依次存成 preview-inputs/<token>/<序号>.<扩展名>;失败不留半个目录。"""
    token = os.urandom(16).hex()
    directory = data / PREVIEW_INPUTS / token
    data.mkdir(mode=0o700, parents=True, exist_ok=True)
    directory.parent.mkdir(exist_ok=True)
    directory.mkdir()
    try:
        for index, (suffix, content) in enumerate(images, start=1):
            (directory / f"{index}.{suffix}").write_bytes(content)
    except BaseException:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    return token


def preview_input_paths(data: Path, token: str) -> list[str] | None:
    """token 目录里的输入图(相对 data 的路径,按序号);目录不存在或没有图 → None。"""
    if not PREVIEW_INPUT_TOKEN.fullmatch(token):
        return None
    directory = data / PREVIEW_INPUTS / token
    if directory.is_symlink() or not directory.is_dir():
        return None
    found = sorted((int(match[1]), path.name) for path in directory.iterdir()
                   if (match := PREVIEW_INPUT_FILE.fullmatch(path.name)) and path.is_file() and not path.is_symlink())
    return [f"{PREVIEW_INPUTS}/{token}/{name}" for _, name in found] or None


def _edit_image_paths(config: TrainingConfig, spec: dict) -> list[str]:
    root = config.data.resolve()
    paths = []
    for item in spec.get("edit_images", []):
        path = (root / item).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("预览输入图不存在")
        paths.append(str(path))
    return paths


def lora_root() -> Path | None:
    """ComfyUI 的 LoRA 根目录(NOUS_TRAINING_LORA_ROOT,已解析);未配置或不是目录 → None。"""
    value = os.getenv("NOUS_TRAINING_LORA_ROOT")
    if not value:
        return None
    root = Path(value).expanduser().resolve()
    return root if root.is_dir() else None


def lora_library_file(name: str) -> Path | None:
    """LoRA 库里的一个文件:名字合规、是常规文件(不是符号链接)、解析后仍在 qwen2.1/ 内;否则 None。"""
    root = lora_root()
    if root is None or not LORA_FILE.fullmatch(name):
        return None
    path = root / name
    try:
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root / LORA_LIBRARY):
            return None
    except OSError:  # 名字过长(ENAMETOOLONG)等:当作不存在
        return None
    return path


def lora_library() -> dict:
    """GET /loras 的内容:qwen2.1/ 下可被测试器引用的常规 .safetensors 文件,按名称排序。"""
    root = lora_root()
    if root is None:
        return {"root_configured": False, "items": []}
    items = []
    try:
        entries = sorted((root / LORA_LIBRARY).iterdir(), key=lambda path: path.name)
    except OSError:
        entries = []
    for path in entries:
        name = f"{LORA_LIBRARY}/{path.name}"
        try:
            if lora_library_file(name) is None:
                continue
            stat = path.stat()
        except OSError:  # 列目录之后被删:跳过
            continue
        items.append({"file": name, "size": stat.st_size,
                      "modified_at": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat()})
    return {"root_configured": True, "items": items}


def _write_preview_config(config: TrainingConfig, model: Path, output: Path, spec: dict,
                          loras: list[dict]) -> list[str]:
    assert config.trainer is not None
    edit_images = _edit_image_paths(config, spec)
    config_file = output / "preview.json"
    config_file.write_text(json.dumps({
        **{key: spec[key] for key in ("prompt", "seed", "size", "steps")},
        "loras": loras, "output": str(output),
        "processor": str(model / "processor"), "weights": weight_paths(model),
        "edit_images": edit_images,
    }, ensure_ascii=False), encoding="utf-8")
    return [str(config.trainer / ".venv/bin/python"), str(PREVIEW_SCRIPT), str(config_file)]


def preview_command(config: TrainingConfig, model: Path, output: Path, spec: dict) -> list[str]:
    checkpoint = config.data / "runs" / spec["source_run"] / spec["checkpoint"]
    if not checkpoint.is_file() or checkpoint.is_symlink():
        raise ValueError("选定的 checkpoint 不存在")
    # 旧预览 spec 没有 strength:等价于强度 1
    return _write_preview_config(config, model, output, spec,
                                 [{"path": str(checkpoint), "strength": spec.get("strength", 1.0)}])


def _test_lora_path(config: TrainingConfig, item: dict) -> Path:
    """执行时重新解析测试器的一个 LoRA:排队期间文件可能被删或换成符号链接。"""
    if "file" in item:
        name, path = item["file"], lora_library_file(item["file"])
    else:
        name, path = item["checkpoint"], None
        if RUN_ID.fullmatch(item["run"]) and ARTIFACT.fullmatch(name):
            candidate = config.data / "runs" / item["run"] / name
            if candidate.is_file() and not candidate.is_symlink():
                path = candidate
    if path is None:
        raise ValueError(f"选定的 LoRA 文件不存在:{name}")
    return path


def test_command(config: TrainingConfig, model: Path, output: Path, spec: dict) -> list[str]:
    loras = [{"path": str(_test_lora_path(config, item)), "strength": item["strength"]} for item in spec["loras"]]
    return _write_preview_config(config, model, output, spec, loras)



GRID_MAX_COLUMNS = 16  # 网格对比最多这么多列(checkpoint × 强度,不含底模)


def sample_columns(spec: dict) -> list[dict]:
    """样图任务除底模外的各列,按出图顺序。自动样图(没有 strengths)每个 checkpoint 一列、文件名不带强度;
    网格对比每个 checkpoint 按 strengths 顺序各一列,文件名带强度序号 `-s{k}`。"""
    strengths = spec.get("strengths")
    columns = []
    for name in spec["checkpoints"]:
        stem = name.removesuffix(".safetensors")
        if strengths is None:
            columns.append({"stem": stem, "checkpoint": name, "strength": 1.0})
        else:
            columns.extend({"stem": f"{stem}-s{k}", "checkpoint": name, "strength": value}
                           for k, value in enumerate(strengths))
    return columns


def sample_images(spec: dict) -> list[str]:
    """样图任务应产出的全部文件名:先各提示词的底模图,再逐列(checkpoint,网格对比再按强度)。"""
    stems = ["base", *(column["stem"] for column in sample_columns(spec))]
    return [f"{stem}-p{index}.png" for stem in stems for index in range(len(spec["prompts"]))]


def samples_command(config: TrainingConfig, model: Path, output: Path, spec: dict) -> list[str]:
    assert config.trainer is not None
    checkpoints = []
    for name in spec["checkpoints"]:
        path = config.data / "runs" / spec["source_run"] / name
        if not ARTIFACT.fullmatch(name) or not path.is_file() or path.is_symlink():
            raise ValueError("选定的 checkpoint 不存在")
        checkpoints.append(str(path))
    config_file = output / "samples.json"
    config_file.write_text(json.dumps({
        **{key: spec[key] for key in ("prompts", "seed", "size", "steps")},
        "checkpoints": checkpoints, "edit_images": _edit_image_paths(config, spec), "output": str(output),
        **({"strengths": spec["strengths"]} if "strengths" in spec else {}),
        "processor": str(model / "processor"), "weights": weight_paths(model),
    }, ensure_ascii=False), encoding="utf-8")
    return [str(config.trainer / ".venv/bin/python"), str(SAMPLE_SHEET_SCRIPT), str(config_file)]


def with_trigger(caption: str, trigger: str | None) -> str:
    """训练描述加触发词前缀:已含该词(大小写敏感的子串)不变,空描述就是触发词本身。"""
    if not trigger or trigger in caption:
        return caption
    return f"{trigger}, {caption}" if caption else trigger


def metadata_rows(spec: dict) -> list[dict]:
    """训练用 metadata.json 的行。没有 mode 键的快照是普通图片 run,行格式与一期逐字节一致。
    触发词只改这里的 prompt,快照里的描述不变。"""
    trigger = spec.get("trigger")
    if spec.get("mode") == "edit":
        return [{"image": sample["file"], "edit_image": sample["edit_files"],
                 "prompt": with_trigger(sample["caption"], trigger)} for sample in spec["samples"]]
    return [{"image": sample["file"], "prompt": with_trigger(sample["caption"], trigger)} for sample in spec["samples"]]


def total_steps(spec: dict) -> int:
    """训练器每个 dataloader 迭代算一步,梯度累积不减少步数。"""
    return len(spec["samples"]) * spec["repeat"] * spec["epochs"]


def live_samples_enabled(spec: dict) -> bool:
    """训练中样图:训练进程在每次保存 checkpoint 后出图。旧 spec 与 when=after 都是训练完成后另排样图任务。"""
    return (spec.get("auto_samples") or {}).get("when") == "during"


LIVE_SAMPLES_MAX_CHECKPOINTS = 30  # 训练中样图最多出这么多列 checkpoint(不含底模)


def live_checkpoint_count(spec: dict) -> int:
    """训练器将保存的 checkpoint 个数,按算术求,不列名字(步数可能极大)。"""
    every = spec.get("save_steps") or 0
    if not every:
        return spec["epochs"]
    total = total_steps(spec)
    return total // every + (1 if total % every else 0)


def live_sample_has_base(spec: dict) -> bool:
    """续训的模型在训练开始时已载入原 checkpoint:那时出的图不是底模,不出 base 列。"""
    return not spec.get("resume")


def live_sample_stems(spec: dict) -> list[str]:
    """训练中样图的各列:底模(续训没有)+ 训练器将保存的每个 checkpoint(名字按训练器规则由步数推出)。
    设了 save_steps 只写 step-N,末尾不整除时补一个 step-<总步数>;否则每轮一个 epoch-<i>(从 0 起)。
    调用方先用 live_checkpoint_count 确认个数在上限内:这里会逐个列出。"""
    every = spec.get("save_steps") or 0
    if every:
        total = total_steps(spec)
        steps = list(range(every, total + 1, every))
        if total % every:
            steps.append(total)
        names = [f"step-{step}" for step in steps]
    else:
        names = [f"epoch-{index}" for index in range(spec["epochs"])]
    return [*(["base"] if live_sample_has_base(spec) else []), *names]


def live_sample_images(spec: dict) -> list[str]:
    """该训练应有的全部训练中样图文件名;命名同样图任务:<列>-p<提示词序号>.png。"""
    prompts = spec["auto_samples"]["prompts"]
    return [f"{stem}-p{index}.png" for stem in live_sample_stems(spec) for index in range(len(prompts))]


def _live_edit_images(dataset: Path, spec: dict) -> list[str]:
    """编辑训练的样图输入:训练快照里所选组的输入图(数据集目录内的绝对路径)。"""
    group = spec["auto_samples"].get("group")
    if group is None:
        return []
    sample = next((item for item in spec["samples"] if item["group"] == group), None)
    if sample is None:
        raise ValueError("样本组不在该训练任务的快照里")
    root = dataset.resolve()
    paths = []
    for name in sample["edit_files"]:
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("样图输入图不存在")
        paths.append(str(path))
    return paths


def training_command(config: TrainingConfig, model: Path, dataset: Path, directory: Path, spec: dict) -> list[str]:
    assert config.trainer is not None
    python, script = str(config.trainer / ".venv/bin/python"), str(config.trainer / TRAINER_SCRIPT)
    arguments = _trainer_arguments(config, model, dataset, directory, spec)
    if not live_samples_enabled(spec):
        return [python, script, *arguments]
    auto = spec["auto_samples"]
    live = directory / "live_samples.json"
    live.write_text(json.dumps({
        **{key: auto[key] for key in ("prompts", "seed", "size", "steps")},
        "edit_images": _live_edit_images(dataset, spec), "output": str(directory),
        "base": live_sample_has_base(spec),
    }, ensure_ascii=False), encoding="utf-8")
    return [python, str(ENTRY_SCRIPT), str(live), script, *arguments]


def _trainer_arguments(config: TrainingConfig, model: Path, dataset: Path, directory: Path, spec: dict) -> list[str]:
    edit = spec.get("mode") == "edit"
    return [
        "--dataset_base_path", str(dataset), "--dataset_metadata_path", str(directory / "metadata.json"),
        "--data_file_keys", "image,edit_image" if edit else "image", "--model_paths", json.dumps(weight_paths(model)),
        "--processor_path", str(model / "processor"), "--output_path", str(directory),
        *(["--height", str(spec["height"]), "--width", str(spec["width"])]
          if spec.get("height") and spec.get("width") else ["--max_pixels", str(spec["max_pixels"])]),
        "--dataset_repeat", str(spec["repeat"]),
        "--num_epochs", str(spec["epochs"]), "--learning_rate", str(spec["learning_rate"]),
        "--lora_rank", str(spec["rank"]), "--remove_prefix_in_ckpt", "pipe.dit.",
        "--lora_base_model", "dit", "--lora_target_modules", "",
        "--use_gradient_checkpointing", "--enable_csv_log",
        *(["--save_steps", str(spec["save_steps"])] if spec["save_steps"] else []),
        *(["--extra_inputs", "edit_image"] if edit else []),
        *(["--min_pixels", str(spec["min_pixels"])] if spec.get("min_pixels") else []),
        *(["--gradient_accumulation_steps", str(spec["gradient_accumulation_steps"])]
          if spec.get("gradient_accumulation_steps", 1) != 1 else []),
        *(["--warm_up_steps", str(spec["warm_up_steps"])] if spec.get("warm_up_steps", 5) != 5 else []),
        *(["--weight_decay", str(spec["weight_decay"])] if spec.get("weight_decay", 0.01) != 0.01 else []),
        *(["--use_gradient_checkpointing_offload"] if spec.get("gradient_checkpointing_offload") else []),
        *(["--enable_model_cpu_offload"] if spec.get("model_cpu_offload") else []),
        *(["--customized_optimizer", OPTIMIZERS[spec["optimizer"]]]
          if spec.get("optimizer", "adamw") != "adamw" else []),
        *(["--dataset_num_workers", str(spec["dataset_num_workers"])] if spec.get("dataset_num_workers") else []),
        *(["--lora_checkpoint", str(config.data / "runs" / spec["resume"]["run"] / spec["resume"]["checkpoint"])]
          if spec.get("resume") else []),
    ]


def artifact_order(name: str) -> tuple[bool, int]:
    """step-* 在前、epoch-* 在后,各自按数字升序;字典序会把 step-1000 排到 step-500 前面。"""
    return name.startswith("epoch"), int(re.search(r"[0-9]+", name)[0])


def prune_checkpoints(directory: Path, keep: int) -> list[str]:
    """只留按 artifact_order 排序的最后 keep 个 checkpoint(必含最终权重),删掉其余并返回被删的文件名。
    只碰匹配 ARTIFACT 的常规文件(不跟随符号链接);删不掉的只记日志。"""
    try:
        found = sorted((path.name for path in directory.iterdir()
                        if ARTIFACT.fullmatch(path.name) and path.is_file() and not path.is_symlink()),
                       key=artifact_order)
    except OSError:
        logger.exception("Failed to list checkpoints in %s", directory)
        return []
    removed = []
    for name in found[:max(0, len(found) - keep)]:
        try:
            (directory / name).unlink()
        except OSError:
            logger.exception("Failed to delete checkpoint %s", directory / name)
            continue
        removed.append(name)
    return removed


def pick_checkpoints(artifacts: list[str], limit: int = 8) -> list[str]:
    """从已排序的 checkpoint 里等距取至多 limit 个,必含首尾。"""
    count = len(artifacts)
    if count <= limit:
        return list(artifacts)
    indexes = dict.fromkeys(round(i * (count - 1) / (limit - 1)) for i in range(limit))
    return [artifacts[index] for index in indexes]


def run_metrics(directory: Path) -> dict:
    points = deque(maxlen=200)
    loss_file = directory / "loss.csv"
    if loss_file.is_file():
        with loss_file.open("rb") as stream:
            header = stream.readline().decode(errors="replace")
            start = max(stream.tell(), loss_file.stat().st_size - 32_000)
            if start > stream.tell():
                stream.seek(start)
                stream.readline()
            tail = stream.read(32_000).decode(errors="replace")
            for row in csv.DictReader([header, *tail.splitlines()]):
                try:
                    value = float(row["value"])
                    if row["key"] == "loss" and math.isfinite(value):
                        points.append({"step": int(row["step"]), "loss": value})
                except (KeyError, TypeError, ValueError):
                    continue
    log_file = directory / "train.log"
    log = ""
    if log_file.is_file():
        with log_file.open("rb") as stream:
            stream.seek(max(0, log_file.stat().st_size - 24_000))
            log = stream.read(24_000).decode(errors="replace").replace("\r", "\n")
    artifacts = sorted((path.name for path in directory.glob("*.safetensors")
                        if ARTIFACT.fullmatch(path.name) and path.is_file() and not path.is_symlink()),
                       key=artifact_order)
    return {"step": points[-1]["step"] if points else 0, "loss": list(points), "log": log, "artifacts": artifacts}


async def _stop(process: asyncio.subprocess.Process) -> None:
    if process.returncode is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        await asyncio.wait_for(process.wait(), timeout=10)
    except TimeoutError:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        await process.wait()


async def _update(run_id: str, values: dict, statuses: tuple[str, ...], *, add: TrainingRun | None = None) -> bool:
    """按状态守卫写一行;给了 add 时它与这次更新同一事务提交,更新没落地就不插入。"""
    async with get_session_factory()() as session:
        result = await session.execute(update(TrainingRun).where(
            TrainingRun.id == run_id, TrainingRun.status.in_(statuses),
        ).values(**values).returning(TrainingRun.id))
        updated = result.scalar_one_or_none() is not None
        if updated and add is not None:
            session.add(add)
        await session.commit()
        return updated


SAMPLES_NOT_QUEUED = "训练已完成;自动样图未能入队:"


async def _build_samples_run(config: TrainingConfig, run: TrainingRun) -> TrainingRun:
    """训练成功后的自动样图任务(尚未写库);沿用训练任务记下的 GPU 与模型路径。"""
    check = await preflight(config)
    if not check["can_queue"]:
        raise ValueError("当前模型、训练环境、磁盘或专用 GPU 未就绪")
    auto = run.spec["auto_samples"]
    edit_images = []
    if auto.get("group") is not None:
        # 只认训练快照里的组,与手动预览一致;执行时 samples_command 再校验一次文件
        sample = next((item for item in run.spec["samples"] if item["group"] == auto["group"]), None)
        if sample is None:
            raise ValueError("样本组不在该训练任务的快照里")
        edit_images = [f"datasets/{run.dataset_id}/{name}" for name in sample["edit_files"]]
    artifacts = run_metrics(config.data / "runs" / run.id)["artifacts"]
    return TrainingRun(id=uuid4().hex, dataset_id=run.dataset_id, name=f"{run.name[:105]} · 自动样图",
                       status="queued", spec={
        "kind": "samples", "source_run": run.id, "checkpoints": pick_checkpoints(artifacts),
        **{key: auto[key] for key in ("prompts", "seed", "size", "steps")},
        "edit_images": edit_images, "gpu": run.spec["gpu"], "model_path": run.spec["model_path"],
        "recipe_revision": TRAINER_REVISION,
    })


async def _prepare_samples(config: TrainingConfig, run: TrainingRun) -> tuple[TrainingRun | None, str | None]:
    """准备失败只变成训练任务的 error,status 仍是 completed;返回 (样图任务, error)。"""
    try:
        return await _build_samples_run(config, run), None
    except Exception as exc:
        logger.exception("Failed to prepare automatic samples for training run %s", run.id)
        return None, f"{SAMPLES_NOT_QUEUED}{str(exc) or type(exc).__name__}"


def script_failure(log: Path) -> str | None:
    """预览 / 测试 / 样图脚本用 ValueError 报可读原因(第几个 LoRA、哪个参数不匹配);取日志里最后一条。"""
    try:
        with log.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            handle.seek(max(0, handle.tell() - 8192))
            tail = handle.read().decode("utf-8", errors="replace")
    except OSError:
        return None
    reasons = [line[len("ValueError: "):].strip() for line in tail.splitlines() if line.startswith("ValueError: ")]
    return reasons[-1][:500] if reasons else None


async def _execute(config: TrainingConfig, run: TrainingRun, lease: int) -> None:
    status, error = "failed", None
    samples = None
    process = None
    kind = run.spec.get("kind", "training")
    try:
        check = await preflight(config)
        if not check["can_queue"] or check["gpu"]["uuid"] != run.spec["gpu"] or check["model_path"] != run.spec["model_path"]:
            raise ValueError("训练环境或模型路径已变化。请检查模型、磁盘、环境和独立 GPU 后重试。")
        if check["gpu_busy"] and await training_gpu.ask_comfy_to_free(run.spec["gpu"]):
            check = await preflight(config)  # ComfyUI 闲着占卡:请它释放后再量一次
        if check["gpu_busy"]:
            await _update(run.id, {"status": "queued", "started_at": None}, ("preparing",))
            return
        output = config.data / "runs" / run.id
        output.mkdir(parents=True, exist_ok=False)
        model = Path(check["model_path"])
        if kind == "preview":
            command = preview_command(config, model, output, run.spec)
        elif kind == "test":
            command = test_command(config, model, output, run.spec)
        elif kind == "samples":
            command = samples_command(config, model, output, run.spec)
        else:
            metadata = metadata_rows(run.spec)
            (output / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")
            resume = run.spec.get("resume")
            if resume:
                source = config.data / "runs" / resume["run"] / resume["checkpoint"]
                if not source.is_file() or source.is_symlink():
                    raise ValueError("续训所用的 checkpoint 已不存在")
            dataset = config.data / "datasets" / run.dataset_id  # 只有训练任务属于数据集
            command = training_command(config, model, dataset, output, run.spec)
        if not await _update(run.id, {"status": "running"}, ("preparing",)):
            return
        with (output / "train.log").open("wb") as log:
            process = await asyncio.create_subprocess_exec(
                *command,
                cwd=config.trainer, env=trainer_env(run.spec["gpu"]),
                stdout=log, stderr=asyncio.subprocess.STDOUT, start_new_session=True, pass_fds=(lease,),
            )
        while process.returncode is None:
            await asyncio.sleep(1)
            async with get_session_factory()() as session:
                state = await session.scalar(select(TrainingRun.status).where(TrainingRun.id == run.id))
            if state == "cancelling":
                await _stop(process)
                return
        if process.returncode != 0:
            reason = script_failure(output / "train.log") if kind in ("preview", "test", "samples") else None
            raise ValueError(reason or f"训练器退出，状态码 {process.returncode}。请查看日志。")
        if kind in ("preview", "test"):
            if not all((output / name).is_file() for name in ("base.png", "lora.png")):
                raise ValueError("训练器未生成完整的对比样图")
        elif kind == "samples":
            if not all((output / name).is_file() for name in sample_images(run.spec)):
                raise ValueError("训练器未生成完整的样图")
        elif not run_metrics(output)["artifacts"]:
            raise ValueError("训练器未产出 checkpoint。请查看日志。")
        if kind == "training" and run.spec.get("keep_checkpoints"):
            # 在准备自动样图之前裁剪:样图任务只引用留下来的 checkpoint;裁剪出错不影响训练结果
            try:
                removed = prune_checkpoints(output, run.spec["keep_checkpoints"])
                if removed:
                    logger.info("Training run %s pruned checkpoints: %s", run.id, ", ".join(removed))
            except Exception:
                logger.exception("Failed to prune checkpoints of training run %s", run.id)
        status = "completed"
        if kind == "training" and run.spec.get("auto_samples") and not live_samples_enabled(run.spec):
            # 训练中样图模式已在训练进程里出过图,不再排样图任务。
            # 样图任务在写 completed 之前备好,与 completed 同一事务落库:不会出现「已完成但样图还没排」的间隙
            samples, error = await _prepare_samples(config, run)
    except asyncio.CancelledError:
        if process is not None:
            await _stop(process)
        if status == "completed":
            # 训练本身已成功,只是样图还没备好就停了:记 completed 并写明原因
            error = f"{SAMPLES_NOT_QUEUED}后端已停止"
        else:
            status, error = "interrupted", "训练进程已停止。可以用同一数据快照重新提交。"
        raise
    except (OSError, ValueError) as exc:
        error = str(exc)
    finally:
        if process is not None and process.returncode is None:
            await _stop(process)
        # 只在任务仍是 preparing/running 时落库;途中被取消的走下一行记 cancelled,样图行随之不插入
        if not await _update(run.id, {"status": status, "error": error, "finished_at": now()}, ("preparing", "running"),
                             add=samples):
            await _update(run.id, {"status": "cancelled", "finished_at": now()}, ("cancelling",))


def queue_key():
    """排队顺序的排序键:queue_order,没有就用 created_at 的 epoch 秒(与 _enqueue 写的 time.time() 同一刻度)。"""
    return func.coalesce(TrainingRun.queue_order, func.extract("epoch", TrainingRun.created_at))


def _pause_file(config: TrainingConfig) -> Path:
    return config.data / ".queue-paused"


def queue_paused(config: TrainingConfig) -> bool:
    """队列暂停:正在跑的任务照常跑完,排队的不再开始。存成数据目录里的一个文件,重启后保持。"""
    return _pause_file(config).is_file()


def set_queue_paused(config: TrainingConfig, paused: bool) -> None:
    if paused:
        config.data.mkdir(mode=0o700, parents=True, exist_ok=True)
        _pause_file(config).touch()
    else:
        _pause_file(config).unlink(missing_ok=True)


async def training_worker(config: TrainingConfig) -> None:
    config.data.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (config.data / ".worker").open("a") as lock:
        acquired = False
        while True:
            try:
                if not acquired:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    acquired = True
                async with get_session_factory()() as session:
                    await session.execute(update(TrainingRun).where(TrainingRun.status.in_(ACTIVE)).values(
                        status="interrupted", error="训练进程已停止。可以用同一数据快照重新提交。", finished_at=now(),
                    ))
                    run = None if queue_paused(config) else await session.scalar(
                        select(TrainingRun).where(TrainingRun.status == "queued")
                        .order_by(queue_key(), TrainingRun.created_at).limit(1).with_for_update())
                    if run is not None:
                        run.status, run.started_at = "preparing", now()
                    await session.commit()
                if run is not None:
                    await _execute(config, run, lock.fileno())
            except BlockingIOError:
                pass
            except Exception:
                logger.exception("Training worker failed")
            await asyncio.sleep(2)
