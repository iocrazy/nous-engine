from __future__ import annotations

import hashlib
import json
import os
import time
import shutil
from tempfile import NamedTemporaryFile
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

import httpx
from anyio import to_thread
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.deps_admin import require_admin
from src.api.routes.training_datasets import MAX_IMAGE_BYTES, Named, _dataset, _inspect_image
from src.models.database import get_async_session
from src.models.training import TrainingDownload, TrainingRun
from src.services import training_datasets as ds
from src.services import training_models as models
from src.services import training_studio as studio
from src.services.comfy.client import ComfyError
from src.services.comfy.lora_options import lora_files

router = APIRouter(prefix="/api/v1/training", dependencies=[Depends(require_admin)])


class AutoSamples(BaseModel):
    prompts: list[Annotated[str, Field(min_length=1, max_length=2000, pattern=r"\S")]] = Field(
        min_length=1, max_length=4)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    size: Literal[512, 768, 1024] = 768
    steps: int = Field(default=25, ge=5, le=50)
    group: str | None = Field(default=None, min_length=1, max_length=255)  # 编辑数据集:快照里的组
    when: Literal["during", "after"] = "after"  # during:训练进程每保存一个 checkpoint 就出图


class RunInput(Named):
    dataset_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    sample_ids: list[str] | None = Field(default=None, min_length=1, max_length=2000)  # 普通数据集
    group_keys: list[str] | None = Field(default=None, min_length=1, max_length=2000)  # 编辑数据集
    allow_blank: bool = False
    epochs: int = Field(default=3, ge=1, le=100)
    repeat: int = Field(default=1, ge=1, le=100)
    rank: int = Field(default=32, ge=1, le=128)
    learning_rate: float = Field(default=0.0001, gt=0, le=0.01)
    max_pixels: int = Field(default=1048576, ge=65536, le=4194304)
    save_steps: int = Field(default=0, ge=0, le=10000)
    gradient_accumulation_steps: int = Field(default=1, ge=1, le=16)
    height: int | None = Field(default=None, ge=256, le=2048)
    width: int | None = Field(default=None, ge=256, le=2048)
    min_pixels: int | None = Field(default=None, ge=65536)
    warm_up_steps: int = Field(default=5, ge=0, le=1000)
    weight_decay: float = Field(default=0.01, ge=0, le=0.1)
    gradient_checkpointing_offload: bool = False
    model_cpu_offload: bool = False
    optimizer: Literal["adamw", "adam", "sgd"] = "adamw"
    dataset_num_workers: int = Field(default=0, ge=0, le=8)
    trigger: str | None = None  # 规则在路由里校验(显式 422);只改 metadata.json 的描述,不进命令行
    keep_checkpoints: int | None = Field(default=None, ge=1, le=100)  # 训练成功后只留最近 N 个 checkpoint
    resume_run: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    resume_checkpoint: str | None = Field(default=None, pattern=r"^(?:step|epoch)-[0-9]+\.safetensors$")
    auto_samples: AutoSamples | None = None  # 自动生成「checkpoint × 提示词」样图(训练中或训练完成后)


def _check_resolution(body: RunInput) -> None:
    if (body.height is None) != (body.width is None):
        raise HTTPException(422, "固定分辨率需要同时填写宽和高")
    if body.height is not None and (body.height % 32 or body.width % 32):
        raise HTTPException(422, "固定分辨率的宽和高必须是 32 的倍数")
    if body.min_pixels is not None:
        if body.height is not None:
            raise HTTPException(422, "固定分辨率时不能设置最小像素数")
        if body.min_pixels > body.max_pixels:
            raise HTTPException(422, "最小像素数不能大于最大像素数")


TRIGGER_MAX = 100


def _clean_trigger(value: str | None) -> str | None:
    if value is None:
        return None
    trigger = value.strip()
    if not trigger:
        raise HTTPException(422, "触发词不能为空")
    if len(trigger) > TRIGGER_MAX:
        raise HTTPException(422, f"触发词最多 {TRIGGER_MAX} 个字符")
    if any(ord(char) < 32 or ord(char) == 127 for char in trigger):  # 换行、制表、NUL 等控制字符
        raise HTTPException(422, "触发词不能包含换行或控制字符")
    return trigger


def _unprocessable(message: str, code: str) -> JSONResponse:
    # 全局 HTTPException 处理器会把 detail 改写成信封;续训的 422 要让 detail 保持原句。
    return JSONResponse(status_code=422, content={
        "detail": message, "error": {"message": message, "type": "invalid_request_error", "code": code},
    })


async def _resume_spec(session: AsyncSession, body: RunInput, mode: str) -> dict | JSONResponse | None:
    if (body.resume_run is None) != (body.resume_checkpoint is None):
        raise HTTPException(422, "续训需要同时选择原任务和 checkpoint")
    if body.resume_run is None:
        return None
    source = await session.get(TrainingRun, body.resume_run)  # 普通读,不加锁:不引入新的锁序
    if source is None:
        raise HTTPException(404, "续训的原任务不存在")
    if source.status != "completed" or source.spec.get("kind", "training") != "training":
        return _unprocessable("只能从已完成的训练继续", "resume_source_unfinished")
    if source.spec.get("mode", "image") != mode:
        return _unprocessable("模式不一致:续训的原任务与当前数据集模式不同", "resume_mode_mismatch")
    if source.spec.get("rank") != body.rank:
        return _unprocessable(f"Rank 必须与原任务相同(原任务为 {source.spec.get('rank')})", "resume_rank_mismatch")
    path = studio.settings().data / "runs" / body.resume_run / body.resume_checkpoint
    if not path.is_file() or path.is_symlink():
        raise HTTPException(404, "Checkpoint 不存在")
    return {"run": body.resume_run, "checkpoint": body.resume_checkpoint}


class PreviewInput(BaseModel):
    checkpoint: str = Field(pattern=r"^(?:step|epoch)-[0-9]+\.safetensors$")
    prompt: str = Field(min_length=1, max_length=2000, pattern=r"\S")
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    size: Literal[512, 768, 1024] = 768
    steps: int = Field(default=25, ge=5, le=50)
    group: str | None = Field(default=None, min_length=1, max_length=255)  # 编辑任务:快照里的组
    inputs_token: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")  # 编辑任务:上传的输入图
    strength: float = Field(default=1.0, ge=0, le=2)


class GridInput(BaseModel):
    """网格对比:一次任务出 底模 + checkpoint × 强度 × 提示词。"""
    checkpoints: list[Annotated[str, Field(pattern=r"^(?:step|epoch)-[0-9]+\.safetensors$")]] = Field(
        min_length=1, max_length=8)
    strengths: list[Annotated[float, Field(ge=0, le=2)]] = Field(default=[1.0], min_length=1, max_length=5)
    prompts: list[Annotated[str, Field(min_length=1, max_length=2000, pattern=r"\S")]] = Field(
        min_length=1, max_length=4)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    size: Literal[512, 768, 1024] = 768
    steps: int = Field(default=25, ge=5, le=50)
    group: str | None = Field(default=None, min_length=1, max_length=255)  # 编辑任务:快照里的组
    inputs_token: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")  # 编辑任务:上传的输入图


class TestLora(BaseModel):
    """测试器的一个 LoRA:要么某次训练的 checkpoint(run + checkpoint),要么 LoRA 库文件(file)。"""
    run: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    checkpoint: str | None = Field(default=None, pattern=r"^(?:step|epoch)-[0-9]+\.safetensors$")
    file: str | None = Field(default=None, min_length=1, max_length=300)  # 名字规则在路由里校验(422)
    strength: float = Field(default=1.0, ge=0, le=2)  # 0 = 对照


class TestInput(Named):
    loras: list[TestLora] = Field(min_length=1, max_length=3)
    prompt: str = Field(min_length=1, max_length=2000, pattern=r"\S")
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    size: Literal[512, 768, 1024] = 768
    steps: int = Field(default=25, ge=5, le=50)
    inputs_token: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    inputs_run: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")  # 上传输入图时所属的编辑训练任务


class PublishInput(BaseModel):
    filename: str = Field(min_length=1, max_length=100, pattern=r"^[\w-]+$")


async def _run(session: AsyncSession, run_id: str, *, lock: bool = False) -> TrainingRun:
    value = await session.get(TrainingRun, run_id, with_for_update=lock)
    if value is None:
        raise HTTPException(404, "训练任务不存在")
    return value


def _total_steps(spec: dict) -> int:
    kind = spec.get("kind", "training")
    if kind in ("preview", "test"):
        return 2
    if kind == "samples":
        return len(spec["prompts"]) * (len(studio.sample_columns(spec)) + 1)
    return studio.total_steps(spec)


def _live_samples(run: TrainingRun) -> dict | None:
    """训练中样图的网格:各提示词、应有的各列、已写好的图(present,只认应有的文件名,正在写的 .半张 不算;
    按网格顺序)与其张数。前端只按 present 判断格子,不靠请求失败去猜缺口。"""
    if not studio.live_samples_enabled(run.spec):
        return None
    if studio.live_checkpoint_count(run.spec) > studio.LIVE_SAMPLES_MAX_CHECKPOINTS:
        return None  # 提交时已拒;异常行不在列表视图里列出巨量名字
    expected = studio.live_sample_images(run.spec)  # 网格顺序
    try:  # 列表页每行都会走到这里:列一次目录,不逐个文件 stat
        with os.scandir(studio.settings().data / "runs" / run.id) as entries:
            found = {entry.name for entry in entries if entry.is_file(follow_symlinks=False)}
    except OSError:  # 还没开始(目录不存在)
        found = set()
    present = [name for name in expected if name in found]
    return {"prompts": run.spec["auto_samples"]["prompts"], "stems": studio.live_sample_stems(run.spec),
            "done": len(present), "present": present}


def _run_view(run: TrainingRun, samples_run: str | None = None) -> dict:
    kind = run.spec.get("kind", "training")
    extra = {}
    if kind == "training":
        extra.update(samples_run=samples_run, live_samples=_live_samples(run))
    elif kind == "samples":
        extra.update(prompts=run.spec["prompts"], checkpoints=run.spec["checkpoints"],
                     columns=studio.sample_columns(run.spec), grid=bool(run.spec.get("manual")))
    elif kind == "test":
        extra["loras"] = run.spec["loras"]
    return {
        "id": run.id, "dataset_id": run.dataset_id, "name": run.name, "status": run.status,
        "created_at": run.created_at, "started_at": run.started_at, "finished_at": run.finished_at,
        "error": run.error, "kind": kind, "notes": run.notes,
        "total_steps": _total_steps(run.spec),
        "source_run": run.spec.get("source_run"),
        "resume": run.spec.get("resume"), "rank": run.spec.get("rank"),
        "optimizer": run.spec.get("optimizer", "adamw") if kind == "training" else None,
        "trigger": run.spec.get("trigger"), "keep_checkpoints": run.spec.get("keep_checkpoints"),
        "checkpoint": run.spec.get("checkpoint"), "prompt": run.spec.get("prompt"), "seed": run.spec.get("seed"),
        "published": run.spec.get("published"),
        "mode": run.spec.get("mode", "image"),
        "groups": [sample["group"] for sample in run.spec["samples"]]
        if run.spec.get("mode") == "edit" and kind == "training" else [],
        **extra,
    }


async def _samples_runs(session: AsyncSession, run_ids: list[str]) -> dict[str, str]:
    """训练任务 id → 它最新的自动样图任务 id(不含手动发起的网格对比);一次查询取全。"""
    if not run_ids:
        return {}
    source = TrainingRun.spec["source_run"].as_string()
    rows = await session.execute(select(source, TrainingRun.id).where(
        TrainingRun.spec["kind"].as_string() == "samples", source.in_(run_ids),
        TrainingRun.spec["manual"].as_boolean().is_(None),  # 网格对比不是自动样图
    ).order_by(TrainingRun.created_at))
    return {source_run: run_id for source_run, run_id in rows}  # 按时间升序,后写的覆盖 → 最新一条


@router.get("/preflight")
async def get_preflight():
    return await studio.preflight(studio.settings(), probe_trainer=True)


class ModelDownloadInput(BaseModel):
    source: Literal["modelscope", "huggingface"]


def _download_view(job: TrainingDownload | None, root: Path | None) -> dict:
    downloaded, available = models.download_progress(root)
    target = models.model_target(root) if root is not None else None
    return {
        "id": job.id if job else None, "state": job.state if job else None,
        "source": job.source if job else None, "error": job.error if job else None,
        "bytes": downloaded, "total_bytes": models.TOTAL_BYTES, "available_bytes": available,
        "target": str(target) if target else None,
    }


@router.get("/model-download")
async def read_model_download(session: AsyncSession = Depends(get_async_session)):
    job = await session.scalar(select(TrainingDownload).order_by(TrainingDownload.created_at.desc()).limit(1))
    return await to_thread.run_sync(_download_view, job, studio.settings().models)


@router.post("/model-download", status_code=202)
async def request_model_download(body: ModelDownloadInput, session: AsyncSession = Depends(get_async_session)):
    root = studio.settings().models
    if root is None:
        raise HTTPException(409, "请先配置训练模型根目录")
    await session.execute(select(func.pg_advisory_xact_lock(76115022)))
    current = await session.scalar(select(TrainingDownload).where(TrainingDownload.state.in_(models.LIVE)).limit(1))
    if current is not None:
        raise HTTPException(409, "已有模型下载任务")
    if models.model_components(root)[0]:
        raise HTTPException(409, "训练组件已就绪")
    view = await to_thread.run_sync(_download_view, None, root)
    if view["available_bytes"] is None or view["available_bytes"] < view["total_bytes"] - view["bytes"] + 1024 ** 3:
        raise HTTPException(409, "模型目录可用空间不足")
    job = TrainingDownload(id=uuid4().hex, source=body.source, state="queued")
    session.add(job)
    await session.commit()
    return {**view, "id": job.id, "source": job.source, "state": job.state}


@router.post("/model-download/{job_id}/cancel")
async def stop_model_download(job_id: str, session: AsyncSession = Depends(get_async_session)):
    job = await session.get(TrainingDownload, job_id, with_for_update=True)
    if job is None:
        raise HTTPException(404, "下载任务不存在")
    if job.state not in models.LIVE:
        raise HTTPException(409, "下载任务已结束")
    job.state = "cancelled" if job.state == "queued" else "cancelling"
    await session.commit()
    return await to_thread.run_sync(_download_view, job, studio.settings().models)


@router.get("/runs")
async def list_runs(session: AsyncSession = Depends(get_async_session)):
    rows = list(await session.scalars(select(TrainingRun).order_by(TrainingRun.created_at.desc()).limit(100)))
    samples = await _samples_runs(session, [row.id for row in rows if row.spec.get("kind", "training") == "training"])
    return [_run_view(row, samples.get(row.id)) for row in rows]


async def _environment() -> dict:
    """探测训练环境(会起子进程,最长数十秒):必须在持有任何数据库锁之前调用。"""
    environment = await studio.preflight(studio.settings(), probe_trainer=True)
    if not environment["can_queue"]:
        raise HTTPException(409, "当前模型、训练环境、磁盘或专用 GPU 未就绪")
    return environment


async def _enqueue(session: AsyncSession, dataset_id: str | None, name: str, spec: dict,
                   environment: dict | None = None) -> dict:
    """dataset_id 为 None:不属于数据集的任务(测试器)。"""
    environment = environment or await _environment()
    run = TrainingRun(id=uuid4().hex, dataset_id=dataset_id, name=name, status="queued", spec={
        **spec,
        **({} if spec.get("kind") in ("preview", "samples", "test") else {"trainer": studio.RECIPE["trainer"]}),
        "recipe_revision": studio.TRAINER_REVISION, "gpu": environment["gpu"]["uuid"],
        "model_path": environment["model_path"],
    }, queue_order=time.time())  # 排到队尾;与 studio.queue_key 的 epoch 秒同一刻度
    session.add(run)
    await session.commit()
    return _run_view(run)


class QueueOrder(BaseModel):
    ids: list[Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]] = Field(max_length=500)


async def _queue_view(session: AsyncSession) -> dict:
    ids = list(await session.scalars(select(TrainingRun.id).where(TrainingRun.status == "queued")
                                     .order_by(studio.queue_key(), TrainingRun.created_at)))
    return {"paused": studio.queue_paused(studio.settings()), "order": ids}


@router.get("/queue")
async def read_queue(session: AsyncSession = Depends(get_async_session)):
    """队列状态:是否暂停,以及排队中的任务 id(按将要开始的顺序)。"""
    return await _queue_view(session)


@router.post("/queue/pause")
async def pause_queue(session: AsyncSession = Depends(get_async_session)):
    """暂停:正在跑的任务照常跑完,排队的不再开始。"""
    studio.set_queue_paused(studio.settings(), True)
    return await _queue_view(session)


@router.post("/queue/resume")
async def resume_queue(session: AsyncSession = Depends(get_async_session)):
    studio.set_queue_paused(studio.settings(), False)
    return await _queue_view(session)


@router.put("/queue/order")
async def reorder_queue(body: QueueOrder, session: AsyncSession = Depends(get_async_session)):
    """给出全部排队中任务的新顺序。只在这些任务之间互换已有的排序值:之后新提交的任务仍排在它们后面。
    列表与当前排队的任务对不上(有任务刚开始、取消或新提交)→ 409,刷新后重排。"""
    key = studio.queue_key()
    rows = (await session.execute(select(TrainingRun, key).where(TrainingRun.status == "queued")
                                  .order_by(key, TrainingRun.created_at).with_for_update(of=TrainingRun))).all()
    if len(set(body.ids)) != len(body.ids) or set(body.ids) != {row.id for row, _ in rows}:
        raise HTTPException(409, "队列已变化，请刷新后重新排序")
    by_id = {row.id: row for row, _ in rows}
    values = [float(value) for _, value in rows]  # 已按顺序;并列值拉开,保证互换后顺序确定
    for index in range(1, len(values)):
        values[index] = max(values[index], values[index - 1] + 1e-3)
    for run_id, value in zip(body.ids, values):
        by_id[run_id].queue_order = value
    await session.commit()
    return await _queue_view(session)


def _image_snapshot(body: RunInput, rows: list) -> list[dict]:
    by_id = {row.id: row for row in rows}
    if len(set(body.sample_ids)) != len(body.sample_ids) or any(item not in by_id for item in body.sample_ids):
        raise HTTPException(422, "素材选择有重复或不属于当前数据集")
    samples = [ds.sample_view(by_id[item]) for item in body.sample_ids]
    if not body.allow_blank and any(not item["caption"] for item in samples):
        raise HTTPException(422, "请填写描述或明确允许空描述")
    return samples


def _check_auto_samples(body: RunInput, edit: bool) -> None:
    if body.auto_samples is None:
        return
    group = body.auto_samples.group
    if edit and (group is None or group not in (body.group_keys or [])):
        raise HTTPException(422, "编辑数据集的自动样图需要选择本次训练里的一个样本组")
    if not edit and group is not None:
        raise HTTPException(422, "普通数据集的自动样图不接受样本组")
    if body.auto_samples.when == "during" and body.model_cpu_offload:  # 卸载时 pipeline 不在显存里
        raise HTTPException(422, "模型 CPU 卸载时不能在训练中出样图,请改为训练完成后")


def _edit_snapshot(body: RunInput, rows: list, slot_count: int) -> list[dict] | JSONResponse:
    if len(set(body.group_keys)) != len(body.group_keys):
        raise HTTPException(422, "样本组选择有重复")
    samples, rejected = ds.edit_snapshot([ds.sample_view(row) for row in rows], slot_count, body.group_keys,
                                         allow_blank=body.allow_blank)
    if rejected:
        # 全局 HTTPException 处理器会把 detail 压成一句话;这里要保留逐组的问题清单,
        # 同时带上标准 error 信封(同上传查重的 409)。
        message = "有样本组不能训练"
        return JSONResponse(status_code=422, content={
            "detail": {"message": message, "groups": rejected},
            "error": {"message": message, "type": "invalid_request_error", "code": "untrainable_groups"},
        })
    return samples


@router.post("/runs", status_code=202)
async def create_run(body: RunInput, session: AsyncSession = Depends(get_async_session)):
    _check_resolution(body)
    trigger = _clean_trigger(body.trigger)
    found = await _dataset(session, body.dataset_id)  # 先 404(普通读,不持锁);模式建后不可改
    edit = found.mode == "edit"
    if edit and (body.group_keys is None or body.sample_ids is not None):
        raise HTTPException(422, "编辑数据集请按样本组(group_keys)提交训练")
    if not edit and (body.sample_ids is None or body.group_keys is not None):
        raise HTTPException(422, "普通数据集请按素材(sample_ids)提交训练")
    _check_auto_samples(body, edit)
    environment = await _environment()  # 探测在任何锁之前
    # 锁序:数据集行 → 素材行(与上传、批量接口一致)。数据集行锁把提交训练与批量删除串行化:
    # 删除在锁内检查引用,所以要么看到这个 run 而保留文件,要么先删完、我们这里找不到 id / 组而 422。
    data = await _dataset(session, body.dataset_id, lock=True)
    rows = await ds.load_samples(session, data.id)
    spec = body.model_dump(exclude={
        "name", "dataset_id", "sample_ids", "group_keys", "allow_blank", "resume_run", "resume_checkpoint",
        "auto_samples",
    })
    spec["trigger"] = trigger
    if body.auto_samples is not None:
        spec["auto_samples"] = body.auto_samples.model_dump(exclude_none=True)
    resume = await _resume_spec(session, body, "edit" if edit else "image")
    if isinstance(resume, JSONResponse):
        await session.rollback()  # 释放数据集行锁
        return resume
    if resume:
        spec["resume"] = resume
    if edit:
        samples = _edit_snapshot(body, rows, len(data.slots or []))
        if isinstance(samples, JSONResponse):
            await session.rollback()  # 释放数据集行锁
            return samples
        spec["mode"] = "edit"
    else:
        samples = _image_snapshot(body, rows)
    if body.auto_samples is not None and body.auto_samples.when == "during" and studio.live_checkpoint_count(
            {**spec, "samples": samples}) > studio.LIVE_SAMPLES_MAX_CHECKPOINTS:
        raise HTTPException(422, f"训练中出样图最多支持 {studio.LIVE_SAMPLES_MAX_CHECKPOINTS} 个 checkpoint,"
                                 "请调大保存间隔或改为训练完成后")
    return await _enqueue(session, data.id, body.name.strip(), {**spec, "samples": samples}, environment)


@router.get("/runs/{run_id}")
async def get_run(run_id: str, session: AsyncSession = Depends(get_async_session)):
    run = await _run(session, run_id)
    metrics = await to_thread.run_sync(studio.run_metrics, studio.settings().data / "runs" / run_id)
    kind = run.spec.get("kind", "training")
    directory = studio.settings().data / "runs" / run_id
    if run.status == "completed":
        metrics["step"] = _total_steps(run.spec)
    if kind in ("preview", "test") and run.status == "running":
        metrics["step"] = int((directory / "base.png").is_file())
    if kind == "samples" and run.status != "completed":
        # 运行中与中途停下的样图任务都按已出的图计数:界面只请求序号小于 step 的格子
        metrics["step"] = await to_thread.run_sync(_count_samples, directory)
    if run.status in studio.ACTIVE:
        metrics["artifacts"] = []
    samples = (await _samples_runs(session, [run.id])).get(run.id) if kind == "training" else None
    return {**_run_view(run, samples), **metrics}


NOTES_MAX = 4000


class NotesInput(BaseModel):
    notes: str  # 长度在路由里校验:超长要显式 422,pydantic 的 max_length 会被全局处理器变成 400


@router.patch("/runs/{run_id}")
async def update_run_notes(run_id: str, body: NotesInput, session: AsyncSession = Depends(get_async_session)):
    if len(body.notes) > NOTES_MAX:
        raise HTTPException(422, f"备注最多 {NOTES_MAX} 个字符")
    if "\x00" in body.notes:  # PostgreSQL 的 text 存不了 NUL,不拦会是 500
        raise HTTPException(422, "备注不能包含 NUL 字符")
    run = await _run(session, run_id)
    run.notes = body.notes or None  # 原样保存:不裁剪空白,换行、引号、反斜杠往返一致
    await session.commit()
    kind = run.spec.get("kind", "training")
    samples = (await _samples_runs(session, [run.id])).get(run.id) if kind == "training" else None
    return _run_view(run, samples)


def _training_args(directory: Path) -> dict | None:
    path = directory / "training_args.json"
    try:
        if directory.is_symlink() or path.is_symlink() or not path.is_file():
            return None
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


@router.get("/runs/{run_id}/config")
async def get_run_config(run_id: str, session: AsyncSession = Depends(get_async_session)):
    run = await _run(session, run_id)
    spec = dict(run.spec)
    if "samples" in spec:
        spec["samples"] = {"count": len(spec["samples"])}
    arguments = await to_thread.run_sync(_training_args, studio.settings().data / "runs" / run.id)
    return {"spec": spec, "arguments": arguments}


@router.get("/hardware")
async def get_hardware():
    return await studio.hardware(studio.settings())


def _count_samples(directory: Path) -> int:
    try:
        return sum(1 for path in directory.iterdir() if studio.SAMPLE_IMAGE.fullmatch(path.name))
    except OSError:
        return 0


@router.post("/runs/{run_id}/cancel")
async def cancel_run(run_id: str, session: AsyncSession = Depends(get_async_session)):
    run = await _run(session, run_id, lock=True)
    if run.status == "queued":
        run.status, run.finished_at = "cancelled", studio.now()
    elif run.status in ("preparing", "running"):
        run.status = "cancelling"
    elif run.status != "cancelling":
        raise HTTPException(409, "训练已结束")
    await session.commit()
    return _run_view(run)


@router.post("/runs/{run_id}/retry", status_code=202)
async def retry_run(run_id: str, session: AsyncSession = Depends(get_async_session)):
    run = await _run(session, run_id)
    if run.status not in ("failed", "interrupted", "cancelled"):
        raise HTTPException(409, "只能重试未完成的训练")
    spec = dict(run.spec)
    if spec.get("kind") not in ("preview", "samples"):  # 预览/样图的 source_run 是它的训练任务,重试要沿用
        spec["source_run"] = run.id
    return await _enqueue(session, run.dataset_id, run.name, spec)


@router.get("/runs/{run_id}/artifacts/{name}")
async def download_artifact(run_id: str, name: str, session: AsyncSession = Depends(get_async_session)):
    run = await _run(session, run_id)
    if run.status in ("queued", *studio.ACTIVE):
        raise HTTPException(409, "请等待训练结束")
    if not studio.ARTIFACT.fullmatch(name):
        raise HTTPException(404, "产物不存在")
    path = studio.settings().data / "runs" / run_id / name
    if not path.is_file() or path.is_symlink():
        raise HTTPException(404, "产物不存在")
    return FileResponse(path, filename=name, media_type="application/octet-stream")


@router.post("/runs/{run_id}/preview", status_code=202)
async def start_preview(run_id: str, body: PreviewInput, session: AsyncSession = Depends(get_async_session)):
    run = await _run(session, run_id)
    if run.status != "completed" or run.spec.get("kind", "training") != "training":
        raise HTTPException(409, "请选择已完成训练的产物")
    edit = run.spec.get("mode") == "edit"
    if edit and (body.group is None) == (body.inputs_token is None):
        raise HTTPException(422, "编辑任务的预览需要选择样本组或上传输入图(二选一)")
    if not edit and (body.group is not None or body.inputs_token is not None):
        raise HTTPException(422, "普通任务的预览不接受输入图")
    data = studio.settings().data
    path = data / "runs" / run_id / body.checkpoint
    if not path.is_file() or path.is_symlink():
        raise HTTPException(404, "Checkpoint 不存在")
    spec = {**body.model_dump(exclude={"group", "inputs_token"}), "kind": "preview", "source_run": run_id}
    images = await _edit_inputs(run, body.group, body.inputs_token)
    if images is not None:
        spec["edit_images"] = images
    return await _enqueue(session, run.dataset_id, f"{run.name[:105]} · 效果预览", spec)


async def _edit_inputs(run: TrainingRun, group: str | None, token: str | None) -> list[str] | None:
    """编辑任务的输入图:快照里的组或上传的输入图(调用方已校验二选一)。"""
    if group is not None:
        # 只认源任务的快照,不看数据集现状:之后改数据集不会改变预览用的输入图
        sample = next((item for item in run.spec["samples"] if item["group"] == group), None)
        if sample is None:
            raise HTTPException(422, "样本组不在该训练任务的快照里")
        return [f"datasets/{run.dataset_id}/{name}" for name in sample["edit_files"]]
    if token is not None:
        images = await to_thread.run_sync(studio.preview_input_paths, studio.settings().data, token)
        if images is None:
            raise HTTPException(404, "预览输入图不存在或已过期，请重新上传")
        return images
    return None


@router.post("/runs/{run_id}/grid", status_code=202)
async def start_grid(run_id: str, body: GridInput, session: AsyncSession = Depends(get_async_session)):
    """网格对比:一个样图任务,加载一次模型,出各提示词的底模图,再按 checkpoint × 强度逐列出图。"""
    run = await _run(session, run_id)
    if run.status != "completed" or run.spec.get("kind", "training") != "training":
        raise HTTPException(409, "请选择已完成训练的产物")
    if len(set(body.checkpoints)) != len(body.checkpoints) or len(set(body.strengths)) != len(body.strengths):
        raise HTTPException(422, "checkpoint 或强度有重复")
    if len(body.checkpoints) * len(body.strengths) > studio.GRID_MAX_COLUMNS:
        raise HTTPException(422, f"checkpoint × 强度最多 {studio.GRID_MAX_COLUMNS} 列")
    edit = run.spec.get("mode") == "edit"
    if edit and (body.group is None) == (body.inputs_token is None):
        raise HTTPException(422, "编辑任务的网格对比需要选择样本组或上传输入图(二选一)")
    if not edit and (body.group is not None or body.inputs_token is not None):
        raise HTTPException(422, "普通任务的网格对比不接受输入图")
    data = studio.settings().data
    for name in body.checkpoints:
        path = data / "runs" / run_id / name
        if not path.is_file() or path.is_symlink():
            raise HTTPException(404, f"Checkpoint 不存在:{name}")
    # 按训练顺序排列各列(用户勾选顺序不定)
    checkpoints = sorted(body.checkpoints, key=studio.artifact_order)
    spec = {
        **body.model_dump(exclude={"group", "inputs_token", "checkpoints"}),
        "kind": "samples", "manual": True, "source_run": run_id, "checkpoints": checkpoints,
        "edit_images": await _edit_inputs(run, body.group, body.inputs_token) or [],
    }
    return await _enqueue(session, run.dataset_id, f"{run.name[:105]} · 网格对比", spec)


def _takes_preview_inputs(run: TrainingRun) -> bool:
    return run.spec.get("mode") == "edit" and run.spec.get("kind") != "preview"


@router.post("/runs/{run_id}/preview-inputs", status_code=201)
async def upload_preview_inputs(run_id: str, files: list[UploadFile] | None = File(default=None),
                                session: AsyncSession = Depends(get_async_session)):
    files = files or []  # 一张都没给也是 422(必填的 File() 会被全局处理器压成 400)
    run = await _run(session, run_id)
    if not _takes_preview_inputs(run):
        raise HTTPException(409, "只有编辑训练任务的预览需要输入图")
    if not 1 <= len(files) <= 4:
        raise HTTPException(422, "预览输入图需要 1–4 张")
    images = []
    for upload in files:  # 全部校验通过之后才写盘
        content = await upload.read(MAX_IMAGE_BYTES + 1)
        if len(content) > MAX_IMAGE_BYTES:
            raise HTTPException(413, "单张素材最大 24 MiB")
        suffix = (await to_thread.run_sync(_inspect_image, content))[0]
        images.append((suffix, content))
    data = studio.settings().data
    await to_thread.run_sync(studio.prune_preview_inputs, data)
    return {"token": await to_thread.run_sync(studio.save_preview_inputs, data, images)}


@router.get("/runs/{run_id}/preview/{variant}")
async def get_preview(run_id: str, variant: Literal["base", "lora"],
                      session: AsyncSession = Depends(get_async_session)):
    run = await _run(session, run_id)
    if run.status != "completed" or run.spec.get("kind") not in ("preview", "test"):
        raise HTTPException(404, "对比样图尚未生成")
    path = studio.settings().data / "runs" / run_id / f"{variant}.png"
    if not path.is_file() or path.is_symlink():
        raise HTTPException(404, "样图不存在")
    return FileResponse(path, media_type="image/png", headers={"Cache-Control": "private, max-age=3600"})


@router.get("/loras")
async def list_loras():
    return await to_thread.run_sync(studio.lora_library)


async def _test_loras(session: AsyncSession, loras: list[TestLora]) -> list[dict]:
    """先做全部结构与文件名校验(422),再逐个查任务与文件;返回写进 spec 的 LoRA 列表。"""
    for item in loras:
        from_run = item.run is not None and item.checkpoint is not None and item.file is None
        from_file = item.file is not None and item.run is None and item.checkpoint is None
        if not (from_run or from_file):
            raise HTTPException(422, "每个 LoRA 要么选训练任务的 checkpoint,要么选 LoRA 库文件")
        if from_file and not studio.LORA_FILE.fullmatch(item.file):
            raise HTTPException(422, "LoRA 库文件只能是 qwen2.1/ 下的 .safetensors 文件")
    data = studio.settings().data
    result = []
    for item in loras:
        if item.file is not None:
            if studio.lora_root() is None:
                raise HTTPException(409, "尚未配置 ComfyUI 的 LoRA 根目录")
            if await to_thread.run_sync(studio.lora_library_file, item.file) is None:
                raise HTTPException(404, f"LoRA 文件不存在:{item.file}")
            result.append({"file": item.file, "strength": item.strength})
            continue
        source = await session.get(TrainingRun, item.run)
        if source is None:
            raise HTTPException(404, "训练任务不存在")
        if source.spec.get("kind", "training") != "training":
            raise HTTPException(422, "只能测试训练任务产出的 checkpoint")
        path = data / "runs" / item.run / item.checkpoint
        if not path.is_file() or path.is_symlink():
            raise HTTPException(404, "Checkpoint 不存在")
        result.append({"run": item.run, "checkpoint": item.checkpoint, "strength": item.strength})
    return result


@router.post("/tests", status_code=202)
async def create_test(body: TestInput, session: AsyncSession = Depends(get_async_session)):
    if (body.inputs_token is None) != (body.inputs_run is None):
        raise HTTPException(422, "上传的输入图需要同时给出它所属的编辑训练任务")
    loras = await _test_loras(session, body.loras)
    edit_images = []
    if body.inputs_token is not None:
        owner = await _run(session, body.inputs_run)
        if not _takes_preview_inputs(owner):
            raise HTTPException(422, "输入图所属的任务必须是编辑训练任务")
        images = await to_thread.run_sync(studio.preview_input_paths, studio.settings().data, body.inputs_token)
        if images is None:
            raise HTTPException(404, "预览输入图不存在或已过期，请重新上传")
        edit_images = images
    spec = {"kind": "test", "loras": loras, **body.model_dump(include={"prompt", "seed", "size", "steps"}),
            "edit_images": edit_images}
    return await _enqueue(session, None, body.name.strip(), spec)


@router.get("/runs/{run_id}/samples/{name}")
async def get_sample(run_id: str, name: str, session: AsyncSession = Depends(get_async_session)):
    if not studio.SAMPLE_IMAGE.fullmatch(name):
        raise HTTPException(404, "样图不存在")
    run = await _run(session, run_id)
    kind = run.spec.get("kind", "training")
    if kind != "samples" and not (kind == "training" and studio.live_samples_enabled(run.spec)):
        raise HTTPException(404, "样图不存在")
    path = studio.settings().data / "runs" / run_id / name
    if not path.is_file() or path.is_symlink():
        raise HTTPException(404, "样图不存在")
    return FileResponse(path, media_type="image/png", headers={"Cache-Control": "private, max-age=3600"})


def _copy_checkpoint(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if target.is_symlink() or not target.is_file():
            raise ValueError("目标文件名已被占用")
        with source.open("rb") as original, target.open("rb") as existing:
            if hashlib.file_digest(original, "sha256").digest() == hashlib.file_digest(existing, "sha256").digest():
                return
        raise ValueError("目标文件名已被占用")
    with NamedTemporaryFile(dir=target.parent, prefix=".training-", delete=False) as output:
        try:
            with source.open("rb") as original:
                shutil.copyfileobj(original, output)
            output.flush()
            os.fsync(output.fileno())
            os.link(output.name, target)
        finally:
            Path(output.name).unlink(missing_ok=True)


@router.post("/runs/{run_id}/publish")
async def publish_checkpoint(run_id: str, body: PublishInput, session: AsyncSession = Depends(get_async_session)):
    run = await _run(session, run_id, lock=True)
    if run.status != "completed" or run.spec.get("kind") != "preview":
        raise HTTPException(409, "请先完成底模与 LoRA 对比预览")
    folder = os.getenv("NOUS_TRAINING_LORA_ROOT")
    if not folder:
        raise HTTPException(409, "尚未配置 ComfyUI 的 LoRA 根目录")
    root = Path(folder).expanduser().resolve()
    if not root.is_dir():
        raise HTTPException(409, "ComfyUI 的 LoRA 根目录不存在")
    relative = f"qwen2.1/{body.filename}.safetensors"
    target = root / relative
    if not target.resolve().is_relative_to(root):
        raise HTTPException(409, "目标路径超出 LoRA 根目录")
    source = studio.settings().data / "runs" / run.spec["source_run"] / run.spec["checkpoint"]
    if not source.is_file() or source.is_symlink():
        raise HTTPException(404, "Checkpoint 不存在")
    try:
        await to_thread.run_sync(_copy_checkpoint, source, target)
    except (ValueError, FileExistsError) as exc:
        raise HTTPException(409, "目标名称已被占用，请换个文件名") from exc
    except OSError as exc:
        raise HTTPException(409, "写入 LoRA 目录失败") from exc
    run.spec = {**run.spec, "published": relative}
    await session.commit()
    try:
        listed = relative in await lora_files()
    except (ComfyError, httpx.HTTPError, ValueError):
        listed = False
    return {"path": relative, "comfy_listed": listed}
