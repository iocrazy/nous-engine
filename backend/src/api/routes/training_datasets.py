from __future__ import annotations

import base64
import hashlib
import os
import re
from io import BytesIO
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

import httpx
from anyio import to_thread
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from starlette.background import BackgroundTask
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.deps_admin import require_admin
from src.api.training_caption import (
    CaptionModelNotReady,
    CaptionServiceMissing,
    CaptionUpstreamError,
    caption_service,
    caption_with_service,
)
from src.models.database import get_async_session
from src.models.training import TrainingDataset, TrainingFolder, TrainingSample
from src.services import training_datasets as ds
from src.services import training_groups as tg
from src.services import training_studio as studio

router = APIRouter(prefix="/api/v1/training", dependencies=[Depends(require_admin)])
MAX_IMAGE_BYTES = 24 * 1024 ** 2
MAX_SAMPLES = 2000
MAX_SLOTS = 4
FORMATS = {"JPEG": ("jpg", "image/jpeg"), "PNG": ("png", "image/png"), "WEBP": ("webp", "image/webp")}


class Named(BaseModel):
    name: str = Field(min_length=1, max_length=120, pattern=r"\S")


class NewDataset(Named):
    mode: Literal["image", "edit"] = "image"
    slots: list[str] | None = None


class SlotItem(BaseModel):
    source: int | None = Field(default=None, alias="from")
    name: str = Field(max_length=120)


class SlotsBody(BaseModel):
    slots: list[SlotItem]


class FolderName(BaseModel):
    name: str = Field(max_length=120)


class Caption(BaseModel):
    caption: str = Field(max_length=8000)


class CaptionRequest(BaseModel):
    instruction: str = Field(min_length=1, max_length=1200, pattern=r"\S")
    overwrite: bool = False


async def _dataset(session: AsyncSession, dataset_id: str, *, lock: bool = False) -> TrainingDataset:
    value = await session.get(TrainingDataset, dataset_id, with_for_update=lock)
    if value is None:
        raise HTTPException(404, "数据集不存在")
    return value


async def _sample(session: AsyncSession, dataset_id: str, sample_id: str, *, lock: bool = False) -> TrainingSample:
    query = select(TrainingSample).where(TrainingSample.dataset_id == dataset_id, TrainingSample.id == sample_id)
    if lock:
        query = query.with_for_update()
    value = await session.scalar(query)
    if value is None:
        raise HTTPException(404, "素材不存在")
    return value


def _summary(row: TrainingDataset, count: int) -> dict:
    return {"id": row.id, "name": row.name, "count": count, "mode": row.mode, "slots": row.slots}


def _slot_names(names: list[str]) -> list[str]:
    """输入分类名:1–4 项,每项过 check_label,互不重名;不合格 → 422。"""
    if not 1 <= len(names) <= MAX_SLOTS:
        raise HTTPException(422, "输入分类需要 1–4 项")
    cleaned = [_folder_name(name) for name in names]
    if len(set(cleaned)) != len(cleaned):
        raise HTTPException(422, "输入分类名不能重复")
    return cleaned


@router.get("/datasets")
async def list_datasets(session: AsyncSession = Depends(get_async_session)):
    counts = dict((await session.execute(
        select(TrainingSample.dataset_id, func.count()).group_by(TrainingSample.dataset_id))).all())
    rows = await session.scalars(select(TrainingDataset).order_by(TrainingDataset.created_at.desc()))
    return [_summary(row, counts.get(row.id, 0)) for row in rows]


@router.post("/datasets", status_code=201)
async def create_dataset(body: NewDataset, session: AsyncSession = Depends(get_async_session)):
    if body.mode == "image" and body.slots is not None:
        raise HTTPException(422, "普通数据集没有输入分类")
    slots = _slot_names(["输入"] if body.slots is None else body.slots) if body.mode == "edit" else None
    data = TrainingDataset(id=uuid4().hex, name=body.name.strip(), legacy_samples=[], mode=body.mode, slots=slots)
    session.add(data)
    await session.commit()
    return _summary(data, 0)


@router.put("/datasets/{dataset_id}/slots")
async def update_slots(dataset_id: str, body: SlotsBody, session: AsyncSession = Depends(get_async_session)):
    """改名 / 新增 / 删除 / 调序输入分类;素材的 slot 按新位置重写。全部校验通过才动数据,整体一个事务。"""
    data = await _dataset(session, dataset_id, lock=True)
    if data.mode != "edit":
        raise HTTPException(409, "普通数据集没有输入分类")
    names = _slot_names([item.name for item in body.slots])
    old_count = len(data.slots or [])
    sources = [item.source for item in body.slots if item.source is not None]
    if any(not 1 <= source <= old_count for source in sources):
        raise HTTPException(422, "输入分类序号不存在")
    if len(set(sources)) != len(sources):
        raise HTTPException(422, "同一个输入分类只能出现一次")
    rows = await ds.load_samples(session, dataset_id, lock=True)
    used = {row.slot for row in rows if row.slot}
    dropped = sorted(used & set(range(1, old_count + 1)) - set(sources))
    if dropped:
        raise HTTPException(409, f"输入 {dropped[0]} 还有素材,请先移走或删除")
    moved = {item.source: position for position, item in enumerate(body.slots, 1) if item.source is not None}
    for row in rows:
        if row.slot in moved:
            row.slot = moved[row.slot]
    data.slots = names
    await session.commit()
    return {"mode": data.mode, "slots": data.slots}


@router.get("/datasets/{dataset_id}")
async def get_dataset(dataset_id: str, session: AsyncSession = Depends(get_async_session)):
    data = await _dataset(session, dataset_id)
    samples = await ds.load_samples(session, dataset_id)
    folders = await session.scalars(
        select(TrainingFolder).where(TrainingFolder.dataset_id == dataset_id).order_by(TrainingFolder.position))
    in_folder: dict[str, int] = {}
    for row in samples:
        if row.folder_id:
            in_folder[row.folder_id] = in_folder.get(row.folder_id, 0) + 1
    views = [ds.sample_view(row) for row in samples]
    result = {
        "id": data.id, "name": data.name, "mode": data.mode, "slots": data.slots, "samples": views,
        "folders": [{"id": item.id, "name": item.name, "count": in_folder.get(item.id, 0)} for item in folders],
    }
    if data.mode == "edit":
        result["groups"] = [
            {"key": group.key, "output": group.output, "inputs": group.inputs, "problems": group.problems}
            for group in tg.build_groups(views, len(data.slots or []))]
    return result


def _folder_name(value: str) -> str:
    try:
        return ds.check_label(value)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


async def _folder(session: AsyncSession, dataset_id: str, folder_id: str) -> TrainingFolder:
    value = await session.scalar(select(TrainingFolder).where(
        TrainingFolder.dataset_id == dataset_id, TrainingFolder.id == folder_id))
    if value is None:
        raise HTTPException(404, "文件夹不存在")
    return value


async def _name_taken(session: AsyncSession, dataset_id: str, name: str, *, except_id: str | None = None) -> bool:
    query = select(TrainingFolder.id).where(TrainingFolder.dataset_id == dataset_id, TrainingFolder.name == name)
    if except_id:
        query = query.where(TrainingFolder.id != except_id)
    return await session.scalar(query) is not None


@router.post("/datasets/{dataset_id}/folders", status_code=201)
async def create_folder(dataset_id: str, body: FolderName, session: AsyncSession = Depends(get_async_session)):
    name = _folder_name(body.name)
    await _dataset(session, dataset_id, lock=True)  # 串行化 position 与重名检查
    if await _name_taken(session, dataset_id, name):
        raise HTTPException(409, "文件夹名已存在")
    top = await session.scalar(select(func.max(TrainingFolder.position)).where(TrainingFolder.dataset_id == dataset_id))
    folder = TrainingFolder(id=uuid4().hex, dataset_id=dataset_id, name=name, position=0 if top is None else top + 1)
    session.add(folder)
    await session.commit()
    return {"id": folder.id, "name": folder.name, "count": 0}


@router.patch("/datasets/{dataset_id}/folders/{folder_id}")
async def rename_folder(dataset_id: str, folder_id: str, body: FolderName,
                        session: AsyncSession = Depends(get_async_session)):
    name = _folder_name(body.name)
    await _dataset(session, dataset_id, lock=True)
    folder = await _folder(session, dataset_id, folder_id)
    if await _name_taken(session, dataset_id, name, except_id=folder_id):
        raise HTTPException(409, "文件夹名已存在")
    folder.name = name
    await session.commit()
    count = await session.scalar(select(func.count()).where(TrainingSample.folder_id == folder_id))
    return {"id": folder.id, "name": folder.name, "count": count}


@router.delete("/datasets/{dataset_id}/folders/{folder_id}", status_code=204)
async def delete_folder(dataset_id: str, folder_id: str, session: AsyncSession = Depends(get_async_session)):
    await _dataset(session, dataset_id, lock=True)
    folder = await _folder(session, dataset_id, folder_id)
    # 素材保留,folder_id 置空(显式写,不依赖库里的外键动作)
    await session.execute(update(TrainingSample).where(TrainingSample.folder_id == folder_id).values(folder_id=None))
    await session.delete(folder)
    await session.commit()


def _inspect_image(content: bytes) -> tuple[str, str, int, int]:
    try:
        with Image.open(BytesIO(content), formats=list(FORMATS)) as image:
            suffix, media_type = FORMATS[image.format]
            width, height = image.size
            if width * height > 48_000_000 or min(width, height) < 32 or getattr(image, "is_animated", False):
                raise ValueError
            image.verify()
            return suffix, media_type, width, height
    except (UnidentifiedImageError, Image.DecompressionBombError, ValueError, OSError, SyntaxError) as exc:
        raise HTTPException(422, "仅支持 32 像素以上且不超过 4800 万像素的静态 JPEG、PNG、WebP") from exc


@router.post("/datasets/{dataset_id}/samples", status_code=201)
async def upload_sample(
    dataset_id: str, file: UploadFile = File(),
    caption: str = Form(default="", max_length=8000),
    origin: str = Form(default="upload", pattern=r"^(upload|gallery)$"),
    folder_id: str | None = Form(default=None),
    slot: str | None = Form(default=None),
    session: AsyncSession = Depends(get_async_session),
):
    content = await file.read(MAX_IMAGE_BYTES + 1)
    if len(content) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "单张素材最大 24 MiB")
    suffix, media_type, width, height = await to_thread.run_sync(_inspect_image, content)
    data = await _dataset(session, dataset_id, lock=True)  # 数据集行锁串行化同一数据集的上传(上限与 position)
    slot_number = _upload_slot(data, slot)
    if folder_id:
        await _folder(session, dataset_id, folder_id)
    data_root = studio.settings().data
    digest = await to_thread.run_sync(lambda: hashlib.sha256(content).hexdigest())
    await ds.ensure_fingerprints(session, dataset_id, data_root / "datasets" / dataset_id)  # 一期遗留素材没有指纹
    # 编辑数据集只对输出去重、只和其它输出比:同一张输入图可以被多组共用,上一组的输出也可以是下一组的输入
    same = None
    if slot_number is None or slot_number == 0:
        same_query = select(TrainingSample.id, TrainingSample.name).where(
            TrainingSample.dataset_id == dataset_id, TrainingSample.sha256 == digest)
        if slot_number == 0:
            same_query = same_query.where(TrainingSample.slot == 0)
        same = (await session.execute(same_query.limit(1))).first()
    if same is not None:
        await session.commit()  # 保住刚补的指纹,同时释放数据集行锁
        # 全局 HTTPException 处理器会把 detail 压成一句话;这里要保留结构化的 duplicate_of,
        # 同时带上标准 error 信封,让只认 error.message 的调用方也读得到。
        message = f"与已有素材「{same.name}」内容相同"
        return JSONResponse(status_code=409, content={
            "detail": {"message": message, "duplicate_of": same.id},
            "error": {"message": message, "type": "invalid_request_error", "code": "duplicate_content"},
        })
    existing = list(await session.execute(
        select(TrainingSample.stem, TrainingSample.position).where(TrainingSample.dataset_id == dataset_id)))
    if len(existing) >= MAX_SAMPLES:
        raise HTTPException(409, "单个数据集最多存放 2000 张图")
    sample_id = uuid4().hex
    wanted = Path(file.filename or "image").name[:255][:ds.NAME_LIMIT]
    name = ds.unique_name({row.stem for row in existing}, wanted)
    group_key = None
    if slot_number is not None and name != wanted:
        # 编辑数据集里各分类常用同一个文件名(output/1.png 与 input_1/1.png):改名后的那张仍按原名归组
        group_key = tg.derive_key(ds.split_name(wanted)[0]) or None
    row = TrainingSample(
        id=sample_id, dataset_id=dataset_id, position=max((r.position for r in existing), default=-1) + 1,
        name=name, stem=ds.split_name(name)[0], file=f"{sample_id}.{suffix}", caption=caption.strip(),
        origin=origin, type=media_type, width=width, height=height, size=len(content),
        sha256=digest, folder_id=folder_id or None, slot=slot_number, group_key=group_key,
    )
    target = data_root / "datasets" / dataset_id / row.file

    def save_image():
        data_root.mkdir(mode=0o700, parents=True, exist_ok=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        return ds.fingerprint(target)

    try:
        prints = await to_thread.run_sync(save_image)
        row.dhash = prints[2] if prints else None
        session.add(row)
        await session.commit()
    except Exception:
        target.unlink(missing_ok=True)
        raise
    return ds.sample_view(row)


def _upload_slot(data: TrainingDataset, value: str | None) -> int | None:
    """编辑数据集必须带 slot(0 = 输出,1..n = 输入);普通数据集不得带。"""
    if data.mode != "edit":
        if value is not None:
            raise HTTPException(422, "普通数据集的素材没有分类")
        return None
    slot_count = len(data.slots or [])
    if value is None or not re.fullmatch(r"[0-9]{1,2}", value.strip()) or int(value) > slot_count:
        raise HTTPException(422, f"编辑数据集上传必须指定分类(0 为输出,1–{slot_count} 为输入)")
    return int(value)


@router.get("/datasets/{dataset_id}/samples/{sample_id}")
async def sample_image(dataset_id: str, sample_id: str, session: AsyncSession = Depends(get_async_session)):
    row = await _sample(session, dataset_id, sample_id)
    path = studio.settings().data / "datasets" / dataset_id / row.file
    if not path.is_file():
        raise HTTPException(404, "素材文件不存在")
    return FileResponse(path, media_type=row.type, headers={"Cache-Control": "private, max-age=3600"})


@router.patch("/datasets/{dataset_id}/samples/{sample_id}")
async def edit_caption(
    dataset_id: str, sample_id: str, body: Caption, session: AsyncSession = Depends(get_async_session),
):
    row = await _sample(session, dataset_id, sample_id, lock=True)
    row.caption, row.caption_error = body.caption.strip(), None
    await session.commit()
    return ds.sample_view(row)


@router.get("/caption-model")
async def read_caption_model():
    return {"model": os.getenv("NOUS_TRAINING_CAPTION_MODEL")}


def _caption_data_uri(path: Path) -> str:
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.thumbnail((1024, 1024))
        output = BytesIO()
        image.save(output, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(output.getvalue()).decode("ascii")


@router.post("/datasets/{dataset_id}/samples/{sample_id}/caption")
async def caption_sample(dataset_id: str, sample_id: str, body: CaptionRequest, request: Request,
                         session: AsyncSession = Depends(get_async_session)):
    model = os.getenv("NOUS_TRAINING_CAPTION_MODEL")
    if not model:
        raise HTTPException(409, "尚未配置训练工坊的视觉标注模型")
    data = await _dataset(session, dataset_id)
    sample = await _sample(session, dataset_id, sample_id)
    edit = data.mode == "edit"
    files = await _edit_caption_files(session, data, sample) if edit else [sample.file]
    if sample.caption and not body.overwrite:
        return {"state": "skipped"}
    try:
        service = await caption_service(session, model)
    except CaptionServiceMissing as exc:
        raise HTTPException(409, f"反推服务 {model} 不存在或不是模型服务") from exc
    before = sample.caption
    await session.rollback()
    root = studio.settings().data / "datasets" / dataset_id
    model_mgr = getattr(request.app.state, "model_manager", None)
    try:
        images = await to_thread.run_sync(lambda: [_caption_data_uri(root / file) for file in files])
        caption = (await caption_with_service(session, model_mgr, service, images, body.instruction.strip())).strip()
    except CaptionModelNotReady as exc:
        await _record_caption_failure(session, dataset_id, sample_id, "反推模型未加载")
        raise HTTPException(503, f"反推模型未加载,先在模型页加载 {model} 对应的模型") from exc
    except (OSError, ValueError, KeyError, AttributeError, TypeError, httpx.HTTPError, HTTPException,
            CaptionUpstreamError) as exc:
        # 上游非 200 / 响应形状不对 / 连不上,与其它失败一样记进 caption_error,上游正文不回给调用方
        await _record_caption_failure(session, dataset_id, sample_id, "视觉标注失败")
        raise HTTPException(502, "视觉标注失败") from exc
    if not caption or len(caption) > 8000:
        await _record_caption_failure(session, dataset_id, sample_id, "视觉模型未返回有效描述")
        raise HTTPException(502, "视觉模型未返回有效描述")
    latest = await _sample(session, dataset_id, sample_id, lock=True)
    if latest.caption != before:
        raise HTTPException(409, "素材描述已被编辑")
    latest.caption, latest.caption_model, latest.caption_instruction = caption, model, body.instruction
    latest.caption_error = None
    await session.commit()
    return {"state": "saved"}


async def _edit_caption_files(session: AsyncSession, data: TrainingDataset, sample: TrainingSample) -> list[str]:
    """编辑数据集反推要发的文件:该组各路输入(按分类顺序)+ 输出。只认输出素材;任一路缺或多 → 422。"""
    if sample.slot != 0:
        raise HTTPException(422, "编辑数据集只能对输出图反推")
    views = [ds.sample_view(row) for row in await ds.load_samples(session, data.id)]
    key = sample.group_key or tg.derive_key(sample.stem)  # 与 build_groups 同一口径(手动组键优先)
    group = next(group for group in tg.build_groups(views, len(data.slots or [])) if group.key == key)
    problems = [p for p in group.problems if p.startswith("输入 ")]
    if problems:
        raise HTTPException(422, "该组输入不完整")
    files = [item["file"] for item in group.inputs] + [sample.file]
    if len(files) > 4:  # 不是模型失败,不记 caption_error
        raise HTTPException(422, "视觉模型每次最多 4 张图,4 路输入的数据集不能自动反推")
    return files


async def _record_caption_failure(session: AsyncSession, dataset_id: str, sample_id: str, message: str) -> None:
    """反推失败后重新锁行写 caption_error;反推期间素材被删 → 404,不重建行。"""
    latest = await _sample(session, dataset_id, sample_id, lock=True)
    latest.caption_error = message
    await session.commit()


@router.get("/datasets/{dataset_id}/duplicates")
async def similar_samples(dataset_id: str, session: AsyncSession = Depends(get_async_session)):
    await _dataset(session, dataset_id, lock=True)  # 与其它写路径同序:先数据集行锁,再补指纹
    await ds.ensure_fingerprints(session, dataset_id, studio.settings().data / "datasets" / dataset_id)
    await session.commit()  # 补出的指纹要落库
    rows = [row for row in await ds.load_samples(session, dataset_id) if row.dhash]
    root = studio.settings().data / "datasets" / dataset_id
    present = await to_thread.run_sync(lambda: [(root / row.file).is_file() for row in rows])  # 指纹在、文件已丢的跳过
    hashes = {row.id: row.dhash for row, ok in zip(rows, present) if ok}
    return {"groups": await to_thread.run_sync(ds.similar_groups, hashes)}


@router.get("/datasets/{dataset_id}/export")
async def export_dataset(dataset_id: str, session: AsyncSession = Depends(get_async_session)):
    dataset = await _dataset(session, dataset_id)
    rows = await ds.load_samples(session, dataset_id)
    folders = {f.id: f.name for f in await session.scalars(
        select(TrainingFolder).where(TrainingFolder.dataset_id == dataset_id))}
    filename = f"{dataset.name}.zip"
    edit_slots = len(dataset.slots or []) if dataset.mode == "edit" else None
    session.expunge_all()  # 脱离会话后属性不会随 rollback 过期,线程里可以安全读
    await session.rollback()  # 打包期间不占着连接
    data_root = studio.settings().data
    target = data_root / "tmp" / f"{uuid4().hex}.zip"

    def build():
        target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        ds.prune_stale_exports(target.parent)
        root = data_root / "datasets" / dataset_id
        if edit_slots is not None:
            return ds.write_edit_export(target, root, rows, edit_slots)
        return ds.write_export(target, root, rows, folders)

    try:
        await to_thread.run_sync(build)
    except BaseException:
        target.unlink(missing_ok=True)
        raise
    return FileResponse(target, media_type="application/zip", filename=filename,
                        background=BackgroundTask(target.unlink, missing_ok=True))


class _Batch(BaseModel):
    sample_ids: list[str] = Field(min_length=1, max_length=MAX_SAMPLES)


class RenameBatch(_Batch):
    action: Literal["rename"]
    prefix: str = Field(max_length=100)
    start: int = Field(default=1, ge=0)
    digits: int = Field(default=1, ge=1, le=6)


class MoveBatch(_Batch):
    action: Literal["move"]
    folder_id: str | None = None


class DeleteBatch(_Batch):
    action: Literal["delete"]


class ReorderBatch(_Batch):
    action: Literal["reorder"]


class RegroupBatch(_Batch):
    action: Literal["regroup"]
    group_key: str | None = Field(default=None, max_length=255)


class CaptionEditBatch(_Batch):
    action: Literal["caption_edit"]
    prefix: str = Field(default="", max_length=500)
    suffix: str = Field(default="", max_length=500)
    find: str = Field(default="", max_length=500)
    replace: str = Field(default="", max_length=500)


BatchBody = Annotated[
    RenameBatch | MoveBatch | DeleteBatch | ReorderBatch | CaptionEditBatch | RegroupBatch,
    Field(discriminator="action")]


def _rename_conflict(message: str, conflicts: list[str]) -> JSONResponse:
    # 同上传去重:全局处理器会压平 dict detail,这里直接返回,保留 conflicts。
    return JSONResponse(status_code=409, content={
        "detail": {"message": message, "conflicts": conflicts},
        "error": {"message": message, "type": "invalid_request_error", "code": "rename_conflict"},
    })


async def _rename(session: AsyncSession, rows: list[TrainingSample], selected: list[TrainingSample],
                  body: RenameBatch):
    prefix = body.prefix
    if prefix:
        try:
            prefix = ds.check_label(prefix)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
    names = ds.rename_names([row.name for row in selected], prefix, body.start, body.digits)
    if any(len(name) > ds.NAME_LIMIT for name in names):
        raise HTTPException(422, "改名后的名称过长")
    chosen = {row.id for row in selected}
    others = {row.stem for row in rows if row.id not in chosen}
    conflicts = sorted({name for name in names if ds.split_name(name)[0] in others}
                       | set(ds.colliding_names(names)), key=names.index)
    if conflicts:
        return _rename_conflict("新名称与已有素材重名", conflicts)
    # 先腾出选中行的 stem,避免互换名字时撞 (dataset_id, stem) 唯一约束的中间态
    for row in selected:
        row.stem = f"~tmp~{row.id}"
    await session.flush()
    for row, name in zip(selected, names):
        row.name, row.stem = name, ds.split_name(name)[0]
    await session.commit()
    return {"affected": len(selected)}


@router.post("/datasets/{dataset_id}/samples/batch")
async def batch_samples(dataset_id: str, body: BatchBody, session: AsyncSession = Depends(get_async_session)):
    # 全局处理器把 pydantic 校验错误翻成 400;这批语义校验按约定返回 422,所以写在路由里
    if len(set(body.sample_ids)) != len(body.sample_ids):
        raise HTTPException(422, "素材选择有重复")
    if isinstance(body, CaptionEditBatch):
        if not (body.prefix or body.suffix or body.find or body.replace):
            raise HTTPException(422, "至少填写前缀、后缀、查找、替换中的一项")
        if body.replace and not body.find:
            raise HTTPException(422, "填写替换内容时必须同时填写查找内容")
    group_key = None
    if isinstance(body, RegroupBatch) and body.group_key is not None:
        group_key = _folder_name(body.group_key)  # 组键会进导出与训练快照,同文件夹名一样过 check_label
    data = await _dataset(session, dataset_id, lock=True)  # 与上传同序加锁:先数据集行,再素材行
    if isinstance(body, RegroupBatch) and data.mode != "edit":
        raise HTTPException(409, "普通数据集没有分组")
    rows = await ds.load_samples(session, dataset_id, lock=True)
    by_id = {row.id: row for row in rows}
    if any(item not in by_id for item in body.sample_ids):
        raise HTTPException(422, "素材不属于当前数据集")
    selected = [by_id[item] for item in body.sample_ids]

    if isinstance(body, RenameBatch):
        return await _rename(session, rows, selected, body)
    if isinstance(body, MoveBatch):
        if body.folder_id:
            await _folder(session, dataset_id, body.folder_id)
        for row in selected:
            row.folder_id = body.folder_id or None
    elif isinstance(body, DeleteBatch):
        keep = await ds.referenced_files(session, dataset_id)
        doomed = [row.file for row in selected if row.file not in keep]
        for row in selected:
            await session.delete(row)
        await session.commit()  # 行先提交,文件后删:提交失败不会留下指向缺失文件的行
        root = studio.settings().data / "datasets" / dataset_id
        for file in doomed:
            (root / file).unlink(missing_ok=True)
        return {"affected": len(selected)}
    elif isinstance(body, RegroupBatch):
        for row in selected:
            row.group_key = group_key
    elif isinstance(body, ReorderBatch):
        if len(body.sample_ids) != len(rows):
            raise HTTPException(409, "素材列表已变化,请刷新后重试")
        for position, row in enumerate(selected):
            row.position = position
    else:
        edits = {"prefix": body.prefix, "suffix": body.suffix, "find": body.find, "replace": body.replace}
        captions = [ds.edit_caption(row.caption, **edits) for row in selected]
        if any(len(text) > 8000 for text in captions):
            raise HTTPException(422, "修改后有描述超过 8000 字")
        for row, text in zip(selected, captions):
            row.caption, row.caption_error = text, None
    await session.commit()
    return {"affected": len(selected)}
