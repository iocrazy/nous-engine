"""训练工坊数据集的纯逻辑:素材视图、唯一显示名、旧 JSON 迁移。"""
from __future__ import annotations

import hashlib
import logging
import re
from datetime import datetime
from pathlib import Path, PurePosixPath

from anyio import to_thread
from PIL import Image, ImageOps
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.models.database import get_session_factory
from src.models.training import TrainingDataset, TrainingSample

logger = logging.getLogger(__name__)
NAME_LIMIT = 255
SAFE_LABEL = re.compile(r"^(?!\.)[^/\\\x00-\x1f]{1,120}$")


def check_label(value: str) -> str:
    """文件夹名 / 改名前缀:strip 后不得含路径成分,否则导出 ZIP 会写出目录之外。"""
    value = value.strip()
    if not SAFE_LABEL.match(value) or ".." in value:
        raise ValueError("名称不能为空,不能含 / \\ .. 或控制字符,也不能以 . 开头")
    return value


def dhash(path: Path) -> str:
    with Image.open(path) as image:
        pixels = list(ImageOps.exif_transpose(image).convert("L").resize((9, 8), Image.Resampling.LANCZOS).tobytes())
    bits = 0
    for row in range(8):
        for col in range(8):
            bits = (bits << 1) | (pixels[row * 9 + col] > pixels[row * 9 + col + 1])
    return f"{bits:016x}"


def fingerprint(path: Path) -> tuple[int, str, str] | None:
    """(size, sha256, dhash);文件缺失或无法解码 → None。"""
    try:
        content = path.read_bytes()
        return len(content), hashlib.sha256(content).hexdigest(), dhash(path)
    except (OSError, ValueError, SyntaxError, Image.UnidentifiedImageError, Image.DecompressionBombError):
        return None


def split_name(name: str) -> tuple[str, str]:
    """(stem, 扩展名含点)。无扩展名时 stem == name。"""
    path = PurePosixPath(name)
    suffix = path.suffix
    return (name[: -len(suffix)] if suffix else name), suffix


def sample_view(row: TrainingSample) -> dict:
    return {
        "id": row.id, "file": row.file, "name": row.name, "caption": row.caption, "origin": row.origin,
        "type": row.type, "width": row.width, "height": row.height, "folder_id": row.folder_id,
        "position": row.position, "size": row.size, "caption_error": row.caption_error,
    }


def unique_name(taken_stems: set[str], name: str) -> str:
    """显示名在数据集内按 stem 唯一;冲突时在扩展名前加 -2、-3……(总长不超过 255)。"""
    stem, suffix = split_name(name)
    if stem not in taken_stems:
        return name
    n = 2
    while True:
        tail = f"-{n}"
        trimmed = stem[: NAME_LIMIT - len(suffix) - len(tail)]
        if f"{trimmed}{tail}" not in taken_stems:
            return f"{trimmed}{tail}{suffix}"
        n += 1


async def ensure_fingerprints(session: AsyncSession, dataset_id: str, root: Path) -> None:
    """给 sha256 为空的行补 size/sha256/dhash(线程里算,缺文件的跳过)。只 flush 不 commit:
    调用方可能正持有数据集行锁,提交由调用方决定。"""
    rows = list(await session.scalars(select(TrainingSample).where(
        TrainingSample.dataset_id == dataset_id, TrainingSample.sha256.is_(None))))
    if not rows:
        return
    files = [(row, root / row.file) for row in rows]

    def compute():
        return [fingerprint(path) for _, path in files]

    for (row, _), result in zip(files, await to_thread.run_sync(compute)):
        if result is not None:
            row.size, row.sha256, row.dhash = result
    await session.flush()


async def load_samples(session: AsyncSession, dataset_id: str, *, lock: bool = False) -> list[TrainingSample]:
    query = select(TrainingSample).where(TrainingSample.dataset_id == dataset_id).order_by(
        TrainingSample.position, TrainingSample.created_at, TrainingSample.id)
    if lock:
        query = query.with_for_update()
    return list((await session.scalars(query)).all())


def expand_samples(dataset_id: str, created_at: datetime, samples: list[dict], *,
                   taken: set[str] | None = None, start: int = 0) -> list[dict]:
    """旧 JSON 列表 → training_samples 的行字典;按原顺序从 start 起给 position,重名自动加后缀。

    taken 是表里已占用的 stem(会被原地补充)。"""
    taken = set() if taken is None else taken
    rows = []
    for position, item in enumerate(samples, start):
        name = unique_name(taken, item["name"])
        stem = split_name(name)[0]
        taken.add(stem)
        rows.append({
            "id": item["id"], "dataset_id": dataset_id, "folder_id": None, "position": position,
            "name": name, "stem": stem, "file": item["file"], "caption": item.get("caption", ""),
            "origin": item.get("origin", "upload"), "type": item["type"],
            "width": item["width"], "height": item["height"],
            "size": None, "sha256": None, "dhash": None,
            "caption_model": item.get("caption_model"), "caption_instruction": item.get("caption_instruction"),
            "caption_error": None, "created_at": created_at,
        })
    return rows


async def migrate_legacy_samples() -> int:
    """把 legacy_samples 非空的数据集搬进 training_samples。幂等,一个数据集一个事务。"""
    moved = 0
    async with get_session_factory()() as session:
        pending = list(await session.scalars(select(TrainingDataset.id)))
    for dataset_id in pending:
        async with get_session_factory()() as session:
            data = await session.get(TrainingDataset, dataset_id, with_for_update=True)
            if data is None or not data.legacy_samples:
                await session.rollback()
                continue
            existing = list(await session.execute(
                select(TrainingSample.id, TrainingSample.stem).where(TrainingSample.dataset_id == dataset_id)))
            known_ids = {row.id for row in existing}
            taken = {row.stem for row in existing}
            start = (await session.scalar(
                select(func.max(TrainingSample.position)).where(TrainingSample.dataset_id == dataset_id)
            ))
            fresh = [item for item in data.legacy_samples if item["id"] not in known_ids]
            for row in expand_samples(dataset_id, data.created_at, fresh, taken=taken,
                                      start=0 if start is None else start + 1):
                session.add(TrainingSample(**row))
                moved += 1
            data.legacy_samples = []
            await session.commit()
    if moved:
        logger.info("migrated %d legacy training samples", moved)
    return moved
