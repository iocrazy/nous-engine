"""训练工坊数据集的纯逻辑:素材视图、唯一显示名、旧 JSON 迁移。"""
from __future__ import annotations

import hashlib
import logging
import re
import time
import zipfile
from datetime import datetime
from pathlib import Path, PurePosixPath

from anyio import to_thread
from PIL import Image, ImageOps
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.models.database import get_session_factory
from src.models.training import TrainingDataset, TrainingRun, TrainingSample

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
        "slot": row.slot, "group_key": row.group_key, "stem": row.stem,
        "created_at": row.created_at.isoformat() if row.created_at else None,
    }


def unique_name(taken_stems: set[str], name: str) -> str:
    """显示名在数据集内按 stem 唯一;冲突时在扩展名前加 -2、-3……(总长不超过 255)。"""
    name = name[:NAME_LIMIT]
    stem, suffix = split_name(name)
    if stem not in taken_stems:
        return name
    n = 2
    while True:
        tail = f"-{n}"
        trimmed = stem[: max(0, NAME_LIMIT - len(suffix) - len(tail))]
        if f"{trimmed}{tail}" not in taken_stems:
            return f"{trimmed}{tail}{suffix}"[:NAME_LIMIT]
        n += 1


def rename_names(old_names: list[str], prefix: str, start: int, digits: int) -> list[str]:
    """第 i 项 → 前缀 + 补零编号 + 原扩展名。"""
    return [f"{prefix}{start + i:0{digits}d}{split_name(old)[1]}" for i, old in enumerate(old_names)]


def colliding_names(names: list[str]) -> list[str]:
    """stem 相同的名字(同 stem 不同扩展名也算),按出现顺序返回;无碰撞返回 []。"""
    stems = [split_name(name)[0] for name in names]
    return [name for name, stem in zip(names, stems) if stems.count(stem) > 1]


def edit_caption(caption: str, *, prefix: str = "", suffix: str = "", find: str = "", replace: str = "") -> str:
    """先查找替换,再加前缀、后缀;已有该前缀/后缀则不重复加。分隔符由调用方写进 prefix/suffix。"""
    if find:
        caption = caption.replace(find, replace)
    if prefix and not caption.startswith(prefix):
        caption = prefix + caption
    if suffix and not caption.endswith(suffix):
        caption += suffix
    return caption


async def referenced_files(session: AsyncSession, dataset_id: str) -> set[str]:
    """该数据集所有 run(任何状态)快照里引用的磁盘文件。预览 run 没有 samples。"""
    specs = await session.scalars(select(TrainingRun.spec).where(TrainingRun.dataset_id == dataset_id))
    return {item["file"] for spec in specs for item in spec.get("samples", [])}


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
    """把 legacy_samples 非空的数据集搬进 training_samples。幂等,一个数据集一个事务。

    单个数据集失败只记日志、回滚该事务(旧 JSON 原样保留,下次启动重试),不影响其余数据集。"""
    moved = 0
    async with get_session_factory()() as session:
        pending = list(await session.scalars(select(TrainingDataset.id)))
    for dataset_id in pending:
        async with get_session_factory()() as session:
            try:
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
                rows = expand_samples(dataset_id, data.created_at, fresh, taken=taken,
                                      start=0 if start is None else start + 1)
                for row in rows:
                    session.add(TrainingSample(**row))
                data.legacy_samples = []
                await session.commit()
                moved += len(rows)
            except Exception:
                logger.exception("legacy training samples migration failed for dataset %s", dataset_id)
                await session.rollback()
    if moved:
        logger.info("migrated %d legacy training samples", moved)
    return moved


SIMILAR_DISTANCE = 6


def similar_groups(hashes: dict[str, str], threshold: int = SIMILAR_DISTANCE) -> list[list[str]]:
    """dHash 汉明距离 ≤ threshold 的连通分量,只返回大小 ≥ 2 的组;组内与组间都按输入顺序。"""
    ids = list(hashes)
    values = [int(hashes[key], 16) for key in ids]
    parent = list(range(len(ids)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            if (values[i] ^ values[j]).bit_count() <= threshold:
                root_i, root_j = find(i), find(j)
                if root_i != root_j:
                    parent[max(root_i, root_j)] = min(root_i, root_j)  # 根取最小下标 = 组按首个成员排序
    groups: dict[int, list[str]] = {}
    for i, key in enumerate(ids):
        groups.setdefault(find(i), []).append(key)
    return [group for group in groups.values() if len(group) >= 2]


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
EXPORT_TMP_MAX_AGE = 3600


def prune_stale_exports(directory: Path, max_age: float = EXPORT_TMP_MAX_AGE) -> None:
    """删掉导出临时目录里超过 max_age 秒的 *.zip(进程中途退出留下的);尽力而为,出错忽略。"""
    now = time.time()
    try:
        candidates = list(directory.glob("*.zip"))
    except OSError:
        return
    for path in candidates:
        try:
            if now - path.stat().st_mtime > max_age:
                path.unlink()
        except OSError:
            pass


def _archive_path(folder: str | None, name: str) -> str | None:
    path = f"{folder}/{name}" if folder else name
    # 反斜杠一律拒绝:解压端可能把它当分隔符,`..\x` 就成了目录穿越
    return None if path.startswith("/") or "\\" in path or ".." in path.split("/") else path


def write_export(target: Path, root: Path, samples: list[TrainingSample], folders: dict[str, str]) -> int:
    """素材 + 同名 .txt 描述写成不压缩 ZIP。磁盘缺文件或路径不安全的跳过;返回写入的图片数。

    显示名不以图片扩展名结尾时补上存储文件的扩展名(.txt 按补后的 stem 配对);
    同一目录内 stem 撞车的按 unique_name 加后缀,保证包内不重名。"""
    written = 0
    taken: dict[str | None, set[str]] = {}
    with zipfile.ZipFile(target, "w", zipfile.ZIP_STORED) as archive:
        for row in samples:
            folder = folders.get(row.folder_id) if row.folder_id else None
            name = row.name
            if split_name(name)[1].lower() not in IMAGE_SUFFIXES:
                suffix = Path(row.file).suffix
                name = name[: NAME_LIMIT - len(suffix)] + suffix  # 先裁 stem,补上的扩展名不被 255 截掉
            stems = taken.setdefault(folder, set())
            name = unique_name(stems, name)
            path = _archive_path(folder, name)
            source = root / row.file
            if path is None:
                logger.warning("export skipped sample %s: unsafe archive path for name %r", row.id, row.name)
                continue
            if not source.is_file():
                continue
            stem = split_name(name)[0]
            stems.add(stem)
            archive.write(source, path)
            written += 1
            if row.caption:
                caption_path = _archive_path(folder, stem + ".txt")
                if caption_path is None:
                    logger.warning("export skipped caption of sample %s: unsafe archive path", row.id)
                else:
                    archive.writestr(caption_path, row.caption.encode("utf-8"))
    return written
