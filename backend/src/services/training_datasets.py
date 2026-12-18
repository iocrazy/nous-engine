"""训练工坊数据集的纯逻辑:素材视图、唯一显示名、旧 JSON 迁移。"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import time
import zipfile
from datetime import datetime
from pathlib import Path, PurePosixPath

import httpx
from anyio import to_thread
from PIL import Image, ImageOps
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.config import get_settings
from src.models.database import get_session_factory
from src.models.training import TrainingDataset, TrainingRun, TrainingSample
from src.services.training_groups import MISSING_CAPTION, build_groups, trainable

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
    """该数据集所有 run(任何状态)快照里引用的磁盘文件,编辑 run 的输入图(edit_files)也算。
    预览 run 没有 samples。"""
    specs = await session.scalars(select(TrainingRun.spec).where(TrainingRun.dataset_id == dataset_id))
    return {path for spec in specs for item in spec.get("samples", [])
            for path in (item["file"], *item.get("edit_files", []))}


def edit_snapshot(views: list[dict], slot_count: int, keys: list[str], *,
                  allow_blank: bool) -> tuple[list[dict], list[dict]]:
    """编辑 run 的训练快照:按 keys 顺序,每组取输出图的视图,加 group 与按分类顺序的 edit_files。

    返回 (快照, 不能训练的组)。后者每项 {"key", "problems"},problems 只列挡住训练的问题;
    不存在的组键记为「样本组不存在」。后者非空时调用方必须拒绝提交。"""
    groups = {group.key: group for group in build_groups(views, slot_count)}
    samples, rejected = [], []
    for key in keys:
        group = groups.get(key)
        if group is None:
            rejected.append({"key": key, "problems": ["样本组不存在"]})
        elif not trainable(group, allow_blank=allow_blank):
            rejected.append({"key": key, "problems": [
                p for p in group.problems if not (allow_blank and p == MISSING_CAPTION)]})
        else:
            samples.append({**group.output, "group": key, "edit_files": [item["file"] for item in group.inputs]})
    return samples, rejected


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


def _export_image(archive: zipfile.ZipFile, root: Path, row: TrainingSample, folder: str | None,
                  stems: set[str]) -> str | None:
    """把一张素材写进 archive 的 folder 目录,返回包内路径;路径不安全或磁盘缺文件 → None。

    显示名不以图片扩展名结尾时补上存储文件的扩展名;同一目录内 stem 撞车的按 unique_name 加后缀。
    写入成功才把 stem 记进 stems。"""
    name = row.name
    if split_name(name)[1].lower() not in IMAGE_SUFFIXES:
        suffix = Path(row.file).suffix
        name = name[: NAME_LIMIT - len(suffix)] + suffix  # 先裁 stem,补上的扩展名不被 255 截掉
    name = unique_name(stems, name)
    path = _archive_path(folder, name)
    if path is None:
        logger.warning("export skipped sample %s: unsafe archive path for name %r", row.id, row.name)
        return None
    source = root / row.file
    if not source.is_file():
        return None
    stems.add(split_name(name)[0])
    archive.write(source, path)
    return path


def write_export(target: Path, root: Path, samples: list[TrainingSample], folders: dict[str, str]) -> int:
    """素材 + 同名 .txt 描述写成不压缩 ZIP。磁盘缺文件或路径不安全的跳过;返回写入的图片数。

    显示名不以图片扩展名结尾时补上存储文件的扩展名(.txt 按补后的 stem 配对);
    同一目录内 stem 撞车的按 unique_name 加后缀,保证包内不重名。"""
    written = 0
    taken: dict[str | None, set[str]] = {}
    with zipfile.ZipFile(target, "w", zipfile.ZIP_STORED) as archive:
        for row in samples:
            folder = folders.get(row.folder_id) if row.folder_id else None
            stems = taken.setdefault(folder, set())
            path = _export_image(archive, root, row, folder, stems)
            if path is None:
                continue
            stem = split_name(PurePosixPath(path).name)[0]
            written += 1
            if row.caption:
                caption_path = _archive_path(folder, stem + ".txt")
                if caption_path is None:
                    logger.warning("export skipped caption of sample %s: unsafe archive path", row.id)
                else:
                    archive.writestr(caption_path, row.caption.encode("utf-8"))
    return written


def write_edit_export(target: Path, root: Path, samples: list[TrainingSample], slot_count: int) -> int:
    """编辑数据集导出:输出图进 output/,第 n 路输入进 input_<n>/,根目录 metadata.json。

    图片沿用 _export_image 的名字规则与安全检查(文件夹不参与布局);metadata.json 只列
    allow_blank 口径可训练、且组内每张图都写进了包的组,行格式与训练用 metadata 相同,路径相对包根。
    返回写入的图片数。"""
    rows = [row for row in samples if row.slot is not None and 0 <= row.slot <= slot_count]
    views = [sample_view(row) for row in rows]
    paths: dict[str, str] = {}
    taken: dict[int, set[str]] = {}
    with zipfile.ZipFile(target, "w", zipfile.ZIP_STORED) as archive:
        for row in rows:
            folder = "output" if row.slot == 0 else f"input_{row.slot}"
            path = _export_image(archive, root, row, folder, taken.setdefault(row.slot, set()))
            if path is not None:
                paths[row.id] = path
        metadata = []
        for group in build_groups(views, slot_count):
            members = [group.output, *group.inputs]
            if not trainable(group, allow_blank=True) or any(m["id"] not in paths for m in members):
                continue
            metadata.append({"image": paths[group.output["id"]],
                             "edit_image": [paths[m["id"]] for m in group.inputs],
                             "prompt": group.output["caption"]})
        archive.writestr("metadata.json", json.dumps(metadata, ensure_ascii=False).encode("utf-8"))
    return len(paths)


async def caption_images(images: list[str], question: str, model: str) -> str:
    """多图反推:请求体同 understand.call_vllm,content 里按顺序放多张 image_url,最后是指令。

    非 200 抛 httpx.HTTPStatusError(上游正文只进日志,由调用方决定对外怎么说)。"""
    settings = get_settings()
    content = [{"type": "image_url", "image_url": {"url": url}} for url in images]
    if len(images) > 1:  # 告诉模型哪张是目标:输入在前、输出在最后
        question = f"前 {len(images) - 1} 张是输入图,最后一张是输出图。{question}"
    content.append({"type": "text", "text": question})
    async with httpx.AsyncClient(proxy=None) as client:
        resp = await client.post(
            f"{settings.VLLM_BASE_URL}/v1/chat/completions",
            json={"model": model, "messages": [{"role": "user", "content": content}]},
            timeout=120.0,
        )
        if resp.status_code != 200:
            logger.warning("VL backend %s returned %s: %s", settings.VLLM_BASE_URL, resp.status_code, resp.text[:200])
            raise httpx.HTTPStatusError(f"VL backend returned {resp.status_code}", request=resp.request, response=resp)
        return resp.json()["choices"][0]["message"]["content"]
