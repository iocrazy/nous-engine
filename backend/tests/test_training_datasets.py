import hashlib
import io
import zipfile
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
from PIL import Image
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker

from src.api.routes import training_datasets as routes
from src.models.training import TrainingDataset, TrainingRun, TrainingSample
from src.services import training_datasets as ds

from .test_training_studio import setup_trainer

NOW = datetime(2026, 12, 17, tzinfo=timezone.utc)


def png(color: str = "#329988") -> bytes:
    content = io.BytesIO()
    Image.new("RGB", (64, 64), color).save(content, format="PNG")
    return content.getvalue()


def legacy(sample_id: str, name: str = "gallery-image", **extra) -> dict:
    return {"id": sample_id, "file": f"{sample_id}.png", "name": name, "caption": "",
            "origin": "gallery", "type": "image/png", "width": 64, "height": 64, **extra}


def test_unique_name_suffixes():
    assert ds.unique_name(set(), "a.jpg") == "a.jpg"
    assert ds.unique_name({"gallery-image"}, "gallery-image") == "gallery-image-2"
    assert ds.unique_name({"a", "a-2"}, "a.jpg") == "a-3.jpg"


def test_unique_name_stays_within_255_chars():
    name = "x" * 255
    result = ds.unique_name({name}, name)
    assert result == "x" * 253 + "-2" and len(result) == 255
    long_ext = "y" * 250 + ".png"
    result = ds.unique_name({"y" * 250}, long_ext)
    assert result.endswith("-2.png") and len(result) <= 255


def test_migration_expands_json_in_order():
    rows = ds.expand_samples("d" * 32, NOW, [
        {"id": "1" * 32, "file": "1.png", "name": "gallery-image", "caption": "x",
         "origin": "gallery", "type": "image/png", "width": 64, "height": 64},
        {"id": "2" * 32, "file": "2.png", "name": "gallery-image", "caption": "",
         "origin": "gallery", "type": "image/png", "width": 64, "height": 64,
         "caption_model": "m", "caption_instruction": "i"},
    ])
    assert [r["position"] for r in rows] == [0, 1]
    assert [r["name"] for r in rows] == ["gallery-image", "gallery-image-2"]
    assert [r["stem"] for r in rows] == ["gallery-image", "gallery-image-2"]
    assert rows[1]["caption_model"] == "m" and rows[0]["sha256"] is None
    assert rows[0]["dataset_id"] == "d" * 32 and rows[0]["created_at"] == NOW


@pytest.mark.asyncio
async def test_migrate_legacy_samples_is_idempotent(db_client, db_session, monkeypatch):
    monkeypatch.setattr(ds, "get_session_factory", lambda: async_sessionmaker(
        db_session.bind, expire_on_commit=False,
    ))
    dataset_id = uuid4().hex
    first, second = uuid4().hex, uuid4().hex
    db_session.add(TrainingDataset(id=dataset_id, name="旧数据", legacy_samples=[
        legacy(first, caption="一"), legacy(second, caption="二"),
    ]))
    await db_session.commit()

    assert await ds.migrate_legacy_samples() == 2
    assert await ds.migrate_legacy_samples() == 0

    body = (await db_client.get(f"/api/v1/training/datasets/{dataset_id}")).json()
    assert [s["id"] for s in body["samples"]] == [first, second]
    assert [s["name"] for s in body["samples"]] == ["gallery-image", "gallery-image-2"]
    assert [s["caption"] for s in body["samples"]] == ["一", "二"]
    async with async_sessionmaker(db_session.bind)() as check:
        data = await check.get(TrainingDataset, dataset_id)
        assert data.legacy_samples == []


@pytest.mark.asyncio
async def test_migrate_skips_ids_already_in_table(db_client, db_session, monkeypatch):
    monkeypatch.setattr(ds, "get_session_factory", lambda: async_sessionmaker(
        db_session.bind, expire_on_commit=False,
    ))
    dataset_id, first, second = uuid4().hex, uuid4().hex, uuid4().hex
    db_session.add(TrainingDataset(id=dataset_id, name="半途", legacy_samples=[legacy(first), legacy(second)]))
    await db_session.commit()
    db_session.add(TrainingSample(
        id=first, dataset_id=dataset_id, position=0, name="gallery-image", stem="gallery-image",
        file=f"{first}.png", caption="", origin="gallery", type="image/png", width=64, height=64,
        created_at=NOW,
    ))
    await db_session.commit()
    assert await ds.migrate_legacy_samples() == 1
    rows = (await db_session.scalars(select(TrainingSample).where(
        TrainingSample.dataset_id == dataset_id).order_by(TrainingSample.position))).all()
    assert [r.id for r in rows] == [first, second]
    assert rows[1].name == "gallery-image-2"


@pytest.mark.asyncio
async def test_get_dataset_shape_is_backward_compatible(db_client, tmp_path, monkeypatch):
    setup_trainer(tmp_path, monkeypatch)
    dataset_id = (await db_client.post("/api/v1/training/datasets", json={"name": "形状"})).json()["id"]
    for name, color in (("a.png", "#111111"), ("b.png", "#eeeeee")):
        response = await db_client.post(f"/api/v1/training/datasets/{dataset_id}/samples", files={
            "file": (name, png(color), "image/png"),
        })
        assert response.status_code == 201
    body = (await db_client.get(f"/api/v1/training/datasets/{dataset_id}")).json()
    assert [s["name"] for s in body["samples"]] == ["a.png", "b.png"]
    assert {"id", "file", "name", "caption", "origin", "type", "width", "height"} <= body["samples"][0].keys()
    assert [s["position"] for s in body["samples"]] == [0, 1]
    assert body["folders"] == []
    listed = (await db_client.get("/api/v1/training/datasets")).json()
    assert {"id": dataset_id, "name": "形状", "count": 2, "mode": "image", "slots": None} in listed


@pytest.mark.asyncio
async def test_upload_same_name_gets_suffix(db_client, tmp_path, monkeypatch):
    setup_trainer(tmp_path, monkeypatch)
    dataset_id = (await db_client.post("/api/v1/training/datasets", json={"name": "重名"})).json()["id"]
    names = []
    for color in ("#111111", "#222222", "#333333"):
        response = await db_client.post(f"/api/v1/training/datasets/{dataset_id}/samples", files={
            "file": ("gallery-image", png(color), "image/png"),
        }, data={"origin": "gallery"})
        assert response.status_code == 201
        names.append(response.json()["name"])
    assert names == ["gallery-image", "gallery-image-2", "gallery-image-3"]


BASE = "/api/v1/training/datasets"


async def make_dataset(client, tmp_path, monkeypatch, name="数据集") -> str:
    setup_trainer(tmp_path, monkeypatch)
    return (await client.post(BASE, json={"name": name})).json()["id"]


async def upload(client, dataset_id, content=None, name="a.png", **data):
    return await client.post(f"{BASE}/{dataset_id}/samples", files={
        "file": (name, content or png(), "image/png"),
    }, data=data)


@pytest.mark.asyncio
async def test_folder_crud_and_delete_keeps_samples(db_client, tmp_path, monkeypatch):
    dataset_id = await make_dataset(db_client, tmp_path, monkeypatch)
    created = await db_client.post(f"{BASE}/{dataset_id}/folders", json={"name": " 16_9 "})
    assert created.status_code == 201
    folder = created.json()
    assert folder["name"] == "16_9" and folder["count"] == 0
    assert (await db_client.post(f"{BASE}/{dataset_id}/folders", json={"name": "16_9"})).status_code == 409
    second = (await db_client.post(f"{BASE}/{dataset_id}/folders", json={"name": "1_1"})).json()

    uploaded = await upload(db_client, dataset_id, folder_id=folder["id"])
    assert uploaded.status_code == 201 and uploaded.json()["folder_id"] == folder["id"]
    body = (await db_client.get(f"{BASE}/{dataset_id}")).json()
    assert [(f["name"], f["count"]) for f in body["folders"]] == [("16_9", 1), ("1_1", 0)]

    renamed = await db_client.patch(f"{BASE}/{dataset_id}/folders/{folder['id']}", json={"name": "wide"})
    assert renamed.status_code == 200 and renamed.json()["name"] == "wide"
    clash = await db_client.patch(f"{BASE}/{dataset_id}/folders/{folder['id']}", json={"name": "1_1"})
    assert clash.status_code == 409
    assert (await db_client.patch(f"{BASE}/{dataset_id}/folders/{second['id']}", json={"name": "../x"})
            ).status_code == 422

    assert (await db_client.delete(f"{BASE}/{dataset_id}/folders/{folder['id']}")).status_code == 204
    body = (await db_client.get(f"{BASE}/{dataset_id}")).json()
    assert [f["name"] for f in body["folders"]] == ["1_1"]
    assert len(body["samples"]) == 1 and body["samples"][0]["folder_id"] is None
    assert (await db_client.delete(f"{BASE}/{dataset_id}/folders/{folder['id']}")).status_code == 404


@pytest.mark.asyncio
async def test_folder_name_rejects_path_parts(db_client, tmp_path, monkeypatch):
    dataset_id = await make_dataset(db_client, tmp_path, monkeypatch)
    for bad in ("a/b", "..", ".hidden", "a\\b", " ", "a..b"):
        response = await db_client.post(f"{BASE}/{dataset_id}/folders", json={"name": bad})
        assert response.status_code == 422, bad


@pytest.mark.asyncio
async def test_upload_folder_must_belong_to_dataset(db_client, tmp_path, monkeypatch):
    dataset_id = await make_dataset(db_client, tmp_path, monkeypatch)
    other = (await db_client.post(BASE, json={"name": "别的"})).json()["id"]
    foreign = (await db_client.post(f"{BASE}/{other}/folders", json={"name": "x"})).json()["id"]
    assert (await upload(db_client, dataset_id, folder_id=foreign)).status_code == 404
    assert (await upload(db_client, dataset_id, folder_id="nope")).status_code == 404
    assert (await db_client.get(f"{BASE}/{dataset_id}")).json()["samples"] == []


@pytest.mark.asyncio
async def test_upload_rejects_identical_content(db_client, tmp_path, monkeypatch):
    dataset_id = await make_dataset(db_client, tmp_path, monkeypatch)
    first = await upload(db_client, dataset_id, name="first.png")
    second = await upload(db_client, dataset_id, name="second.png")
    assert second.status_code == 409
    detail = second.json()["detail"]
    assert detail["duplicate_of"] == first.json()["id"]
    assert detail["message"] == "与已有素材「first.png」内容相同"
    assert len((await db_client.get(f"{BASE}/{dataset_id}")).json()["samples"]) == 1
    # 另一个数据集里允许同样的内容
    other = (await db_client.post(BASE, json={"name": "别的"})).json()["id"]
    assert (await upload(db_client, other)).status_code == 201


@pytest.mark.asyncio
async def test_upload_same_filename_gets_suffix_when_content_differs(db_client, tmp_path, monkeypatch):
    dataset_id = await make_dataset(db_client, tmp_path, monkeypatch)
    first = await upload(db_client, dataset_id, png("#111111"), name="gallery-image")
    second = await upload(db_client, dataset_id, png("#999999"), name="gallery-image")
    assert [first.status_code, second.status_code] == [201, 201]
    assert [first.json()["name"], second.json()["name"]] == ["gallery-image", "gallery-image-2"]


@pytest.mark.asyncio
async def test_upload_stores_fingerprint(db_client, db_session, tmp_path, monkeypatch):
    dataset_id = await make_dataset(db_client, tmp_path, monkeypatch)
    content = png("#abcdef")
    response = await upload(db_client, dataset_id, content)
    sample = response.json()
    row = await db_session.get(TrainingSample, sample["id"])
    path = ds_path(tmp_path, dataset_id, row.file)
    assert row.size == len(content) == sample["size"]
    assert row.sha256 == hashlib.sha256(content).hexdigest()
    assert row.dhash == ds.dhash(path) and len(row.dhash) == 16


def ds_path(tmp_path, dataset_id, file):
    from src.services import training_studio as studio
    return studio.settings().data / "datasets" / dataset_id / file


@pytest.mark.asyncio
async def test_upload_detects_duplicate_of_legacy_sample(db_client, db_session, tmp_path, monkeypatch):
    dataset_id = await make_dataset(db_client, tmp_path, monkeypatch)
    content = png("#445566")
    legacy_id = uuid4().hex
    target = ds_path(tmp_path, dataset_id, f"{legacy_id}.png")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)
    db_session.add(TrainingSample(
        id=legacy_id, dataset_id=dataset_id, position=0, name="old.png", stem="old", file=f"{legacy_id}.png",
        caption="", origin="upload", type="image/png", width=64, height=64, created_at=NOW))
    await db_session.commit()
    response = await upload(db_client, dataset_id, content, name="new.png")
    assert response.status_code == 409
    assert response.json()["detail"]["duplicate_of"] == legacy_id


@pytest.mark.asyncio
async def test_ensure_fingerprints_skips_missing_files(db_client, db_session, tmp_path, monkeypatch):
    dataset_id = await make_dataset(db_client, tmp_path, monkeypatch)
    present, gone = uuid4().hex, uuid4().hex
    root = ds_path(tmp_path, dataset_id, "").parent
    root.mkdir(parents=True, exist_ok=True)
    (root / f"{present}.png").write_bytes(png())
    for position, sid in enumerate((present, gone)):
        db_session.add(TrainingSample(
            id=sid, dataset_id=dataset_id, position=position, name=sid, stem=sid, file=f"{sid}.png",
            caption="", origin="upload", type="image/png", width=64, height=64, created_at=NOW))
    await db_session.commit()
    await ds.ensure_fingerprints(db_session, dataset_id, root)
    await ds.ensure_fingerprints(db_session, dataset_id, root)
    db_session.expire_all()
    good = await db_session.get(TrainingSample, present)
    bad = await db_session.get(TrainingSample, gone)
    assert good.sha256 and good.dhash and good.size == len(png())
    assert bad.sha256 is None and bad.dhash is None


def test_fingerprint_missing_file_returns_none(tmp_path):
    assert ds.fingerprint(tmp_path / "gone.png") is None


def test_fingerprint_undecodable_file_returns_none(tmp_path):
    broken = tmp_path / "broken.png"
    broken.write_bytes(b"not an image")
    assert ds.fingerprint(broken) is None


def test_fingerprint_and_dhash_values(tmp_path):
    path = tmp_path / "a.png"
    path.write_bytes(png())
    size, digest, bits = ds.fingerprint(path)
    assert size == len(png()) and digest == hashlib.sha256(png()).hexdigest()
    assert bits == ds.dhash(path) == "0000000000000000"  # 纯色图没有任何左亮右暗


def test_check_label():
    assert ds.check_label("  16_9 ") == "16_9"
    for bad in ("a/b", "a\\b", "..", ".x", "a..b", "", "   ", "x" * 121, "a\nb"):
        with pytest.raises(ValueError):
            ds.check_label(bad)


def test_dhash_pinned_value(tmp_path):
    """上半幅从亮到暗(每行 8 位全 1),下半幅从暗到亮(全 0);值被钉死,改算法必须显式改这里。"""
    image = Image.new("L", (64, 64))
    image.putdata([(255 - x * 4) if y < 32 else x * 4 for y in range(64) for x in range(64)])
    path = tmp_path / "gradient.png"
    image.save(path)
    assert ds.dhash(path) == "ffffffff00000000"


def test_rename_names():
    assert ds.rename_names(["x.jpg", "y.PNG"], "摄影_", 9, 3) == ["摄影_009.jpg", "摄影_010.PNG"]


def test_edit_caption_is_idempotent_for_prefix():
    assert ds.edit_caption("a cat", prefix="ohwx, ") == "ohwx, a cat"
    assert ds.edit_caption("ohwx, a cat", prefix="ohwx, ") == "ohwx, a cat"
    assert ds.edit_caption("a cat", find="cat", replace="dog", suffix=".") == "a dog."
    assert ds.edit_caption("a dog.", suffix=".") == "a dog."


async def seed(client, tmp_path, monkeypatch, count=3, names=None):
    """建数据集并上传 count 张不同颜色的图,返回 (dataset_id, [sample_id])。"""
    dataset_id = await make_dataset(client, tmp_path, monkeypatch)
    ids = []
    for i in range(count):
        name = names[i] if names else f"p{i + 1}.png"
        response = await upload(client, dataset_id, png(f"#{i * 40 + 10:02x}1020"), name=name, caption=f"c{i + 1}")
        assert response.status_code == 201
        ids.append(response.json()["id"])
    return dataset_id, ids


async def batch(client, dataset_id, **body):
    return await client.post(f"{BASE}/{dataset_id}/samples/batch", json=body)


async def current(client, dataset_id):
    return (await client.get(f"{BASE}/{dataset_id}")).json()["samples"]


@pytest.mark.asyncio
async def test_rename_batch_numbers_in_selection_order(db_client, tmp_path, monkeypatch):
    dataset_id, ids = await seed(db_client, tmp_path, monkeypatch)
    response = await batch(db_client, dataset_id, action="rename", sample_ids=[ids[1], ids[0]],
                           prefix="shot_", start=1, digits=2)
    assert response.status_code == 200 and response.json() == {"affected": 2}
    by_id = {s["id"]: s["name"] for s in await current(db_client, dataset_id)}
    assert by_id[ids[1]] == "shot_01.png" and by_id[ids[0]] == "shot_02.png" and by_id[ids[2]] == "p3.png"


@pytest.mark.asyncio
async def test_rename_rejects_path_prefix(db_client, tmp_path, monkeypatch):
    dataset_id, ids = await seed(db_client, tmp_path, monkeypatch, count=1)
    for bad in ("a/b", "..", ".x", "a\\b"):
        response = await batch(db_client, dataset_id, action="rename", sample_ids=ids, prefix=bad)
        assert response.status_code == 422, bad
    assert (await current(db_client, dataset_id))[0]["name"] == "p1.png"


@pytest.mark.asyncio
async def test_rename_conflict_changes_nothing(db_client, tmp_path, monkeypatch):
    dataset_id, ids = await seed(db_client, tmp_path, monkeypatch, names=["p1.png", "p2.png", "p3.png"])
    before = [(s["id"], s["name"]) for s in await current(db_client, dataset_id)]
    # 选中前两张改成 p3、p4:p3 与未选中的第三张冲突
    response = await batch(db_client, dataset_id, action="rename", sample_ids=ids[:2], prefix="p", start=3)
    assert response.status_code == 409
    detail = response.json()["detail"]
    assert detail["conflicts"] == ["p3.png"] and detail["message"]
    assert [(s["id"], s["name"]) for s in await current(db_client, dataset_id)] == before


@pytest.mark.asyncio
async def test_rename_within_selection_can_swap_names(db_client, tmp_path, monkeypatch):
    dataset_id, ids = await seed(db_client, tmp_path, monkeypatch, count=2, names=["p1.png", "p2.png"])
    response = await batch(db_client, dataset_id, action="rename", sample_ids=[ids[1], ids[0]], prefix="p")
    assert response.status_code == 200
    by_id = {s["id"]: s["name"] for s in await current(db_client, dataset_id)}
    assert by_id[ids[1]] == "p1.png" and by_id[ids[0]] == "p2.png"


@pytest.mark.asyncio
async def test_rename_generated_names_and_collision_helper(db_client, tmp_path, monkeypatch):
    dataset_id, ids = await seed(db_client, tmp_path, monkeypatch, count=2, names=["a.jpg", "b.png"])
    response = await batch(db_client, dataset_id, action="rename", sample_ids=ids, prefix="p", start=1)
    assert response.status_code == 200  # p1.jpg / p2.png 不冲突
    # 编号不同就撞不出来;同 stem 不同扩展名的碰撞靠服务函数识别
    assert ds.colliding_names(["p1.jpg", "p1.png"]) == ["p1.jpg", "p1.png"]
    assert ds.colliding_names(["p1.jpg", "p2.png"]) == []


@pytest.mark.asyncio
async def test_move_to_folder_and_back(db_client, tmp_path, monkeypatch):
    dataset_id, ids = await seed(db_client, tmp_path, monkeypatch, count=2)
    folder = (await db_client.post(f"{BASE}/{dataset_id}/folders", json={"name": "wide"})).json()["id"]
    assert (await batch(db_client, dataset_id, action="move", sample_ids=ids, folder_id=folder)).json() == {"affected": 2}
    assert {s["folder_id"] for s in await current(db_client, dataset_id)} == {folder}
    assert (await batch(db_client, dataset_id, action="move", sample_ids=ids[:1], folder_id=None)).status_code == 200
    assert [s["folder_id"] for s in await current(db_client, dataset_id)] == [None, folder]
    other = (await db_client.post(BASE, json={"name": "别的"})).json()["id"]
    foreign = (await db_client.post(f"{BASE}/{other}/folders", json={"name": "x"})).json()["id"]
    assert (await batch(db_client, dataset_id, action="move", sample_ids=ids, folder_id=foreign)).status_code == 404


@pytest.mark.asyncio
async def test_delete_keeps_file_referenced_by_run(db_client, db_session, tmp_path, monkeypatch):
    dataset_id, ids = await seed(db_client, tmp_path, monkeypatch, count=2)
    before = await current(db_client, dataset_id)
    kept, gone = before[0], before[1]
    run = await db_client.post("/api/v1/training/runs", json={
        "name": "训练", "dataset_id": dataset_id, "sample_ids": [kept["id"]]})
    assert run.status_code == 202
    run_id = run.json()["id"]
    assert (await db_client.post(f"/api/v1/training/runs/{run_id}/cancel")).json()["status"] == "cancelled"
    snapshot = (await db_session.get(TrainingRun, run_id)).spec["samples"]
    assert [item["id"] for item in snapshot] == [kept["id"]]

    response = await batch(db_client, dataset_id, action="delete", sample_ids=[kept["id"], gone["id"]])
    assert response.json() == {"affected": 2}
    assert await current(db_client, dataset_id) == []
    assert ds_path(tmp_path, dataset_id, kept["file"]).is_file()
    assert not ds_path(tmp_path, dataset_id, gone["file"]).exists()

    retried = await db_client.post(f"/api/v1/training/runs/{run_id}/retry")
    assert retried.status_code == 202
    db_session.expire_all()
    assert (await db_session.get(TrainingRun, retried.json()["id"])).spec["samples"] == snapshot


@pytest.mark.asyncio
async def test_delete_unreferenced_removes_file(db_client, tmp_path, monkeypatch):
    dataset_id, ids = await seed(db_client, tmp_path, monkeypatch, count=2)
    file = (await current(db_client, dataset_id))[0]["file"]
    assert ds_path(tmp_path, dataset_id, file).is_file()
    assert (await batch(db_client, dataset_id, action="delete", sample_ids=ids[:1])).json() == {"affected": 1}
    assert not ds_path(tmp_path, dataset_id, file).exists()
    assert [s["id"] for s in await current(db_client, dataset_id)] == ids[1:]
    # 文件已丢失也能删
    file = (await current(db_client, dataset_id))[0]["file"]
    ds_path(tmp_path, dataset_id, file).unlink()
    assert (await batch(db_client, dataset_id, action="delete", sample_ids=ids[1:])).status_code == 200


@pytest.mark.asyncio
async def test_referenced_files_counts_every_run_and_skips_previews(db_client, db_session, tmp_path, monkeypatch):
    dataset_id = await make_dataset(db_client, tmp_path, monkeypatch)
    db_session.add_all([
        TrainingRun(id=uuid4().hex, dataset_id=dataset_id, name="a", status="completed",
                    spec={"samples": [{"id": "1", "file": "1.png", "name": "n", "caption": ""}]}),
        TrainingRun(id=uuid4().hex, dataset_id=dataset_id, name="b", status="running",
                    spec={"samples": [{"id": "2", "file": "2.png", "name": "n", "caption": ""}]}),
        TrainingRun(id=uuid4().hex, dataset_id=dataset_id, name="c", status="queued", spec={"kind": "preview"}),
    ])
    await db_session.commit()
    assert await ds.referenced_files(db_session, dataset_id) == {"1.png", "2.png"}


@pytest.mark.asyncio
async def test_reorder_requires_full_permutation(db_client, tmp_path, monkeypatch):
    dataset_id, ids = await seed(db_client, tmp_path, monkeypatch)
    response = await batch(db_client, dataset_id, action="reorder", sample_ids=[ids[2], ids[0], ids[1]])
    assert response.status_code == 200 and response.json() == {"affected": 3}
    assert [s["id"] for s in await current(db_client, dataset_id)] == [ids[2], ids[0], ids[1]]
    stale = await batch(db_client, dataset_id, action="reorder", sample_ids=[ids[1], ids[0]])
    assert stale.status_code == 409
    assert stale.json()["error"]["message"] == "素材列表已变化,请刷新后重试"
    assert [s["id"] for s in await current(db_client, dataset_id)] == [ids[2], ids[0], ids[1]]


@pytest.mark.asyncio
async def test_caption_edit_applies_and_clears_error(db_client, db_session, tmp_path, monkeypatch):
    dataset_id, ids = await seed(db_client, tmp_path, monkeypatch, count=2)
    row = await db_session.get(TrainingSample, ids[0])
    row.caption_error = "boom"
    await db_session.commit()
    response = await batch(db_client, dataset_id, action="caption_edit", sample_ids=ids[:1],
                           prefix="ohwx, ", find="c1", replace="cat")
    assert response.json() == {"affected": 1}
    samples = await current(db_client, dataset_id)
    assert [s["caption"] for s in samples] == ["ohwx, cat", "c2"]
    assert [s["caption_error"] for s in samples] == [None, None]
    for bad in ({}, {"replace": "x"}):
        assert (await batch(db_client, dataset_id, action="caption_edit", sample_ids=ids, **bad)).status_code == 422


@pytest.mark.asyncio
async def test_caption_edit_too_long_rejects_whole_batch(db_client, tmp_path, monkeypatch):
    dataset_id, ids = await seed(db_client, tmp_path, monkeypatch, count=2)
    for sample_id in ids[1:]:
        long = await db_client.patch(f"{BASE}/{dataset_id}/samples/{sample_id}", json={"caption": "x" * 7900})
        assert long.status_code == 200
    response = await batch(db_client, dataset_id, action="caption_edit", sample_ids=ids, suffix="y" * 200)
    assert response.status_code == 422
    assert [s["caption"] for s in await current(db_client, dataset_id)] == ["c1", "x" * 7900]


@pytest.mark.asyncio
async def test_batch_rejects_foreign_sample_id(db_client, tmp_path, monkeypatch):
    dataset_id, ids = await seed(db_client, tmp_path, monkeypatch, count=1)
    other = (await db_client.post(BASE, json={"name": "别的"})).json()["id"]
    foreign = (await upload(db_client, other)).json()["id"]
    for sample_ids in ([foreign], [ids[0], foreign], [ids[0], ids[0]], ["nope"]):
        response = await batch(db_client, dataset_id, action="delete", sample_ids=sample_ids)
        assert response.status_code == 422, sample_ids
    assert len(await current(db_client, dataset_id)) == 1
    assert len(await current(db_client, other)) == 1
    assert (await batch(db_client, "0" * 32, action="delete", sample_ids=ids)).status_code == 404


@pytest.mark.asyncio
async def test_run_with_deleted_sample_is_rejected(db_client, tmp_path, monkeypatch):
    dataset_id, ids = await seed(db_client, tmp_path, monkeypatch, count=2)
    assert (await batch(db_client, dataset_id, action="delete", sample_ids=ids[:1])).status_code == 200
    response = await db_client.post("/api/v1/training/runs", json={
        "name": "训练", "dataset_id": dataset_id, "sample_ids": ids})
    assert response.status_code == 422



@pytest.mark.asyncio
async def test_create_run_probes_environment_before_taking_locks(db_client, db_session, tmp_path, monkeypatch):
    from sqlalchemy import text

    from src.services import training_studio as studio
    dataset_id, ids = await seed(db_client, tmp_path, monkeypatch, count=1)
    real = studio.preflight
    seen = []

    async def probe(*args, **kwargs):
        # 探测进行中另开连接:数据集行与素材行都必须还能 NOWAIT 加锁,说明 create_run 此刻不持锁
        async with async_sessionmaker(db_session.bind)() as other:
            await other.execute(text("SET LOCAL lock_timeout = '1s'"))
            await other.execute(text("SELECT 1 FROM training_datasets WHERE id = :id FOR UPDATE NOWAIT"),
                                {"id": dataset_id})
            await other.execute(text("SELECT 1 FROM training_samples WHERE dataset_id = :id FOR UPDATE NOWAIT"),
                                {"id": dataset_id})
            seen.append(True)
            await other.rollback()
        return await real(*args, **kwargs)

    monkeypatch.setattr(studio, "preflight", probe)
    response = await db_client.post("/api/v1/training/runs", json={
        "name": "训练", "dataset_id": dataset_id, "sample_ids": ids})
    assert response.status_code == 202 and seen == [True]


def test_similar_groups():
    assert ds.similar_groups({"a": "0" * 16, "b": "0" * 15 + "3", "c": "f" * 16}) == [["a", "b"]]
    assert ds.similar_groups({"a": "0" * 16, "c": "f" * 16}) == []


def test_similar_groups_connects_chains_in_input_order():
    # a-b、b-c 各 4 位,a-c 8 位(超阈值):靠 b 连成一组;组按首个成员的输入顺序
    hashes = {"d": "f" * 16, "a": "0" * 16, "b": "0" * 15 + "f", "c": "0" * 14 + "ff", "e": "f" * 15 + "e"}
    assert ds.similar_groups(hashes) == [["d", "e"], ["a", "b", "c"]]


@pytest.mark.asyncio
async def test_duplicates_groups_similar_images_and_backfills(db_client, db_session, tmp_path, monkeypatch):
    dataset_id, ids = await seed(db_client, tmp_path, monkeypatch, count=3)
    near = io.BytesIO()
    Image.new("RGB", (64, 64), "#0b1020").save(near, format="PNG")  # 与 p1(#0a1020)几乎相同
    row = await db_session.get(TrainingSample, ids[2])
    (tmp_path / "storage" / "datasets" / dataset_id / row.file).write_bytes(near.getvalue())
    row.sha256 = row.dhash = None  # 模拟没有指纹的一期素材
    await db_session.commit()
    response = await db_client.get(f"{BASE}/{dataset_id}/duplicates")
    assert response.status_code == 200
    groups = response.json()["groups"]
    assert groups == [ids]  # 纯色图 dHash 全为 0,同属一组,且按 position 排序
    await db_session.refresh(row)
    assert row.dhash is not None  # 回填已提交


@pytest.mark.asyncio
async def test_duplicates_skips_missing_file(db_client, db_session, tmp_path, monkeypatch):
    dataset_id, ids = await seed(db_client, tmp_path, monkeypatch, count=2)
    row = await db_session.get(TrainingSample, ids[0])
    row.sha256 = row.dhash = None
    await db_session.commit()
    (tmp_path / "storage" / "datasets" / dataset_id / row.file).unlink()
    response = await db_client.get(f"{BASE}/{dataset_id}/duplicates")
    assert response.status_code == 200
    assert response.json() == {"groups": []}
    assert (await db_client.get(f"{BASE}/nope/duplicates")).status_code == 404


async def exported_names(client, dataset_id) -> list[str]:
    response = await client.get(f"{BASE}/{dataset_id}/export")
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/zip"
    return sorted(zipfile.ZipFile(io.BytesIO(response.content)).namelist())


@pytest.mark.asyncio
async def test_export_layout(db_client, tmp_path, monkeypatch):
    dataset_id, ids = await seed(db_client, tmp_path, monkeypatch, count=2, names=["a.png", "b.png"])
    folder = (await db_client.post(f"{BASE}/{dataset_id}/folders", json={"name": "16_9"})).json()["id"]
    await batch(db_client, dataset_id, action="move", sample_ids=ids[:1], folder_id=folder)
    await db_client.patch(f"{BASE}/{dataset_id}/samples/{ids[1]}", json={"caption": ""})
    response = await db_client.get(f"{BASE}/{dataset_id}/export")
    assert "attachment" in response.headers["content-disposition"] and ".zip" in response.headers["content-disposition"]
    archive = zipfile.ZipFile(io.BytesIO(response.content))
    assert sorted(archive.namelist()) == ["16_9/a.png", "16_9/a.txt", "b.png"]
    assert archive.read("16_9/a.txt").decode() == "c1"
    assert list((tmp_path / "storage" / "tmp").glob("*")) == []  # 临时文件已清理


@pytest.mark.asyncio
async def test_export_skips_missing_file(db_client, tmp_path, monkeypatch):
    dataset_id, ids = await seed(db_client, tmp_path, monkeypatch, count=2, names=["a.png", "b.png"])
    row = (await current(db_client, dataset_id))[0]
    (tmp_path / "storage" / "datasets" / dataset_id / row["file"]).unlink()
    assert await exported_names(db_client, dataset_id) == ["b.png", "b.txt"]


def test_write_export_skips_unsafe_paths(tmp_path):
    (tmp_path / "x.png").write_bytes(b"1")
    rows = [TrainingSample(id="1", dataset_id="d", name="../evil.png", file="x.png", caption="c", folder_id=None),
            TrainingSample(id="2", dataset_id="d", name="ok.png", file="x.png", caption="", folder_id=None)]
    target = tmp_path / "out.zip"
    assert ds.write_export(target, tmp_path, rows, {}) == 1
    assert zipfile.ZipFile(target).namelist() == ["ok.png"]


async def caption_setup(client, tmp_path, monkeypatch, model):
    dataset_id, ids = await seed(client, tmp_path, monkeypatch, count=1)
    await client.patch(f"{BASE}/{dataset_id}/samples/{ids[0]}", json={"caption": ""})
    monkeypatch.setenv("NOUS_TRAINING_CAPTION_MODEL", "vision-test")
    monkeypatch.setattr(routes, "caption_service", AsyncMock(return_value=SimpleNamespace(name="vision-test")))
    monkeypatch.setattr(routes, "caption_with_service", model)
    return dataset_id, ids[0], f"{BASE}/{dataset_id}/samples/{ids[0]}/caption"


@pytest.mark.asyncio
async def test_caption_failure_is_recorded_and_cleared(db_client, tmp_path, monkeypatch):
    model = AsyncMock(side_effect=httpx.ConnectError("down"))
    dataset_id, _, path = await caption_setup(db_client, tmp_path, monkeypatch, model)
    assert (await db_client.post(path, json={"instruction": "描述"})).status_code == 502
    assert (await current(db_client, dataset_id))[0]["caption_error"] == "视觉标注失败"
    model.side_effect = None
    model.return_value = "   "
    assert (await db_client.post(path, json={"instruction": "描述"})).status_code == 502
    assert (await current(db_client, dataset_id))[0]["caption_error"] == "视觉模型未返回有效描述"
    model.return_value = "一只猫"
    assert (await db_client.post(path, json={"instruction": "描述"})).json() == {"state": "saved"}
    sample = (await current(db_client, dataset_id))[0]
    assert sample["caption_error"] is None and sample["caption"] == "一只猫"


@pytest.mark.asyncio
async def test_caption_after_delete_returns_404(db_client, db_session, tmp_path, monkeypatch):
    async def vanish(*_args):
        await db_session.execute(TrainingSample.__table__.delete().where(TrainingSample.id == sample_id))
        await db_session.commit()
        raise httpx.ConnectError("down")

    dataset_id, sample_id, path = await caption_setup(db_client, tmp_path, monkeypatch, AsyncMock(side_effect=vanish))
    assert (await db_client.post(path, json={"instruction": "描述"})).status_code == 404
    assert await db_session.scalar(select(TrainingSample).where(TrainingSample.id == sample_id)) is None


@pytest.mark.asyncio
async def test_duplicates_skips_hashed_sample_whose_file_is_gone(db_client, tmp_path, monkeypatch):
    dataset_id, ids = await seed(db_client, tmp_path, monkeypatch, count=3)
    assert (await db_client.get(f"{BASE}/{dataset_id}/duplicates")).json() == {"groups": [ids]}
    lost = (await current(db_client, dataset_id))[2]
    (tmp_path / "storage" / "datasets" / dataset_id / lost["file"]).unlink()  # 指纹还在库里
    response = await db_client.get(f"{BASE}/{dataset_id}/duplicates")
    assert response.status_code == 200
    assert response.json() == {"groups": [ids[:2]]}


def test_unique_name_with_extension_longer_than_limit():
    long_ext = "a." + "y" * 300
    result = ds.unique_name({"a"}, long_ext)
    assert len(result) <= ds.NAME_LIMIT and ds.split_name(result)[0] not in {"a"}
    taken = {"a", ds.split_name(result)[0]}
    again = ds.unique_name(taken, long_ext)
    assert len(again) <= ds.NAME_LIMIT and ds.split_name(again)[0] not in taken


@pytest.mark.asyncio
async def test_migrate_one_bad_dataset_does_not_stop_others(db_client, db_session, monkeypatch):
    monkeypatch.setattr(ds, "get_session_factory", lambda: async_sessionmaker(
        db_session.bind, expire_on_commit=False,
    ))
    good, bad, sample = uuid4().hex, uuid4().hex, uuid4().hex
    broken = legacy(uuid4().hex)
    del broken["name"]
    db_session.add_all([
        TrainingDataset(id=bad, name="坏", legacy_samples=[broken]),
        TrainingDataset(id=good, name="好", legacy_samples=[legacy(sample)]),
    ])
    await db_session.commit()
    assert await ds.migrate_legacy_samples() == 1
    async with async_sessionmaker(db_session.bind)() as check:
        assert (await check.get(TrainingDataset, good)).legacy_samples == []
        assert (await check.get(TrainingDataset, bad)).legacy_samples == [broken]
        ids = list(await check.scalars(select(TrainingSample.id).where(TrainingSample.dataset_id.in_([good, bad]))))
        assert ids == [sample]


@pytest.mark.asyncio
async def test_micro_migrations_failure_keeps_earlier_work(db_session):
    from sqlalchemy import text

    from src.api.main import _run_micro_migrations
    async with db_session.bind.connect() as conn:
        async with conn.begin():
            await conn.execute(text("CREATE TEMP TABLE mm_probe (id int)"))
            await _run_micro_migrations(conn, (
                "ALTER TABLE no_such_table_xyz ADD COLUMN x int",
                "ALTER TABLE mm_probe ADD COLUMN y int",
            ))
            columns = (await conn.execute(text(
                "SELECT column_name FROM information_schema.columns WHERE table_name = 'mm_probe' ORDER BY 1"
            ))).scalars().all()
        assert columns == ["id", "y"]


@pytest.mark.asyncio
async def test_caption_upstream_http_error_is_recorded(db_client, tmp_path, monkeypatch):
    from fastapi import HTTPException

    model = AsyncMock(side_effect=HTTPException(502, "upstream said no"))
    dataset_id, _, path = await caption_setup(db_client, tmp_path, monkeypatch, model)
    response = await db_client.post(path, json={"instruction": "描述"})
    assert response.status_code == 502
    assert response.json()["error"]["message"] == "视觉标注失败"
    assert (await current(db_client, dataset_id))[0]["caption_error"] == "视觉标注失败"


@pytest.mark.asyncio
async def test_caption_patch_clears_error(db_client, db_session, tmp_path, monkeypatch):
    dataset_id, ids = await seed(db_client, tmp_path, monkeypatch, count=1)
    row = await db_session.get(TrainingSample, ids[0])
    row.caption_error = "boom"
    await db_session.commit()
    response = await db_client.patch(f"{BASE}/{dataset_id}/samples/{ids[0]}", json={"caption": "新描述"})
    assert response.status_code == 200 and response.json()["caption_error"] is None
    assert (await current(db_client, dataset_id))[0]["caption_error"] is None


@pytest.mark.asyncio
async def test_sample_view_has_created_at(db_client, tmp_path, monkeypatch):
    dataset_id, _ = await seed(db_client, tmp_path, monkeypatch, count=1)
    value = (await current(db_client, dataset_id))[0]["created_at"]
    assert datetime.fromisoformat(value).tzinfo is not None


def test_write_export_appends_stored_suffix_and_allows_double_dots(tmp_path):
    (tmp_path / "x.png").write_bytes(b"1")
    rows = [TrainingSample(id="1", dataset_id="d", name="gallery-image", file="x.png", caption="c", folder_id=None),
            TrainingSample(id="2", dataset_id="d", name="a..b.png", file="x.png", caption="", folder_id=None)]
    target = tmp_path / "out.zip"
    assert ds.write_export(target, tmp_path, rows, {}) == 2
    archive = zipfile.ZipFile(target)
    assert sorted(archive.namelist()) == ["a..b.png", "gallery-image.png", "gallery-image.txt"]
    assert archive.read("gallery-image.txt").decode() == "c"


def test_write_export_keeps_archive_names_unique(tmp_path):
    (tmp_path / "x.png").write_bytes(b"1")
    rows = [TrainingSample(id="1", dataset_id="d", name="photo.v2", file="x.png", caption="a", folder_id=None),
            TrainingSample(id="2", dataset_id="d", name="photo.v2.png", file="x.png", caption="b", folder_id=None)]
    target = tmp_path / "out.zip"
    assert ds.write_export(target, tmp_path, rows, {}) == 2
    names = zipfile.ZipFile(target).namelist()
    assert len(names) == len(set(names)) == 4
    assert sorted(names) == ["photo.v2-2.png", "photo.v2-2.txt", "photo.v2.png", "photo.v2.txt"]


def test_prune_stale_exports(tmp_path):
    import os
    import time

    old, fresh, other = tmp_path / "old.zip", tmp_path / "fresh.zip", tmp_path / "old.txt"
    for path in (old, fresh, other):
        path.write_bytes(b"x")
    stale = time.time() - 2 * 3600
    os.utime(old, (stale, stale))
    os.utime(other, (stale, stale))
    ds.prune_stale_exports(tmp_path)
    assert not old.exists() and fresh.exists() and other.exists()
    ds.prune_stale_exports(tmp_path / "missing")  # 目录不存在也不抛


@pytest.mark.asyncio
async def test_create_run_keeps_sample_ids_order(db_client, db_session, tmp_path, monkeypatch):
    dataset_id, ids = await seed(db_client, tmp_path, monkeypatch, count=3)
    order = [ids[2], ids[0], ids[1]]
    run = await db_client.post("/api/v1/training/runs", json={
        "name": "训练", "dataset_id": dataset_id, "sample_ids": order})
    assert run.status_code == 202
    spec = (await db_session.get(TrainingRun, run.json()["id"])).spec
    assert [item["id"] for item in spec["samples"]] == order


def test_write_export_rejects_backslash_paths(tmp_path):
    (tmp_path / "x.png").write_bytes(b"1")
    rows = [TrainingSample(id="1", dataset_id="d", name="..\\..\\x.png", file="x.png", caption="c", folder_id=None),
            TrainingSample(id="2", dataset_id="d", name="a..b.png", file="x.png", caption="", folder_id=None)]
    target = tmp_path / "out.zip"
    assert ds.write_export(target, tmp_path, rows, {}) == 1
    assert zipfile.ZipFile(target).namelist() == ["a..b.png"]


def test_write_export_long_extensionless_name_keeps_suffix(tmp_path):
    (tmp_path / "x.png").write_bytes(b"1")
    rows = [TrainingSample(id="1", dataset_id="d", name="n" * 255, file="x.png", caption="c", folder_id=None)]
    target = tmp_path / "out.zip"
    assert ds.write_export(target, tmp_path, rows, {}) == 1
    names = zipfile.ZipFile(target).namelist()
    image = next(name for name in names if not name.endswith(".txt"))
    caption = next(name for name in names if name.endswith(".txt"))
    assert image.endswith(".png") and len(image) <= 255
    assert ds.split_name(caption)[0] == ds.split_name(image)[0]
