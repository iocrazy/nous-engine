import hashlib
import io
from datetime import datetime, timezone
from uuid import uuid4

import pytest
from PIL import Image
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker

from src.models.training import TrainingDataset, TrainingSample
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
    assert {"id": dataset_id, "name": "形状", "count": 2} in listed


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
