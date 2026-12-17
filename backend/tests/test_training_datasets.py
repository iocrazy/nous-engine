import io
from datetime import datetime, timezone
from uuid import uuid4

import pytest
from PIL import Image
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker

from src.models.training import TrainingDataset, TrainingSample
from src.services import training_datasets as ds
from src.services import training_studio as studio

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
