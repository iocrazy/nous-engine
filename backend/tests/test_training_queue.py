"""训练队列:暂停 / 继续 / 排序(GET /queue, POST /queue/pause|resume, PUT /queue/order)。"""
import asyncio
from contextlib import suppress
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker

from src.models.training import TrainingRun
from src.services import training_studio as studio

from .test_training_studio import create_sample, run_worker, setup_trainer

Q = "/api/v1/training/queue"
RUNS = "/api/v1/training/runs"


async def submit(client, dataset_id, sample_id, name):
    response = await client.post(RUNS, json={
        "name": name, "dataset_id": dataset_id, "sample_ids": [sample_id], "epochs": 1})
    assert response.status_code == 202, response.text
    return response.json()["id"]


def use_db(monkeypatch, db_session):
    monkeypatch.setattr(studio, "get_session_factory", lambda: async_sessionmaker(db_session.bind, expire_on_commit=False))


@pytest.mark.asyncio
async def test_queue_lists_waiting_runs_in_submit_order(db_client, tmp_path, monkeypatch):
    setup_trainer(tmp_path, monkeypatch)
    dataset_id, sample_id = await create_sample(db_client)
    a = await submit(db_client, dataset_id, sample_id, "A")
    b = await submit(db_client, dataset_id, sample_id, "B")
    assert (await db_client.get(Q)).json() == {"paused": False, "order": [a, b]}


@pytest.mark.asyncio
async def test_reorder_swaps_and_new_runs_still_go_last(db_client, tmp_path, monkeypatch):
    setup_trainer(tmp_path, monkeypatch)
    dataset_id, sample_id = await create_sample(db_client)
    a, b, c = [await submit(db_client, dataset_id, sample_id, name) for name in "ABC"]
    response = await db_client.put(f"{Q}/order", json={"ids": [c, a, b]})
    assert response.status_code == 200, response.text
    assert response.json()["order"] == [c, a, b]
    d = await submit(db_client, dataset_id, sample_id, "D")
    assert (await db_client.get(Q)).json()["order"] == [c, a, b, d]


@pytest.mark.asyncio
async def test_reorder_rejects_a_stale_or_bad_list(db_client, tmp_path, monkeypatch):
    setup_trainer(tmp_path, monkeypatch)
    dataset_id, sample_id = await create_sample(db_client)
    a = await submit(db_client, dataset_id, sample_id, "A")
    b = await submit(db_client, dataset_id, sample_id, "B")
    for ids in ([a], [a, b, uuid4().hex], [a, a]):
        assert (await db_client.put(f"{Q}/order", json={"ids": ids})).status_code == 409, ids
    await db_client.post(f"{RUNS}/{b}/cancel")  # 已取消的不在队列里
    assert (await db_client.put(f"{Q}/order", json={"ids": [b, a]})).status_code == 409
    assert (await db_client.put(f"{Q}/order", json={"ids": [a]})).json()["order"] == [a]


@pytest.mark.asyncio
async def test_old_rows_without_order_sort_by_creation_time(db_client, db_session, tmp_path, monkeypatch):
    setup_trainer(tmp_path, monkeypatch)
    dataset_id, sample_id = await create_sample(db_client)
    fresh = await submit(db_client, dataset_id, sample_id, "新")
    old = TrainingRun(id=uuid4().hex, dataset_id=dataset_id, name="旧", status="queued", spec={"kind": "samples"},
                      created_at=datetime.now(timezone.utc) - timedelta(hours=1))
    db_session.add(old)
    await db_session.commit()
    assert (await db_client.get(Q)).json()["order"] == [old.id, fresh]
    assert (await db_client.put(f"{Q}/order", json={"ids": [fresh, old.id]})).json()["order"] == [fresh, old.id]


@pytest.mark.asyncio
async def test_pause_is_kept_and_reported(db_client, tmp_path, monkeypatch):
    config = setup_trainer(tmp_path, monkeypatch)
    assert (await db_client.post(f"{Q}/pause")).json()["paused"] is True
    assert studio.queue_paused(config) and (await db_client.get(Q)).json()["paused"] is True
    assert (await db_client.post(f"{Q}/pause")).json()["paused"] is True  # 幂等
    assert (await db_client.post(f"{Q}/resume")).json()["paused"] is False
    assert (await db_client.post(f"{Q}/resume")).json()["paused"] is False
    assert not studio.queue_paused(config)


@pytest.mark.asyncio
async def test_paused_worker_starts_nothing_until_resumed(db_client, db_session, tmp_path, monkeypatch):
    config = setup_trainer(tmp_path, monkeypatch)
    use_db(monkeypatch, db_session)
    dataset_id, sample_id = await create_sample(db_client)
    await db_client.post(f"{Q}/pause")
    run_id = await submit(db_client, dataset_id, sample_id, "暂停中提交")
    worker = asyncio.create_task(studio.training_worker(config))
    try:
        await asyncio.sleep(2.5)  # 工作循环每 2 秒取一次
        assert (await db_client.get(f"{RUNS}/{run_id}")).json()["status"] == "queued"
    finally:
        worker.cancel()
        with suppress(asyncio.CancelledError):
            await worker
    await db_client.post(f"{Q}/resume")
    assert (await run_worker(db_client, config, run_id))["status"] == "completed"


@pytest.mark.asyncio
async def test_worker_follows_the_new_order(db_client, db_session, tmp_path, monkeypatch):
    config = setup_trainer(tmp_path, monkeypatch)
    use_db(monkeypatch, db_session)
    dataset_id, sample_id = await create_sample(db_client)
    a = await submit(db_client, dataset_id, sample_id, "A")
    b = await submit(db_client, dataset_id, sample_id, "B")
    await db_client.put(f"{Q}/order", json={"ids": [b, a]})
    await run_worker(db_client, config, b)
    assert (await db_client.get(f"{RUNS}/{a}")).json()["status"] in ("queued", "preparing", "running")


def test_alembic_revision_chains_after_tester_notes():
    from pathlib import Path
    source = (Path(__file__).resolve().parents[1] / "alembic" / "versions"
              / "20261219_e2b9d4c61f07_training_queue_order.py").read_text()
    assert 'revision = "e2b9d4c61f07"' in source and 'down_revision = "c7e4f1a92b30"' in source
    assert "ADD COLUMN IF NOT EXISTS queue_order DOUBLE PRECISION" in source
