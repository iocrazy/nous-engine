
import asyncio
import json
import sys
from contextlib import suppress
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from PIL import Image
from sqlalchemy.ext.asyncio import async_sessionmaker

from src.models.training import TrainingRun
from src.services import training_sample_sheet
from src.services import training_studio as studio

from .test_training_studio import create_sample, run_worker, setup_trainer

LEGACY_SPEC = {
    "epochs": 2, "repeat": 3, "rank": 16, "learning_rate": 0.0002, "max_pixels": 1048576,
    "save_steps": 100, "samples": [{"file": "a.png", "caption": "x"}],
}


def command(tmp_path, spec):
    config = studio.TrainingConfig(tmp_path / "storage", tmp_path / "DiffSynth-Studio", tmp_path / "models", "GPU-test")
    return studio.training_command(config, tmp_path / "model", tmp_path / "dataset", tmp_path / "out", spec)


def expected_phase_one(tmp_path):
    model = tmp_path / "model"
    weights = [
        [str(model / "transformer" / f"diffusion_pytorch_model-0000{i}-of-00002.safetensors") for i in (1, 2)],
        [str(model / "text_encoder" / f"model-0000{i}-of-00004.safetensors") for i in (1, 2, 3, 4)],
        str(model / "vae/diffusion_pytorch_model.safetensors"),
    ]
    return [
        str(tmp_path / "DiffSynth-Studio/.venv/bin/python"),
        str(tmp_path / "DiffSynth-Studio/examples/qwen_image_21/model_training/train.py"),
        "--dataset_base_path", str(tmp_path / "dataset"),
        "--dataset_metadata_path", str(tmp_path / "out/metadata.json"),
        "--data_file_keys", "image", "--model_paths", json.dumps(weights),
        "--processor_path", str(model / "processor"), "--output_path", str(tmp_path / "out"),
        "--max_pixels", "1048576", "--dataset_repeat", "3", "--num_epochs", "2", "--learning_rate", "0.0002",
        "--lora_rank", "16", "--remove_prefix_in_ckpt", "pipe.dit.", "--lora_base_model", "dit",
        "--lora_target_modules", "", "--use_gradient_checkpointing", "--enable_csv_log", "--save_steps", "100",
    ]


def test_legacy_spec_command_is_unchanged(tmp_path):
    assert command(tmp_path, LEGACY_SPEC) == expected_phase_one(tmp_path)


def test_default_valued_new_params_append_nothing(tmp_path):
    spec = {**LEGACY_SPEC, "gradient_accumulation_steps": 1, "height": None, "width": None, "min_pixels": None,
            "warm_up_steps": 5, "weight_decay": 0.01, "gradient_checkpointing_offload": False,
            "model_cpu_offload": False, "trainer": "diffsynth"}
    assert command(tmp_path, spec) == expected_phase_one(tmp_path)


def test_new_params_map_to_flags(tmp_path):
    spec = {**LEGACY_SPEC, "gradient_accumulation_steps": 4, "height": 1024, "width": 768,
            "warm_up_steps": 0, "weight_decay": 0.0, "gradient_checkpointing_offload": True,
            "model_cpu_offload": True}
    argv = command(tmp_path, spec)
    assert argv[argv.index("--gradient_accumulation_steps") + 1] == "4"
    assert argv[argv.index("--height") + 1] == "1024" and argv[argv.index("--width") + 1] == "768"
    assert "--max_pixels" not in argv
    assert argv[argv.index("--warm_up_steps") + 1] == "0" and argv[argv.index("--weight_decay") + 1] == "0.0"
    assert "--use_gradient_checkpointing_offload" in argv and "--enable_model_cpu_offload" in argv


def test_min_pixels_maps_to_flag_with_max_pixels(tmp_path):
    argv = command(tmp_path, {**LEGACY_SPEC, "min_pixels": 262144})
    assert argv[argv.index("--min_pixels") + 1] == "262144"
    assert argv[argv.index("--max_pixels") + 1] == "1048576"


def test_total_steps_ignores_accumulation():
    spec = {"samples": [0] * 10, "repeat": 3, "epochs": 2}
    assert studio.total_steps(spec) == 60
    assert studio.total_steps({**spec, "gradient_accumulation_steps": 8}) == 60


@pytest.mark.asyncio
@pytest.mark.parametrize("extra", [
    {"height": 1024}, {"width": 1024}, {"height": 1000, "width": 1024},
    {"height": 1024, "width": 1024, "min_pixels": 65536},
    {"min_pixels": 2_000_000},
])
async def test_run_rejects_bad_resolution(db_client, tmp_path, monkeypatch, extra):
    setup_trainer(tmp_path, monkeypatch)
    dataset_id, sample_id = await create_sample(db_client)
    response = await db_client.post("/api/v1/training/runs", json={
        "name": "分辨率", "dataset_id": dataset_id, "sample_ids": [sample_id], **extra,
    })
    assert response.status_code == 422, response.text


@pytest.mark.asyncio
async def test_run_spec_records_trainer_and_new_params(db_client, db_session, tmp_path, monkeypatch):
    setup_trainer(tmp_path, monkeypatch)
    dataset_id, sample_id = await create_sample(db_client)
    response = await db_client.post("/api/v1/training/runs", json={
        "name": "新参数", "dataset_id": dataset_id, "sample_ids": [sample_id], "epochs": 2, "repeat": 3,
        "gradient_accumulation_steps": 4, "height": 1024, "width": 768, "model_cpu_offload": True,
    })
    assert response.status_code == 202, response.text
    assert response.json()["total_steps"] == 6
    run = await db_session.get(TrainingRun, response.json()["id"])
    assert run.spec["trainer"] == "diffsynth"
    assert run.spec["gradient_accumulation_steps"] == 4
    assert (run.spec["height"], run.spec["width"]) == (1024, 768)
    assert run.spec["model_cpu_offload"] is True
    assert run.spec["warm_up_steps"] == 5


@pytest.mark.asyncio
async def test_preflight_reports_trainer(tmp_path):
    config = studio.TrainingConfig(tmp_path / "storage", None, None, "bad")
    assert (await studio.preflight(config))["trainer"] == "diffsynth"


async def seed_source(db_session, config, dataset_id, *, status="completed", rank=32, mode=None, kind=None,
                      checkpoint="epoch-0.safetensors"):
    spec = {"epochs": 1, "repeat": 1, "rank": rank, "samples": [{"file": "a.png", "caption": "x"}]}
    if mode:
        spec["mode"] = mode
    if kind:
        spec["kind"] = kind
    source = TrainingRun(id=uuid4().hex, dataset_id=dataset_id, name="源任务", status=status, spec=spec)
    db_session.add(source)
    await db_session.commit()
    if checkpoint:
        directory = config.data / "runs" / source.id
        directory.mkdir(parents=True)
        (directory / checkpoint).write_bytes(b"lora")
    return source.id


async def resume_post(client, dataset_id, sample_id, **extra):
    return await client.post("/api/v1/training/runs", json={
        "name": "续训", "dataset_id": dataset_id, "sample_ids": [sample_id], **extra,
    })


@pytest.mark.asyncio
async def test_resume_maps_to_lora_checkpoint(db_client, db_session, tmp_path, monkeypatch):
    config = setup_trainer(tmp_path, monkeypatch)
    dataset_id, sample_id = await create_sample(db_client)
    first = await seed_source(db_session, config, dataset_id)
    response = await resume_post(db_client, dataset_id, sample_id, resume_run=first,
                                 resume_checkpoint="epoch-0.safetensors")
    assert response.status_code == 202, response.text
    assert response.json()["resume"] == {"run": first, "checkpoint": "epoch-0.safetensors"}
    assert response.json()["rank"] == 32
    second = await db_session.get(TrainingRun, response.json()["id"])
    assert second.spec["resume"] == {"run": first, "checkpoint": "epoch-0.safetensors"}
    argv = command(tmp_path, second.spec)
    assert argv[argv.index("--lora_checkpoint") + 1].endswith(f"runs/{first}/epoch-0.safetensors")
    assert "--lora_checkpoint" not in command(tmp_path, LEGACY_SPEC)


@pytest.mark.asyncio
async def test_resume_rejects_rank_mismatch(db_client, db_session, tmp_path, monkeypatch):
    config = setup_trainer(tmp_path, monkeypatch)
    dataset_id, sample_id = await create_sample(db_client)
    first = await seed_source(db_session, config, dataset_id, rank=16)
    response = await resume_post(db_client, dataset_id, sample_id, rank=32, resume_run=first,
                                 resume_checkpoint="epoch-0.safetensors")
    assert response.status_code == 422 and "Rank" in response.json()["detail"]
    assert "16" in response.json()["detail"]


@pytest.mark.asyncio
@pytest.mark.parametrize("kwargs", [{"status": "failed"}, {"status": "running"}, {"kind": "preview"}])
async def test_resume_rejects_unfinished_or_preview_source(db_client, db_session, tmp_path, monkeypatch, kwargs):
    config = setup_trainer(tmp_path, monkeypatch)
    dataset_id, sample_id = await create_sample(db_client)
    first = await seed_source(db_session, config, dataset_id, **kwargs)
    response = await resume_post(db_client, dataset_id, sample_id, resume_run=first,
                                 resume_checkpoint="epoch-0.safetensors")
    assert response.status_code == 422 and "只能从已完成的训练继续" in response.json()["detail"]


@pytest.mark.asyncio
async def test_resume_rejects_mode_mismatch(db_client, db_session, tmp_path, monkeypatch):
    config = setup_trainer(tmp_path, monkeypatch)
    dataset_id, sample_id = await create_sample(db_client)
    first = await seed_source(db_session, config, dataset_id, mode="edit")
    response = await resume_post(db_client, dataset_id, sample_id, resume_run=first,
                                 resume_checkpoint="epoch-0.safetensors")
    assert response.status_code == 422 and "模式不一致" in response.json()["detail"]


@pytest.mark.asyncio
async def test_resume_missing_checkpoint_is_404(db_client, db_session, tmp_path, monkeypatch):
    config = setup_trainer(tmp_path, monkeypatch)
    dataset_id, sample_id = await create_sample(db_client)
    first = await seed_source(db_session, config, dataset_id)
    missing = await resume_post(db_client, dataset_id, sample_id, resume_run=first,
                                resume_checkpoint="epoch-9.safetensors")
    assert missing.status_code == 404
    link = config.data / "runs" / first / "step-1.safetensors"
    link.symlink_to(config.data / "runs" / first / "epoch-0.safetensors")
    linked = await resume_post(db_client, dataset_id, sample_id, resume_run=first,
                               resume_checkpoint="step-1.safetensors")
    assert linked.status_code == 404
    unknown = await resume_post(db_client, dataset_id, sample_id, resume_run="0" * 32,
                                resume_checkpoint="epoch-0.safetensors")
    assert unknown.status_code == 404


@pytest.mark.asyncio
@pytest.mark.parametrize("extra", [
    {"resume_run": "a" * 32}, {"resume_checkpoint": "epoch-0.safetensors"},
])
async def test_resume_requires_both_fields(db_client, tmp_path, monkeypatch, extra):
    setup_trainer(tmp_path, monkeypatch)
    dataset_id, sample_id = await create_sample(db_client)
    response = await resume_post(db_client, dataset_id, sample_id, **extra)
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_execute_refuses_when_resume_checkpoint_vanished(db_client, db_session, tmp_path, monkeypatch):
    config = setup_trainer(tmp_path, monkeypatch)
    dataset_id, sample_id = await create_sample(db_client)
    first = await seed_source(db_session, config, dataset_id)
    response = await resume_post(db_client, dataset_id, sample_id, resume_run=first,
                                 resume_checkpoint="epoch-0.safetensors")
    run_id = response.json()["id"]
    (config.data / "runs" / first / "epoch-0.safetensors").unlink()
    monkeypatch.setattr(studio, "get_session_factory", lambda: async_sessionmaker(
        db_session.bind, expire_on_commit=False,
    ))
    job = await run_worker(db_client, config, run_id)
    assert job["status"] == "failed" and "续训所用的 checkpoint 已不存在" in job["error"]


# ---------------------------------------------------------------- 自动样图 (Task 3)

RUNS = "/api/v1/training/runs"
AUTO = {"prompts": ["一只猫", "一条狗"], "seed": 7, "size": 512, "steps": 5}
FAKE_SHEET = """
import json, pathlib, sys
config = json.loads(pathlib.Path(sys.argv[1]).read_text())
output = pathlib.Path(config["output"])
for index, _ in enumerate(config["prompts"]):
    (output / f"base-p{index}.png").write_bytes(b"base")
    if config.get("partial"):
        continue
    for checkpoint in config["checkpoints"]:
        assert pathlib.Path(checkpoint).is_absolute() and pathlib.Path(checkpoint).is_file()
        stem = pathlib.Path(checkpoint).name.removesuffix(".safetensors")
        (output / f"{stem}-p{index}.png").write_bytes(stem.encode())
"""


def use_db(db_session, monkeypatch):
    monkeypatch.setattr(studio, "get_session_factory", lambda: async_sessionmaker(
        db_session.bind, expire_on_commit=False,
    ))


def use_fake_sheet(tmp_path, monkeypatch, *, partial=False):
    fake = tmp_path / "fake_sheet.py"
    fake.write_text(FAKE_SHEET.replace('config.get("partial")', str(partial)))
    monkeypatch.setattr(studio, "SAMPLE_SHEET_SCRIPT", fake)


async def load_run(run_id) -> TrainingRun:
    async with studio.get_session_factory()() as session:
        return await session.get(TrainingRun, run_id)


async def execute(config, run_id) -> TrainingRun:
    """像 worker 那样把排队任务标成 preparing 再执行一次;不起轮询循环,结果确定。"""
    assert await studio._update(run_id, {"status": "preparing", "started_at": studio.now()}, ("queued",))
    config.data.mkdir(parents=True, exist_ok=True)
    with (config.data / ".worker").open("a") as lease:
        await studio._execute(config, await load_run(run_id), lease.fileno())
    return await load_run(run_id)


async def submit(client, dataset_id, sample_id, **extra) -> str:
    response = await client.post(RUNS, json={
        "name": "自动样图", "dataset_id": dataset_id, "sample_ids": [sample_id], "epochs": 1, **extra,
    })
    assert response.status_code == 202, response.text
    return response.json()["id"]


def test_artifacts_sort_numerically(tmp_path):
    for n in ("step-1000", "step-500", "epoch-10", "epoch-2"):
        (tmp_path / f"{n}.safetensors").write_bytes(b"x")
    assert studio.run_metrics(tmp_path)["artifacts"] == [
        "step-500.safetensors", "step-1000.safetensors", "epoch-2.safetensors", "epoch-10.safetensors"]
    assert studio.artifact_order("step-1000.safetensors") == (False, 1000)
    assert studio.artifact_order("epoch-2.safetensors") == (True, 2)


def test_pick_checkpoints():
    names = [f"step-{i}.safetensors" for i in range(1, 21)]
    picked = studio.pick_checkpoints(names)
    assert len(picked) == 8 and picked[0] == names[0] and picked[-1] == names[-1]
    assert picked == [names[round(i * 19 / 7)] for i in range(8)]
    assert studio.pick_checkpoints(names[:3]) == names[:3]
    assert studio.pick_checkpoints(names[:8]) == names[:8]
    # 28 个 step checkpoint(14000 步、每 500 步存一次):数字序取样,必含 step-14000
    many = sorted((f"step-{500 * i}.safetensors" for i in range(1, 29)), key=studio.artifact_order)
    assert studio.pick_checkpoints(many)[-1] == "step-14000.safetensors"


@pytest.mark.asyncio
async def test_completed_training_enqueues_one_samples_run(db_client, db_session, tmp_path, monkeypatch):
    config = setup_trainer(tmp_path, monkeypatch)
    use_db(db_session, monkeypatch)
    dataset_id, sample_id = await create_sample(db_client)
    run_id = await submit(db_client, dataset_id, sample_id, auto_samples=AUTO)
    trained = await execute(config, run_id)
    assert trained.status == "completed" and trained.error is None

    runs = (await db_client.get(RUNS)).json()
    samples = [item for item in runs if item["kind"] == "samples"]
    assert len(samples) == 1
    view = samples[0]
    training_view = next(item for item in runs if item["id"] == run_id)
    samples_run = await load_run(view["id"])
    assert samples_run.spec["kind"] == "samples" and samples_run.spec["source_run"] == run_id
    assert samples_run.spec["checkpoints"] == ["epoch-0.safetensors"]
    assert {key: samples_run.spec[key] for key in AUTO} == AUTO
    assert samples_run.spec["edit_images"] == []
    assert (samples_run.spec["gpu"], samples_run.spec["model_path"]) == (config.gpu, str(config.models))
    assert samples_run.spec["recipe_revision"] == studio.TRAINER_REVISION
    assert samples_run.name == "自动样图 · 自动样图" and samples_run.status == "queued"
    assert view["total_steps"] == 4 and training_view["samples_run"] == samples_run.id
    assert view["prompts"] == AUTO["prompts"] and view["checkpoints"] == ["epoch-0.safetensors"]
    assert "samples_run" not in view and "prompts" not in training_view
    assert (await db_client.get(f"{RUNS}/{run_id}")).json()["samples_run"] == samples_run.id

    use_fake_sheet(tmp_path, monkeypatch)
    assert (await execute(config, samples_run.id)).status == "completed"
    job = (await db_client.get(f"{RUNS}/{samples_run.id}")).json()
    assert job["status"] == "completed" and job["step"] == 4
    written = json.loads((config.data / "runs" / samples_run.id / "samples.json").read_text())
    assert written["checkpoints"] == [str(config.data / "runs" / run_id / "epoch-0.safetensors")]
    assert {key: written[key] for key in AUTO} == AUTO and written["edit_images"] == []
    image = await db_client.get(f"{RUNS}/{samples_run.id}/samples/epoch-0-p1.png")
    assert image.status_code == 200 and image.headers["content-type"] == "image/png"
    assert image.content == b"epoch-0"
    assert (await db_client.get(f"{RUNS}/{samples_run.id}/samples/base-p0.png")).content == b"base"
    # 样图任务本身不会再触发样图
    assert len([item for item in (await db_client.get(RUNS)).json() if item["kind"] == "samples"]) == 1


@pytest.mark.asyncio
async def test_incomplete_sample_grid_fails(db_client, db_session, tmp_path, monkeypatch):
    config = setup_trainer(tmp_path, monkeypatch)
    use_db(db_session, monkeypatch)
    dataset_id, sample_id = await create_sample(db_client)
    run_id = await submit(db_client, dataset_id, sample_id, auto_samples=AUTO)
    await execute(config, run_id)
    samples_id = (await db_client.get(f"{RUNS}/{run_id}")).json()["samples_run"]
    use_fake_sheet(tmp_path, monkeypatch, partial=True)
    failed = await execute(config, samples_id)
    assert failed.status == "failed" and failed.error == "训练器未生成完整的样图"


@pytest.mark.asyncio
async def test_no_auto_samples_means_no_extra_run(db_client, db_session, tmp_path, monkeypatch):
    config = setup_trainer(tmp_path, monkeypatch)
    use_db(db_session, monkeypatch)
    dataset_id, sample_id = await create_sample(db_client)
    run_id = await submit(db_client, dataset_id, sample_id)
    assert (await execute(config, run_id)).status == "completed"
    runs = (await db_client.get(RUNS)).json()
    assert [item["kind"] for item in runs] == ["training"] and runs[0]["samples_run"] is None


@pytest.mark.asyncio
async def test_failed_training_enqueues_nothing(db_client, db_session, tmp_path, monkeypatch):
    config = setup_trainer(tmp_path, monkeypatch)
    use_db(db_session, monkeypatch)
    (config.trainer / studio.TRAINER_SCRIPT).write_text("raise SystemExit(3)\n")
    dataset_id, sample_id = await create_sample(db_client)
    run_id = await submit(db_client, dataset_id, sample_id, auto_samples=AUTO)
    assert (await execute(config, run_id)).status == "failed"
    assert [item["kind"] for item in (await db_client.get(RUNS)).json()] == ["training"]


@pytest.mark.asyncio
async def test_enqueue_failure_keeps_training_completed(db_client, db_session, tmp_path, monkeypatch):
    config = setup_trainer(tmp_path, monkeypatch)
    use_db(db_session, monkeypatch)
    monkeypatch.setattr(studio, "_build_samples_run", AsyncMock(side_effect=RuntimeError("disk full")))
    dataset_id, sample_id = await create_sample(db_client)
    run_id = await submit(db_client, dataset_id, sample_id, auto_samples=AUTO)
    run = await execute(config, run_id)
    assert run.status == "completed" and run.error.startswith("训练已完成;自动样图未能入队")
    assert "disk full" in run.error
    assert [item["kind"] for item in (await db_client.get(RUNS)).json()] == ["training"]


@pytest.mark.asyncio
async def test_enqueue_preflight_failure_keeps_training_completed(db_client, db_session, tmp_path, monkeypatch):
    config = setup_trainer(tmp_path, monkeypatch)
    use_db(db_session, monkeypatch)
    dataset_id, sample_id = await create_sample(db_client)
    run_id = await submit(db_client, dataset_id, sample_id, auto_samples=AUTO)
    ready = await studio.preflight(config)
    monkeypatch.setattr(studio, "preflight", AsyncMock(side_effect=[ready, {**ready, "can_queue": False}]))
    run = await execute(config, run_id)
    assert run.status == "completed" and run.error.startswith("训练已完成;自动样图未能入队:")
    view = (await db_client.get(f"{RUNS}/{run_id}")).json()
    assert view["status"] == "completed" and view["error"] == run.error and view["samples_run"] is None


@pytest.mark.asyncio
async def test_cancel_while_preparing_samples_never_leaves_completed_without_reason(
        db_client, db_session, tmp_path, monkeypatch):
    """准备样图时后端停止(CancelledError 不是 Exception):不能留下「已完成、无样图、无原因」的训练。"""
    config = setup_trainer(tmp_path, monkeypatch)
    use_db(db_session, monkeypatch)
    dataset_id, sample_id = await create_sample(db_client)
    run_id = await submit(db_client, dataset_id, sample_id, auto_samples=AUTO)
    ready = await studio.preflight(config)
    monkeypatch.setattr(studio, "preflight", AsyncMock(side_effect=[ready, asyncio.CancelledError()]))
    with pytest.raises(asyncio.CancelledError):
        await execute(config, run_id)
    run = await load_run(run_id)
    samples = [item for item in (await db_client.get(RUNS)).json() if item["kind"] == "samples"]
    assert not (run.status == "completed" and run.error is None and not samples), (run.status, run.error)
    assert run.status == "completed" and run.error.startswith("训练已完成;自动样图未能入队:")
    assert samples == []


@pytest.mark.asyncio
async def test_cancel_while_finishing_queues_no_samples(db_client, db_session, tmp_path, monkeypatch):
    """训练进程已成功退出、样图还在准备时用户点了取消:任务记为 cancelled,不排样图。"""
    config = setup_trainer(tmp_path, monkeypatch)
    use_db(db_session, monkeypatch)
    dataset_id, sample_id = await create_sample(db_client)
    run_id = await submit(db_client, dataset_id, sample_id, auto_samples=AUTO)
    ready = await studio.preflight(config)
    calls = []

    async def cancel_on_second_call(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            assert (await db_client.post(f"{RUNS}/{run_id}/cancel")).json()["status"] == "cancelling"
        return ready

    monkeypatch.setattr(studio, "preflight", cancel_on_second_call)
    run = await execute(config, run_id)
    assert run.status == "cancelled"
    assert [item["kind"] for item in (await db_client.get(RUNS)).json()] == ["training"]


@pytest.mark.asyncio
async def test_plain_auto_samples_rejects_group(db_client, tmp_path, monkeypatch):
    setup_trainer(tmp_path, monkeypatch)
    dataset_id, sample_id = await create_sample(db_client)
    response = await db_client.post(RUNS, json={
        "name": "x", "dataset_id": dataset_id, "sample_ids": [sample_id], "auto_samples": {**AUTO, "group": "1"},
    })
    assert response.status_code == 422
    assert (await db_client.get(RUNS)).json() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("auto", [
    {"prompts": []}, {"prompts": ["a"] * 5}, {"prompts": ["  "]}, {"prompts": ["x" * 2001]},
    {"prompts": ["a"], "size": 640}, {"prompts": ["a"], "steps": 4}, {"prompts": ["a"], "steps": 51},
])
async def test_auto_samples_field_validation(db_client, tmp_path, monkeypatch, auto):
    setup_trainer(tmp_path, monkeypatch)
    dataset_id, sample_id = await create_sample(db_client)
    response = await db_client.post(RUNS, json={
        "name": "x", "dataset_id": dataset_id, "sample_ids": [sample_id], "auto_samples": auto,
    })
    assert response.status_code in (400, 422)
    assert (await db_client.get(RUNS)).json() == []


@pytest.mark.asyncio
async def test_edit_auto_samples_requires_group_in_selection(db_client, db_session, tmp_path, monkeypatch):
    from .test_training_edit import two_slot_group

    config, dataset_id, out, in1, in2 = await two_slot_group(db_client, tmp_path, monkeypatch)
    payload = {"name": "编辑", "dataset_id": dataset_id, "group_keys": ["1"], "epochs": 1}
    for auto in (AUTO, {**AUTO, "group": "2"}):
        response = await db_client.post(RUNS, json={**payload, "auto_samples": auto})
        assert response.status_code == 422, auto
    assert (await db_client.get(RUNS)).json() == []

    use_db(db_session, monkeypatch)
    response = await db_client.post(RUNS, json={**payload, "auto_samples": {**AUTO, "group": "1"}})
    assert response.status_code == 202, response.text
    run_id = response.json()["id"]
    assert (await load_run(run_id)).spec["auto_samples"]["group"] == "1"
    assert (await execute(config, run_id)).status == "completed"
    samples_id = (await db_client.get(f"{RUNS}/{run_id}")).json()["samples_run"]
    spec = (await load_run(samples_id)).spec
    assert spec["edit_images"] == [f"datasets/{dataset_id}/{in1['file']}", f"datasets/{dataset_id}/{in2['file']}"]
    command = studio.samples_command(config, tmp_path / "model", tmp_path, spec)
    written = json.loads(Path(command[-1]).read_text())
    assert written["edit_images"] == [str((config.data / item).resolve()) for item in spec["edit_images"]]


async def seed_samples_run(db_session, dataset_id, *, kind="samples", status="completed"):
    run = TrainingRun(id=uuid4().hex, dataset_id=dataset_id, name="样图", status=status, spec={
        "kind": kind, "source_run": "0" * 32, "checkpoints": ["epoch-0.safetensors"], "prompts": ["a"],
        "seed": 1, "size": 512, "steps": 5, "edit_images": [], "samples": [],
        "epochs": 1, "repeat": 1,
    })
    db_session.add(run)
    await db_session.commit()
    return run.id


@pytest.mark.asyncio
async def test_samples_file_route_validates_name(db_client, db_session, tmp_path, monkeypatch):
    config = setup_trainer(tmp_path, monkeypatch)
    dataset_id, _ = await create_sample(db_client)
    sid = await seed_samples_run(db_session, dataset_id)
    directory = config.data / "runs" / sid
    directory.mkdir(parents=True)
    for name in ("train.log", "base-p0.png", "epoch-0.safetensors", "base-p9.png"):
        (directory / name).write_bytes(b"x")
    for bad in ("../train.log", "base-p9.png", "epoch-0.safetensors", "train.log", "base-p0.png.png"):
        response = await db_client.get(f"{RUNS}/{sid}/samples/{bad}")
        assert response.status_code in (404, 422), bad
    assert (await db_client.get(f"{RUNS}/{sid}/samples/step-5-p0.png")).status_code == 404
    assert (await db_client.get(f"{RUNS}/{sid}/samples/base-p0.png")).status_code == 200
    (directory / "epoch-0-p0.png").symlink_to(directory / "train.log")
    assert (await db_client.get(f"{RUNS}/{sid}/samples/epoch-0-p0.png")).status_code == 404
    training_id = await seed_samples_run(db_session, dataset_id, kind="training")
    (config.data / "runs" / training_id).mkdir()
    (config.data / "runs" / training_id / "base-p0.png").write_bytes(b"x")
    assert (await db_client.get(f"{RUNS}/{training_id}/samples/base-p0.png")).status_code == 404


@pytest.mark.asyncio
async def test_retry_samples_run_keeps_source(db_client, db_session, tmp_path, monkeypatch):
    setup_trainer(tmp_path, monkeypatch)
    dataset_id, _ = await create_sample(db_client)
    sid = await seed_samples_run(db_session, dataset_id, status="queued")
    assert (await db_client.post(f"{RUNS}/{sid}/cancel")).json()["status"] == "cancelled"
    retried = await db_client.post(f"{RUNS}/{sid}/retry")
    assert retried.status_code == 202, retried.text
    assert retried.json()["kind"] == "samples" and retried.json()["source_run"] == "0" * 32
    spec = (await db_session.get(TrainingRun, retried.json()["id"])).spec
    assert spec["checkpoints"] == ["epoch-0.safetensors"] and "trainer" not in spec


@pytest.mark.asyncio
async def test_running_samples_step_counts_images(db_client, db_session, tmp_path, monkeypatch):
    config = setup_trainer(tmp_path, monkeypatch)
    dataset_id, _ = await create_sample(db_client)
    sid = await seed_samples_run(db_session, dataset_id, status="running")
    directory = config.data / "runs" / sid
    directory.mkdir(parents=True)
    for name in ("base-p0.png", "epoch-0-p0.png", ".partial.png", "train.log"):
        (directory / name).write_bytes(b"x")
    job = (await db_client.get(f"{RUNS}/{sid}")).json()
    assert job["step"] == 2 and job["total_steps"] == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["cancelling", "failed", "cancelled", "interrupted"])
async def test_stopped_samples_step_counts_images(db_client, db_session, tmp_path, monkeypatch, status):
    config = setup_trainer(tmp_path, monkeypatch)
    dataset_id, _ = await create_sample(db_client)
    sid = await seed_samples_run(db_session, dataset_id, status=status)
    directory = config.data / "runs" / sid
    directory.mkdir(parents=True)
    (directory / "base-p0.png").write_bytes(b"x")
    assert (await db_client.get(f"{RUNS}/{sid}")).json()["step"] == 1


class FakeTensor:
    def __init__(self, value, shape):
        self.value, self.shape = value, shape

    @property
    def data(self):
        return self

    def detach(self):
        return self

    def to(self, device, copy=False):
        assert device == "cpu" and copy
        return FakeTensor(self.value, self.shape)

    def copy_(self, other):
        self.value = other.value


def test_sample_sheet_script_restores_weights_between_checkpoints(tmp_path, monkeypatch):
    """training_sample_sheet.main() 只能在训练器 venv 里真跑;这里换成假 torch / diffsynth / safetensors,
    看调用顺序、文件名、每次都带 edit_image,以及每个 checkpoint 之后目标模块的权重被复原。"""
    calls = []
    modules = {name: SimpleNamespace(weight=FakeTensor(0, (4, 3))) for name in ("a", "b", "untouched")}
    deltas = {"step-500": 1, "step-1000": 10}

    class Result:
        def save(self, path):
            Path(path).write_bytes(b"png")
            calls.append(("save", Path(path).name))

    class Dit:
        def named_modules(self):
            return iter(modules.items())

    class Pipe:
        device, torch_dtype, dit = "cuda", "bf16", Dit()

        @classmethod
        def from_pretrained(cls, **_kwargs):
            calls.append("from_pretrained")
            return cls()

        def lora_loader(self, **_kwargs):
            return SimpleNamespace(convert_state_dict=lambda state: state)

        def load_lora(self, module, state_dict, hotload):
            assert module is self.dit and hotload is False
            names = {key.removesuffix(".lora_A.weight") for key in state_dict if key.endswith(".lora_A.weight")}
            for name in names:  # 融合:直接改底模权重
                modules[name].weight.value += state_dict["delta"]
            calls.append(("load_lora", state_dict["delta"]))

        def __call__(self, prompt, **kwargs):
            weights = {name: module.weight.value for name, module in modules.items()}
            calls.append(("render", prompt, kwargs.get("edit_image"), weights))
            return Result()

    def load_file(path, device):
        assert device == "cpu"
        delta = deltas[Path(path).name.removesuffix(".safetensors")]
        return {"delta": delta, "a.lora_A.weight": FakeTensor(0, (2, 3)), "a.lora_B.weight": FakeTensor(0, (4, 2)),
                "b.lora_A.weight": FakeTensor(0, (2, 3)), "b.lora_B.weight": FakeTensor(0, (4, 2))}

    pipeline = ModuleType("diffsynth.pipelines.qwen_image_21")
    pipeline.ModelConfig = lambda path: path
    pipeline.QwenImage21Pipeline = Pipe
    safetensors_torch = ModuleType("safetensors.torch")
    safetensors_torch.load_file = load_file
    for name, module in {"torch": SimpleNamespace(bfloat16="bf16"), "diffsynth": ModuleType("diffsynth"),
                         "diffsynth.pipelines": ModuleType("diffsynth.pipelines"),
                         "diffsynth.pipelines.qwen_image_21": pipeline,
                         "safetensors": ModuleType("safetensors"), "safetensors.torch": safetensors_torch}.items():
        monkeypatch.setitem(sys.modules, name, module)
    edit = tmp_path / "in.png"
    Image.new("RGBA", (8, 6), (255, 0, 0, 0)).save(edit)
    output = tmp_path / "out"
    output.mkdir()
    config_file = tmp_path / "samples.json"
    config_file.write_text(json.dumps({
        "prompts": ["p0", "p1"], "seed": 3, "size": 512, "steps": 5,
        "checkpoints": [str(tmp_path / "step-500.safetensors"), str(tmp_path / "step-1000.safetensors")],
        "edit_images": [str(edit)], "output": str(output), "processor": "p", "weights": [],
    }))
    monkeypatch.setattr(sys, "argv", ["training_sample_sheet.py", str(config_file)])
    training_sample_sheet.main()

    assert calls[0] == "from_pretrained"
    renders = [call for call in calls if call[0] == "render"]
    events = [call[0] if call[0] != "load_lora" else call for call in calls[1:]]
    assert events == ["render", "save", "render", "save", ("load_lora", 1), "render", "save", "render", "save",
                      ("load_lora", 10), "render", "save", "render", "save"]
    assert [call[1] for call in calls if call[0] == "save"] == [
        ".base-p0.png", ".base-p1.png", ".step-500-p0.png", ".step-500-p1.png",
        ".step-1000-p0.png", ".step-1000-p1.png"]
    assert sorted(path.name for path in output.iterdir()) == sorted([
        "base-p0.png", "base-p1.png", "step-500-p0.png", "step-500-p1.png", "step-1000-p0.png", "step-1000-p1.png"])
    assert [call[1] for call in renders] == ["p0", "p1"] * 3
    # 每次都带同一组 edit_image(透明铺白转 RGB)
    passed = renders[0][2]
    assert all(call[2] is passed for call in renders) and [image.mode for image in passed] == ["RGB"]
    # 第二个 checkpoint 只带自己的增量(前一个已复原),跑完后底模权重回到原值
    assert [call[3] for call in renders] == [
        {"a": 0, "b": 0, "untouched": 0}] * 2 + [{"a": 1, "b": 1, "untouched": 0}] * 2 + [
        {"a": 10, "b": 10, "untouched": 0}] * 2
    assert {name: module.weight.value for name, module in modules.items()} == {"a": 0, "b": 0, "untouched": 0}


async def seed_runnable_samples_run(db_session, config, dataset_id, *, checkpoint=True):
    """一个能被 _execute 直接执行的样图任务:源训练目录里放好(或不放)它要的 checkpoint。"""
    source = uuid4().hex
    directory = config.data / "runs" / source
    directory.mkdir(parents=True)
    if checkpoint:
        (directory / "epoch-0.safetensors").write_bytes(b"lora")
    run = TrainingRun(id=uuid4().hex, dataset_id=dataset_id, name="样图", status="queued", spec={
        "kind": "samples", "source_run": source, "checkpoints": ["epoch-0.safetensors"], "prompts": ["a"],
        "seed": 1, "size": 512, "steps": 5, "edit_images": [], "gpu": config.gpu, "model_path": str(config.models),
    })
    db_session.add(run)
    await db_session.commit()
    return run.id


@pytest.mark.asyncio
async def test_cancel_running_samples_run_ends_cancelled(db_client, db_session, tmp_path, monkeypatch):
    config = setup_trainer(tmp_path, monkeypatch)
    use_db(db_session, monkeypatch)
    slow = tmp_path / "slow_sheet.py"
    slow.write_text("import time\ntime.sleep(60)\n")
    monkeypatch.setattr(studio, "SAMPLE_SHEET_SCRIPT", slow)
    dataset_id, _ = await create_sample(db_client)
    sid = await seed_runnable_samples_run(db_session, config, dataset_id)
    task = asyncio.create_task(execute(config, sid))
    try:
        # 假样图脚本睡 60 秒:10 秒内结束说明是取消停掉了进程,不是脚本自己退出
        async with asyncio.timeout(10):
            while (await load_run(sid)).status != "running":
                await asyncio.sleep(0.1)
            assert (await db_client.post(f"{RUNS}/{sid}/cancel")).json()["status"] == "cancelling"
            run = await task
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
    assert run.status == "cancelled" and run.finished_at is not None


@pytest.mark.asyncio
async def test_samples_run_with_removed_checkpoint_fails_before_start(db_client, db_session, tmp_path, monkeypatch):
    config = setup_trainer(tmp_path, monkeypatch)
    use_db(db_session, monkeypatch)
    spawn = AsyncMock()
    monkeypatch.setattr(studio.asyncio, "create_subprocess_exec", spawn)
    dataset_id, _ = await create_sample(db_client)
    sid = await seed_runnable_samples_run(db_session, config, dataset_id, checkpoint=False)
    run = await execute(config, sid)
    assert run.status == "failed" and run.error == "选定的 checkpoint 不存在"
    spawn.assert_not_called()
    assert (await db_client.get(f"{RUNS}/{sid}")).json()["error"] == "选定的 checkpoint 不存在"
