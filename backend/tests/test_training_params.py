
import json
from uuid import uuid4

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker

from src.models.training import TrainingRun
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
