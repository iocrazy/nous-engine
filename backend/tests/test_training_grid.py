"""网格对比:POST /runs/{id}/grid → 手动样图任务(底模 + checkpoint × 强度 × 提示词)。"""
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from uuid import uuid4

import pytest

from src.models.training import TrainingRun
from src.services import training_sample_sheet
from src.services import training_studio as studio

from .test_training_params import FakeTensor
from .test_training_studio import create_sample, setup_trainer

RUNS = "/api/v1/training/runs"


async def completed_training(db_session, config, dataset_id, *, mode="image", checkpoints=("epoch-0", "epoch-1")):
    run = TrainingRun(id=uuid4().hex, dataset_id=dataset_id, name="训练", status="completed", spec={
        "kind": "training", "mode": mode, "samples": [{"group": "1", "edit_files": ["in.png"]}] if mode == "edit" else [],
        "epochs": 2, "repeat": 1, "gpu": config.gpu, "model_path": str(config.models),
    })
    db_session.add(run)
    await db_session.commit()
    directory = config.data / "runs" / run.id
    directory.mkdir(parents=True)
    for name in checkpoints:
        (directory / f"{name}.safetensors").write_bytes(b"lora")
    return run.id


def body(**extra):
    return {"checkpoints": ["epoch-1.safetensors", "epoch-0.safetensors"], "strengths": [0.5, 1.0],
            "prompts": ["一只猫", "一座灯塔"], "seed": 7, **extra}


@pytest.mark.asyncio
async def test_grid_queues_one_manual_samples_run(db_client, db_session, tmp_path, monkeypatch):
    config = setup_trainer(tmp_path, monkeypatch)
    dataset_id, _ = await create_sample(db_client)
    source = await completed_training(db_session, config, dataset_id)
    response = await db_client.post(f"{RUNS}/{source}/grid", json=body())
    assert response.status_code == 202, response.text
    job = response.json()
    assert job["kind"] == "samples" and job["grid"] is True and job["source_run"] == source
    assert job["name"] == "训练 · 网格对比"
    assert job["total_steps"] == 2 * (2 * 2 + 1)  # 提示词 × (checkpoint × 强度 + 底模)
    # 列按训练顺序,不按勾选顺序;每个 checkpoint 按强度各一列
    assert job["columns"] == [
        {"stem": "epoch-0-s0", "checkpoint": "epoch-0.safetensors", "strength": 0.5},
        {"stem": "epoch-0-s1", "checkpoint": "epoch-0.safetensors", "strength": 1.0},
        {"stem": "epoch-1-s0", "checkpoint": "epoch-1.safetensors", "strength": 0.5},
        {"stem": "epoch-1-s1", "checkpoint": "epoch-1.safetensors", "strength": 1.0}]
    spec = (await db_session.get(TrainingRun, job["id"])).spec
    assert spec["manual"] is True and spec["edit_images"] == [] and spec["gpu"] == config.gpu
    assert studio.sample_images(spec)[:3] == ["base-p0.png", "base-p1.png", "epoch-0-s0-p0.png"]
    written = json.loads(Path(studio.samples_command(config, tmp_path / "model", tmp_path, spec)[-1]).read_text())
    assert written["strengths"] == [0.5, 1.0]
    # 网格对比不顶掉训练任务的自动样图
    assert (await db_client.get(f"{RUNS}/{source}")).json()["samples_run"] is None


@pytest.mark.asyncio
async def test_auto_samples_keep_their_names_and_stay_linked(db_client, db_session, tmp_path, monkeypatch):
    config = setup_trainer(tmp_path, monkeypatch)
    dataset_id, _ = await create_sample(db_client)
    source = await completed_training(db_session, config, dataset_id)
    auto = TrainingRun(id=uuid4().hex, dataset_id=dataset_id, name="自动样图", status="completed", spec={
        "kind": "samples", "source_run": source, "checkpoints": ["epoch-1.safetensors"], "prompts": ["a"],
        "seed": 1, "size": 512, "steps": 5, "edit_images": []})
    db_session.add(auto)
    await db_session.commit()
    assert studio.sample_images(auto.spec) == ["base-p0.png", "epoch-1-p0.png"]
    assert (await db_client.post(f"{RUNS}/{source}/grid", json=body())).status_code == 202
    detail = (await db_client.get(f"{RUNS}/{source}")).json()
    assert detail["samples_run"] == auto.id
    view = (await db_client.get(f"{RUNS}/{auto.id}")).json()
    assert view["grid"] is False and view["columns"] == [
        {"stem": "epoch-1", "checkpoint": "epoch-1.safetensors", "strength": 1.0}]


@pytest.mark.asyncio
@pytest.mark.parametrize("extra,status", [
    ({"strengths": [1.0, 1.0]}, 422),
    ({"checkpoints": ["epoch-0.safetensors", "epoch-0.safetensors"]}, 422),
    ({"strengths": [2.5]}, 400),  # 字段校验 → 400
    ({"prompts": []}, 400),
    ({"prompts": ["a"] * 5}, 400),
    ({"checkpoints": ["epoch-9.safetensors"]}, 404),
    ({"group": "1"}, 422),  # 普通任务不接受输入图
])
async def test_grid_validation(db_client, db_session, tmp_path, monkeypatch, extra, status):
    config = setup_trainer(tmp_path, monkeypatch)
    dataset_id, _ = await create_sample(db_client)
    source = await completed_training(db_session, config, dataset_id)
    assert (await db_client.post(f"{RUNS}/{source}/grid", json=body(**extra))).status_code == status


@pytest.mark.asyncio
async def test_grid_caps_columns(db_client, db_session, tmp_path, monkeypatch):
    config = setup_trainer(tmp_path, monkeypatch)
    dataset_id, _ = await create_sample(db_client)
    names = [f"epoch-{i}" for i in range(4)]
    source = await completed_training(db_session, config, dataset_id, checkpoints=names)
    payload = body(checkpoints=[f"{n}.safetensors" for n in names], strengths=[0.2, 0.4, 0.6, 0.8, 1.0])
    response = await db_client.post(f"{RUNS}/{source}/grid", json=payload)
    assert response.status_code == 422 and "16" in response.json()["error"]["message"]


@pytest.mark.asyncio
async def test_grid_needs_a_completed_training(db_client, db_session, tmp_path, monkeypatch):
    config = setup_trainer(tmp_path, monkeypatch)
    dataset_id, _ = await create_sample(db_client)
    source = await completed_training(db_session, config, dataset_id)
    run = await db_session.get(TrainingRun, source)
    run.status = "running"
    await db_session.commit()
    assert (await db_client.post(f"{RUNS}/{source}/grid", json=body())).status_code == 409


@pytest.mark.asyncio
async def test_edit_grid_takes_a_snapshot_group(db_client, db_session, tmp_path, monkeypatch):
    config = setup_trainer(tmp_path, monkeypatch)
    dataset_id, _ = await create_sample(db_client)
    source = await completed_training(db_session, config, dataset_id, mode="edit")
    assert (await db_client.post(f"{RUNS}/{source}/grid", json=body())).status_code == 422
    assert (await db_client.post(f"{RUNS}/{source}/grid", json=body(group="9"))).status_code == 422
    response = await db_client.post(f"{RUNS}/{source}/grid", json=body(group="1"))
    assert response.status_code == 202, response.text
    spec = (await db_session.get(TrainingRun, response.json()["id"])).spec
    assert spec["edit_images"] == [f"datasets/{dataset_id}/in.png"]


@pytest.mark.asyncio
async def test_grid_images_are_served(db_client, db_session, tmp_path, monkeypatch):
    config = setup_trainer(tmp_path, monkeypatch)
    dataset_id, _ = await create_sample(db_client)
    source = await completed_training(db_session, config, dataset_id)
    grid = (await db_client.post(f"{RUNS}/{source}/grid", json=body())).json()["id"]
    directory = config.data / "runs" / grid
    directory.mkdir(parents=True)
    (directory / "epoch-0-s1-p1.png").write_bytes(b"png")
    assert (await db_client.get(f"{RUNS}/{grid}/samples/epoch-0-s1-p1.png")).status_code == 200
    assert (await db_client.get(f"{RUNS}/{grid}/samples/epoch-0-s5-p1.png")).status_code == 404


def test_sheet_script_renders_each_strength_from_the_base_weights(tmp_path, monkeypatch):
    calls = []
    modules = {name: SimpleNamespace(weight=FakeTensor(0, (4, 3))) for name in ("a", "untouched")}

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
            return cls()

        def lora_loader(self, **_kwargs):
            return SimpleNamespace(convert_state_dict=lambda state: state)

        def load_lora(self, module, state_dict, alpha=1.0, hotload=True):
            assert hotload is False
            modules["a"].weight.value += state_dict["delta"] * alpha

        def __call__(self, prompt, **kwargs):
            calls.append(("render", prompt, modules["a"].weight.value))
            return Result()

    pipeline = ModuleType("diffsynth.pipelines.qwen_image_21")
    pipeline.ModelConfig = lambda path: path
    pipeline.QwenImage21Pipeline = Pipe
    safetensors_torch = ModuleType("safetensors.torch")
    safetensors_torch.load_file = lambda path, device: {
        "delta": 10, "a.lora_A.weight": FakeTensor(0, (2, 3)), "a.lora_B.weight": FakeTensor(0, (4, 2))}
    for name, module in {"torch": SimpleNamespace(bfloat16="bf16"), "diffsynth": ModuleType("diffsynth"),
                         "diffsynth.pipelines": ModuleType("diffsynth.pipelines"),
                         "diffsynth.pipelines.qwen_image_21": pipeline,
                         "safetensors": ModuleType("safetensors"), "safetensors.torch": safetensors_torch}.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(training_sample_sheet, "validate_lora_targets", lambda dit, state: 1)
    output = tmp_path / "out"
    output.mkdir()
    config_file = tmp_path / "samples.json"
    config_file.write_text(json.dumps({
        "prompts": ["p0"], "seed": 3, "size": 512, "steps": 5, "strengths": [0.5, 1.5],
        "checkpoints": [str(tmp_path / "epoch-1.safetensors")], "edit_images": [], "output": str(output),
        "processor": "p", "weights": []}))
    monkeypatch.setattr(sys, "argv", ["training_sample_sheet.py", str(config_file)])
    training_sample_sheet.main()
    # 底模 0;强度 0.5 → 5;拷回后强度 1.5 → 15(不是叠在 5 上)
    assert [call[2] for call in calls if call[0] == "render"] == [0, 5.0, 15.0]
    assert sorted(path.name for path in output.iterdir()) == ["base-p0.png", "epoch-1-s0-p0.png", "epoch-1-s1-p0.png"]
    assert modules["a"].weight.value == 0
