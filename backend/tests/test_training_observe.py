"""训练观测:任务备注、配置视图、硬件读数。"""

import asyncio
import json
from uuid import uuid4

import pytest

from src.models.training import TrainingRun
from src.services import training_studio as studio

from .test_training_params import seed_source
from .test_training_studio import create_sample, setup_trainer

BASE = "/api/v1/training"
GPU = "GPU-d24ed424-5712-55e9-9b95-77d997ac80dc"


async def training_run(client, db_session, config) -> str:
    dataset_id, _ = await create_sample(client)
    return await seed_source(db_session, config, dataset_id)


# ---------------------------------------------------------------- 备注

@pytest.mark.asyncio
async def test_notes_round_trip(db_client, db_session, tmp_path, monkeypatch):
    config = setup_trainer(tmp_path, monkeypatch)
    rid = await training_run(db_client, db_session, config)
    assert (await db_client.get(f"{BASE}/runs/{rid}")).json()["notes"] is None
    text = '第一行\n"引号" 与 \\ 反斜杠\r\n\t末尾 '
    response = await db_client.patch(f"{BASE}/runs/{rid}", json={"notes": text})
    assert response.status_code == 200, response.text
    assert response.json()["notes"] == text and response.json()["id"] == rid
    assert (await db_client.get(f"{BASE}/runs/{rid}")).json()["notes"] == text
    assert [item["notes"] for item in (await db_client.get(f"{BASE}/runs")).json()] == [text]
    assert (await db_client.patch(f"{BASE}/runs/{rid}", json={"notes": ""})).json()["notes"] is None
    assert (await db_client.get(f"{BASE}/runs/{rid}")).json()["notes"] is None


@pytest.mark.asyncio
async def test_notes_too_long_is_422(db_client, db_session, tmp_path, monkeypatch):
    config = setup_trainer(tmp_path, monkeypatch)
    rid = await training_run(db_client, db_session, config)
    assert (await db_client.patch(f"{BASE}/runs/{rid}", json={"notes": "长" * 4000})).status_code == 200
    response = await db_client.patch(f"{BASE}/runs/{rid}", json={"notes": "长" * 4001})
    assert response.status_code == 422
    assert (await db_client.get(f"{BASE}/runs/{rid}")).json()["notes"] == "长" * 4000
    assert (await db_client.patch(f"{BASE}/runs/{rid}", json={"notes": "a\u0000b"})).status_code == 422


@pytest.mark.asyncio
async def test_notes_unknown_run_is_404(db_client, tmp_path, monkeypatch):
    setup_trainer(tmp_path, monkeypatch)
    assert (await db_client.patch(f"{BASE}/runs/{'b' * 32}", json={"notes": "x"})).status_code == 404


# ---------------------------------------------------------------- 配置视图

async def add_run(db_session, spec, dataset_id=None) -> str:
    run = TrainingRun(id=uuid4().hex, dataset_id=dataset_id, name="任务", status="completed", spec=spec)
    db_session.add(run)
    await db_session.commit()
    return run.id


@pytest.mark.asyncio
async def test_config_hides_sample_details(db_client, db_session, tmp_path, monkeypatch):
    setup_trainer(tmp_path, monkeypatch)
    spec = {"epochs": 2, "repeat": 1, "rank": 16, "learning_rate": 0.0001, "auto_samples": {"prompts": ["猫"]},
            "samples": [{"file": f"{i}.png", "caption": "x"} for i in range(3)]}
    rid = await add_run(db_session, spec)
    response = await db_client.get(f"{BASE}/runs/{rid}/config")
    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == {"spec", "arguments"}
    assert body["spec"]["samples"] == {"count": 3} and body["arguments"] is None
    assert {k: v for k, v in body["spec"].items() if k != "samples"} == {
        k: v for k, v in spec.items() if k != "samples"}
    # 存储的 spec 没被改写
    assert len((await db_session.get(TrainingRun, rid, populate_existing=True)).spec["samples"]) == 3


@pytest.mark.asyncio
async def test_config_works_for_runs_without_samples(db_client, db_session, tmp_path, monkeypatch):
    setup_trainer(tmp_path, monkeypatch)
    spec = {"kind": "test", "loras": [{"file": "qwen2.1/a.safetensors", "strength": 1.0}], "prompt": "x",
            "seed": 1, "size": 512, "steps": 5, "edit_images": []}
    rid = await add_run(db_session, spec)
    body = (await db_client.get(f"{BASE}/runs/{rid}/config")).json()
    assert body == {"spec": spec, "arguments": None}


@pytest.mark.asyncio
async def test_config_reads_training_args(db_client, db_session, tmp_path, monkeypatch):
    config = setup_trainer(tmp_path, monkeypatch)
    rid = await add_run(db_session, {"epochs": 1, "samples": []})
    directory = config.data / "runs" / rid
    directory.mkdir(parents=True)
    arguments = {"learning_rate": 0.0001, "lora_rank": 32, "note": '换行\n"引号"'}
    (directory / "training_args.json").write_text(json.dumps(arguments))
    body = (await db_client.get(f"{BASE}/runs/{rid}/config")).json()
    assert body == {"spec": {"epochs": 1, "samples": {"count": 0}}, "arguments": arguments}


@pytest.mark.asyncio
@pytest.mark.parametrize("content", [b"{not json", b"[1, 2]", b"\xff\xfe", b"42"])
async def test_config_tolerates_garbage_args_file(db_client, db_session, tmp_path, monkeypatch, content):
    config = setup_trainer(tmp_path, monkeypatch)
    rid = await add_run(db_session, {"epochs": 1})
    directory = config.data / "runs" / rid
    directory.mkdir(parents=True)
    (directory / "training_args.json").write_bytes(content)
    response = await db_client.get(f"{BASE}/runs/{rid}/config")
    assert response.status_code == 200 and response.json()["arguments"] is None


@pytest.mark.asyncio
async def test_config_ignores_linked_args_file(db_client, db_session, tmp_path, monkeypatch):
    config = setup_trainer(tmp_path, monkeypatch)
    rid = await add_run(db_session, {"epochs": 1})
    directory = config.data / "runs" / rid
    directory.mkdir(parents=True)
    outside = tmp_path / "secret.json"
    outside.write_text('{"secret": 1}')
    (directory / "training_args.json").symlink_to(outside)
    assert (await db_client.get(f"{BASE}/runs/{rid}/config")).json()["arguments"] is None


@pytest.mark.asyncio
async def test_config_unknown_run_is_404(db_client, tmp_path, monkeypatch):
    setup_trainer(tmp_path, monkeypatch)
    assert (await db_client.get(f"{BASE}/runs/{'c' * 32}/config")).status_code == 404


# ---------------------------------------------------------------- 硬件

def hw_config(tmp_path, gpu=GPU) -> studio.TrainingConfig:
    return studio.TrainingConfig(tmp_path / "storage", None, None, gpu)


def fake_smi(monkeypatch, output=None, error=None, gate=None):
    """假的 studio._read_command:记录 argv;gate 给定时卡在那里,模拟挂住的 nvidia-smi。"""
    calls = []

    async def read(*args, **kwargs):
        calls.append((args, kwargs))
        if gate is not None:
            await gate.wait()
        if error is not None:
            raise error
        return output

    monkeypatch.setattr(studio, "_read_command", read)
    return calls


def fake_meminfo(tmp_path, monkeypatch, content=None):
    path = tmp_path / "meminfo"
    if content is not None:
        path.write_text(content)
    monkeypatch.setattr(studio, "MEMINFO", path)


@pytest.mark.asyncio
async def test_hardware_parses_nvidia_smi_row(tmp_path, monkeypatch):
    calls = fake_smi(monkeypatch, "NVIDIA RTX PRO 6000, 61, 97, 285.40, 600.00, [N/A], 38012, 97887\n")
    fake_meminfo(tmp_path, monkeypatch, "MemTotal:       131072000 kB\nMemFree:  1 kB\nMemAvailable:   65536000 kB\n")
    monkeypatch.setattr(studio.os, "getloadavg", lambda: (3.5, 2.0, 1.0))
    monkeypatch.setattr(studio.os, "cpu_count", lambda: 48)
    result = await studio.hardware(hw_config(tmp_path))
    assert result["gpu"] == {
        "name": "NVIDIA RTX PRO 6000", "temperature_c": 61, "utilization_percent": 97, "power_w": 285.4,
        "power_limit_w": 600.0, "fan_percent": None, "memory_used_mib": 38012, "memory_total_mib": 97887}
    assert result["cpu"] == {"load_1m": 3.5, "cores": 48}
    assert result["memory"] == {"used_mib": (131072000 - 65536000) // 1024, "total_mib": 131072000 // 1024}
    (args, kwargs), = calls
    assert args == ("nvidia-smi", "--id", GPU, "--query-gpu=name,temperature.gpu,utilization.gpu,power.draw,"
                    "power.limit,fan.speed,memory.used,memory.total", "--format=csv,noheader,nounits")


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [FileNotFoundError("nvidia-smi"), TimeoutError(), ValueError("命令返回失败")])
async def test_hardware_without_gpu_or_meminfo(tmp_path, monkeypatch, error):
    fake_smi(monkeypatch, error=error)
    fake_meminfo(tmp_path, monkeypatch)  # 文件不存在(如 macOS)
    result = await studio.hardware(hw_config(tmp_path))
    assert result["gpu"] is None and result["memory"] is None
    assert isinstance(result["cpu"]["load_1m"], float) and result["cpu"]["cores"] >= 1


@pytest.mark.asyncio
@pytest.mark.parametrize("output", ["garbage", "a, b, c, d, e, f, g, h", ""])
async def test_hardware_tolerates_unparseable_smi_output(tmp_path, monkeypatch, output):
    fake_smi(monkeypatch, output)
    fake_meminfo(tmp_path, monkeypatch, "garbage\n")
    result = await studio.hardware(hw_config(tmp_path))
    assert result["gpu"] is None and result["memory"] is None


@pytest.mark.asyncio
async def test_hardware_skips_nvidia_smi_without_training_gpu(tmp_path, monkeypatch):
    calls = fake_smi(monkeypatch, "x")
    fake_meminfo(tmp_path, monkeypatch)
    assert (await studio.hardware(hw_config(tmp_path, gpu="")))["gpu"] is None
    assert (await studio.hardware(hw_config(tmp_path, gpu="0 --help")))["gpu"] is None
    assert calls == []


ROW = "NVIDIA RTX PRO 6000, 40, 0, 20.00, 600.00, 30, 0, 97887"


@pytest.mark.asyncio
async def test_hardware_runs_at_most_one_nvidia_smi(tmp_path, monkeypatch):
    gate = asyncio.Event()
    calls = fake_smi(monkeypatch, ROW, gate=gate)
    fake_meminfo(tmp_path, monkeypatch)
    first = asyncio.create_task(studio.hardware(hw_config(tmp_path)))
    await asyncio.sleep(0)
    # 第一次还在跑:并发的调用立即得到 gpu: None,不再起第二个 nvidia-smi
    others = await asyncio.gather(*(studio.hardware(hw_config(tmp_path)) for _ in range(5)))
    assert [item["gpu"] for item in others] == [None] * 5 and len(calls) == 1
    gate.set()
    assert (await first)["gpu"]["memory_total_mib"] == 97887
    # 结束后下一次调用照常读
    assert (await studio.hardware(hw_config(tmp_path)))["gpu"]["fan_percent"] == 30 and len(calls) == 2


@pytest.mark.asyncio
async def test_hardware_hung_nvidia_smi_returns_none_and_blocks_new_calls(tmp_path, monkeypatch):
    gate = asyncio.Event()  # 永不放行:模拟卡在 D 态、超时也杀不掉的 nvidia-smi
    calls = fake_smi(monkeypatch, ROW, gate=gate)
    fake_meminfo(tmp_path, monkeypatch)
    monkeypatch.setattr(studio, "HARDWARE_WAIT", 0.05)
    result = await studio.hardware(hw_config(tmp_path))
    assert result["gpu"] is None and set(result) == {"gpu", "cpu", "memory"}
    for _ in range(3):
        assert (await studio.hardware(hw_config(tmp_path)))["gpu"] is None
    assert len(calls) == 1
    gate.set()
    await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_hardware_route(db_client, tmp_path, monkeypatch):
    setup_trainer(tmp_path, monkeypatch)
    monkeypatch.setattr(studio, "settings", lambda: hw_config(tmp_path))
    fake_smi(monkeypatch, ROW)
    fake_meminfo(tmp_path, monkeypatch)
    response = await db_client.get(f"{BASE}/hardware")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["gpu"]["fan_percent"] == 30 and body["gpu"]["utilization_percent"] == 0
    assert body["memory"] is None and set(body["cpu"]) == {"load_1m", "cores"}


# ---------------------------------------------------------------- 优化器、触发词、读取进程数、checkpoint 保留数

from .test_training_params import LEGACY_SPEC, command, execute, expected_phase_one, use_db  # noqa: E402

RUNS = f"{BASE}/runs"


def test_default_new_fields_append_nothing(tmp_path):
    spec = {**LEGACY_SPEC, "optimizer": "adamw", "dataset_num_workers": 0, "trigger": None,
            "keep_checkpoints": None}
    assert command(tmp_path, spec) == expected_phase_one(tmp_path)
    # 触发词只改 metadata.json 的描述,绝不进命令行;保留数在训练后由后端执行
    assert command(tmp_path, {**spec, "trigger": 'lau"ren --x', "keep_checkpoints": 2}) == expected_phase_one(tmp_path)


def test_optimizer_maps_to_class_path(tmp_path):
    argv = command(tmp_path, {**LEGACY_SPEC, "optimizer": "sgd"})
    assert argv[argv.index("--customized_optimizer") + 1] == "torch.optim.SGD"
    argv = command(tmp_path, {**LEGACY_SPEC, "optimizer": "adam"})
    assert argv[argv.index("--customized_optimizer") + 1] == "torch.optim.Adam"
    assert argv.count("--customized_optimizer") == 1


def test_dataset_num_workers_maps_to_flag(tmp_path):
    argv = command(tmp_path, {**LEGACY_SPEC, "dataset_num_workers": 4})
    assert argv[argv.index("--dataset_num_workers") + 1] == "4"


TRIGGER_SAMPLES = [{"file": "a.png", "caption": "a photo"}, {"file": "b.png", "caption": "lauren on a beach"},
                   {"file": "c.png", "caption": ""}]


def test_trigger_prefixes_captions_once():
    spec = {"samples": TRIGGER_SAMPLES}
    rows = studio.metadata_rows({**spec, "trigger": "lauren"})
    assert [r["prompt"] for r in rows] == ["lauren, a photo", "lauren on a beach", "lauren"]
    assert [r["image"] for r in rows] == ["a.png", "b.png", "c.png"] and all(set(r) == {"image", "prompt"} for r in rows)
    # 大小写敏感;没有触发词时与原来逐字节一致
    assert studio.metadata_rows({**spec, "trigger": "Lauren"})[1]["prompt"] == "Lauren, lauren on a beach"
    assert studio.metadata_rows(spec) == studio.metadata_rows({**spec, "trigger": None}) == [
        {"image": s["file"], "prompt": s["caption"]} for s in TRIGGER_SAMPLES]
    # 快照里的描述不被改写
    assert TRIGGER_SAMPLES[0]["caption"] == "a photo"


def test_trigger_prefixes_edit_rows():
    samples = [{**sample, "edit_files": [f"in-{sample['file']}"]} for sample in TRIGGER_SAMPLES]
    rows = studio.metadata_rows({"mode": "edit", "samples": samples, "trigger": "lauren"})
    assert rows == [
        {"image": "a.png", "edit_image": ["in-a.png"], "prompt": "lauren, a photo"},
        {"image": "b.png", "edit_image": ["in-b.png"], "prompt": "lauren on a beach"},
        {"image": "c.png", "edit_image": ["in-c.png"], "prompt": "lauren"},
    ]


@pytest.mark.asyncio
async def test_new_fields_recorded_in_spec_and_view(db_client, db_session, tmp_path, monkeypatch):
    setup_trainer(tmp_path, monkeypatch)
    dataset_id, sample_id = await create_sample(db_client)
    trigger = '  "lau\'ren" \\ 触发  '
    response = await db_client.post(RUNS, json={
        "name": "参数", "dataset_id": dataset_id, "sample_ids": [sample_id], "optimizer": "adam",
        "dataset_num_workers": 2, "trigger": trigger, "keep_checkpoints": 3,
    })
    assert response.status_code == 202, response.text
    view = response.json()
    assert (view["optimizer"], view["trigger"], view["keep_checkpoints"]) == ("adam", trigger.strip(), 3)
    run = await db_session.get(TrainingRun, view["id"])
    assert {key: run.spec[key] for key in ("optimizer", "dataset_num_workers", "trigger", "keep_checkpoints")} == {
        "optimizer": "adam", "dataset_num_workers": 2, "trigger": trigger.strip(), "keep_checkpoints": 3}
    assert (await db_client.get(f"{RUNS}/{view['id']}")).json()["trigger"] == trigger.strip()


@pytest.mark.asyncio
async def test_view_defaults_for_legacy_spec(db_client, db_session, tmp_path, monkeypatch):
    setup_trainer(tmp_path, monkeypatch)
    rid = await add_run(db_session, {"epochs": 1, "repeat": 1, "samples": []})
    view = (await db_client.get(f"{RUNS}/{rid}")).json()
    assert (view["optimizer"], view["trigger"], view["keep_checkpoints"]) == ("adamw", None, None)


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", ["", "   ", "a\nb", "a\rb", "a\x00b", "x" * 101])
async def test_trigger_validation(db_client, tmp_path, monkeypatch, bad):
    setup_trainer(tmp_path, monkeypatch)
    dataset_id, sample_id = await create_sample(db_client)
    response = await db_client.post(RUNS, json={
        "name": "触发词", "dataset_id": dataset_id, "sample_ids": [sample_id], "trigger": bad})
    assert response.status_code == 422, response.text  # 触发词规则由路由显式判定
    assert (await db_client.get(RUNS)).json() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("extra", [{"optimizer": "lion"}, {"dataset_num_workers": 9}, {"dataset_num_workers": -1},
                                   {"keep_checkpoints": 0}, {"keep_checkpoints": 101}])
async def test_new_fields_bounds(db_client, tmp_path, monkeypatch, extra):
    setup_trainer(tmp_path, monkeypatch)
    dataset_id, sample_id = await create_sample(db_client)
    response = await db_client.post(RUNS, json={
        "name": "范围", "dataset_id": dataset_id, "sample_ids": [sample_id], **extra})
    assert response.status_code in (400, 422), response.text


def touch(directory, *names):
    directory.mkdir(parents=True, exist_ok=True)
    for name in names:
        (directory / name).write_bytes(name.encode())


def test_prune_keeps_latest_numerically(tmp_path):
    touch(tmp_path, "step-1000.safetensors", "step-2000.safetensors", "step-500.safetensors", "step-1500.safetensors")
    assert studio.prune_checkpoints(tmp_path, 2) == ["step-500.safetensors", "step-1000.safetensors"]
    assert sorted(path.name for path in tmp_path.iterdir()) == ["step-1500.safetensors", "step-2000.safetensors"]
    assert studio.prune_checkpoints(tmp_path, 2) == []
    assert studio.prune_checkpoints(tmp_path, 5) == []


def test_prune_prefers_final_epoch_over_steps(tmp_path):
    touch(tmp_path, "epoch-0.safetensors", "epoch-10.safetensors", "epoch-2.safetensors", "step-900.safetensors")
    assert studio.prune_checkpoints(tmp_path, 1) == [
        "step-900.safetensors", "epoch-0.safetensors", "epoch-2.safetensors"]
    assert [path.name for path in tmp_path.iterdir()] == ["epoch-10.safetensors"]


def test_prune_ignores_foreign_files_and_symlinks(tmp_path):
    outside = tmp_path / "outside"
    touch(outside, "step-1.safetensors")
    run = tmp_path / "run"
    touch(run, "step-2.safetensors", "step-3.safetensors", "loss.csv", "train.log", "step-1.safetensors.bak",
          "step-x.safetensors", "lora.safetensors")
    (run / "step-0.safetensors").symlink_to(outside / "step-1.safetensors")
    (run / "step-4.safetensors").mkdir()
    assert studio.prune_checkpoints(run, 1) == ["step-2.safetensors"]
    assert sorted(path.name for path in run.iterdir()) == [
        "lora.safetensors", "loss.csv", "step-0.safetensors", "step-1.safetensors.bak", "step-3.safetensors",
        "step-4.safetensors", "step-x.safetensors", "train.log"]
    assert (outside / "step-1.safetensors").is_file()


def test_prune_logs_and_continues_when_delete_fails(tmp_path, monkeypatch, caplog):
    touch(tmp_path, "step-1.safetensors", "step-2.safetensors", "step-3.safetensors")
    original = studio.Path.unlink

    def unlink(self, *args, **kwargs):
        if self.name == "step-1.safetensors":
            raise PermissionError("denied")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(studio.Path, "unlink", unlink)
    assert studio.prune_checkpoints(tmp_path, 1) == ["step-2.safetensors"]
    assert "step-1.safetensors" in caplog.text
    assert studio.prune_checkpoints(tmp_path / "missing", 1) == []


MULTI_EPOCH_TRAINER = """
import pathlib, sys
args = sys.argv
target = pathlib.Path(args[args.index('--output_path') + 1])
(target / 'loss.csv').write_text('step,key,value\\n1,loss,0.25\\n')
for epoch in range(int(args[args.index('--num_epochs') + 1])):
    (target / f'epoch-{epoch}.safetensors').write_bytes(b'checkpoint')
"""


async def train_with_keep(client, db_session, tmp_path, monkeypatch, **extra):
    config = setup_trainer(tmp_path, monkeypatch)
    (config.trainer / studio.TRAINER_SCRIPT).write_text(MULTI_EPOCH_TRAINER)
    use_db(db_session, monkeypatch)
    dataset_id, sample_id = await create_sample(client)
    response = await client.post(RUNS, json={
        "name": "保留", "dataset_id": dataset_id, "sample_ids": [sample_id], "epochs": 3, **extra})
    assert response.status_code == 202, response.text
    run = await execute(config, response.json()["id"])
    return config, dataset_id, sample_id, run


@pytest.mark.asyncio
async def test_keep_checkpoints_applies_before_samples(db_client, db_session, tmp_path, monkeypatch):
    auto = {"prompts": ["一只猫"], "seed": 7, "size": 512, "steps": 5}
    config, _, _, run = await train_with_keep(db_client, db_session, tmp_path, monkeypatch,
                                              keep_checkpoints=1, auto_samples=auto)
    assert run.status == "completed" and run.error is None
    view = (await db_client.get(f"{RUNS}/{run.id}")).json()
    assert view["artifacts"] == ["epoch-2.safetensors"]
    samples = next(item for item in (await db_client.get(RUNS)).json() if item["kind"] == "samples")
    assert samples["checkpoints"] == ["epoch-2.safetensors"]


@pytest.mark.asyncio
async def test_without_keep_checkpoints_nothing_is_pruned(db_client, db_session, tmp_path, monkeypatch):
    _, _, _, run = await train_with_keep(db_client, db_session, tmp_path, monkeypatch)
    assert run.status == "completed"
    assert (await db_client.get(f"{RUNS}/{run.id}")).json()["artifacts"] == [
        "epoch-0.safetensors", "epoch-1.safetensors", "epoch-2.safetensors"]


@pytest.mark.asyncio
async def test_prune_failure_does_not_fail_the_run(db_client, db_session, tmp_path, monkeypatch):
    def broken(*_args):
        raise OSError("disk gone")

    monkeypatch.setattr(studio, "prune_checkpoints", broken)
    _, _, _, run = await train_with_keep(db_client, db_session, tmp_path, monkeypatch, keep_checkpoints=1)
    assert run.status == "completed" and run.error is None


@pytest.mark.asyncio
async def test_pruned_checkpoint_is_reported_not_500(db_client, db_session, tmp_path, monkeypatch):
    lora_root = tmp_path / "loras"
    (lora_root / "qwen2.1").mkdir(parents=True)
    monkeypatch.setenv("NOUS_TRAINING_LORA_ROOT", str(lora_root))
    config, dataset_id, sample_id, run = await train_with_keep(db_client, db_session, tmp_path, monkeypatch,
                                                               keep_checkpoints=1)
    # 排队时 checkpoint 还在、执行时已被裁掉的预览与测试器任务
    common = {"prompt": "一只猫", "seed": 1, "size": 512, "steps": 5, "edit_images": [],
              "gpu": config.gpu, "model_path": str(config.models)}
    queued_preview = await add_run(db_session, {**common, "kind": "preview", "source_run": run.id,
                                                "checkpoint": "epoch-0.safetensors"}, dataset_id)
    queued_test = await add_run(db_session, {**common, "kind": "test", "loras": [
        {"run": run.id, "checkpoint": "epoch-0.safetensors", "strength": 1.0}]})
    for rid in (queued_preview, queued_test):
        await studio._update(rid, {"status": "queued"}, ("completed",))

    pruned = "epoch-0.safetensors"
    resume = await db_client.post(RUNS, json={"name": "续训", "dataset_id": dataset_id, "sample_ids": [sample_id],
                                              "resume_run": run.id, "resume_checkpoint": pruned})
    preview = await db_client.post(f"{RUNS}/{run.id}/preview", json={"checkpoint": pruned, "prompt": "一只猫"})
    tester = await db_client.post(f"{BASE}/tests", json={"name": "测试", "prompt": "一只猫", "loras": [
        {"run": run.id, "checkpoint": pruned, "strength": 1.0}]})
    for response in (resume, preview, tester):
        assert response.status_code == 404, response.text
        assert response.json()["error"]["message"] == "Checkpoint 不存在"

    failed_preview = await execute(config, queued_preview)
    assert failed_preview.status == "failed" and failed_preview.error == "选定的 checkpoint 不存在"
    failed_test = await execute(config, queued_test)
    assert failed_test.status == "failed" and failed_test.error == f"选定的 LoRA 文件不存在:{pruned}"
    # 保留下来的最终权重照常可用
    kept = await db_client.post(f"{RUNS}/{run.id}/preview", json={"checkpoint": "epoch-2.safetensors", "prompt": "猫"})
    assert kept.status_code == 202, kept.text
