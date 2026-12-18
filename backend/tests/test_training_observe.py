"""训练观测:任务备注、配置视图、硬件读数。"""

import json
import subprocess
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


def fake_smi(monkeypatch, output=None, error=None):
    calls = []

    def run(args, **kwargs):
        calls.append((args, kwargs))
        if error is not None:
            raise error
        return subprocess.CompletedProcess(args, 0, stdout=output, stderr="")

    monkeypatch.setattr(studio.subprocess, "run", run)
    return calls


def fake_meminfo(tmp_path, monkeypatch, content=None):
    path = tmp_path / "meminfo"
    if content is not None:
        path.write_text(content)
    monkeypatch.setattr(studio, "MEMINFO", path)


def test_hardware_parses_nvidia_smi_row(tmp_path, monkeypatch):
    calls = fake_smi(monkeypatch, "NVIDIA RTX PRO 6000, 61, 97, 285.40, 600.00, [N/A], 38012, 97887\n")
    fake_meminfo(tmp_path, monkeypatch, "MemTotal:       131072000 kB\nMemFree:  1 kB\nMemAvailable:   65536000 kB\n")
    monkeypatch.setattr(studio.os, "getloadavg", lambda: (3.5, 2.0, 1.0))
    monkeypatch.setattr(studio.os, "cpu_count", lambda: 48)
    result = studio.hardware(hw_config(tmp_path))
    assert result["gpu"] == {
        "name": "NVIDIA RTX PRO 6000", "temperature_c": 61, "utilization_percent": 97, "power_w": 285.4,
        "power_limit_w": 600.0, "fan_percent": None, "memory_used_mib": 38012, "memory_total_mib": 97887}
    assert result["cpu"] == {"load_1m": 3.5, "cores": 48}
    assert result["memory"] == {"used_mib": (131072000 - 65536000) // 1024, "total_mib": 131072000 // 1024}
    (args, kwargs), = calls
    assert args == ["nvidia-smi", "--id", GPU, "--query-gpu=name,temperature.gpu,utilization.gpu,power.draw,"
                    "power.limit,fan.speed,memory.used,memory.total", "--format=csv,noheader,nounits"]
    assert kwargs.get("timeout")


@pytest.mark.parametrize("error", [FileNotFoundError("nvidia-smi"), subprocess.TimeoutExpired("nvidia-smi", 8),
                                   subprocess.CalledProcessError(9, "nvidia-smi")])
def test_hardware_without_gpu_or_meminfo(tmp_path, monkeypatch, error):
    fake_smi(monkeypatch, error=error)
    fake_meminfo(tmp_path, monkeypatch)  # 文件不存在(如 macOS)
    result = studio.hardware(hw_config(tmp_path))
    assert result["gpu"] is None and result["memory"] is None
    assert isinstance(result["cpu"]["load_1m"], float) and result["cpu"]["cores"] >= 1


@pytest.mark.parametrize("output", ["garbage", "a, b, c, d, e, f, g, h", ""])
def test_hardware_tolerates_unparseable_smi_output(tmp_path, monkeypatch, output):
    fake_smi(monkeypatch, output)
    fake_meminfo(tmp_path, monkeypatch, "garbage\n")
    result = studio.hardware(hw_config(tmp_path))
    assert result["gpu"] is None and result["memory"] is None


def test_hardware_skips_nvidia_smi_without_training_gpu(tmp_path, monkeypatch):
    calls = fake_smi(monkeypatch, "x")
    fake_meminfo(tmp_path, monkeypatch)
    assert studio.hardware(hw_config(tmp_path, gpu=""))["gpu"] is None
    assert studio.hardware(hw_config(tmp_path, gpu="0 --help"))["gpu"] is None
    assert calls == []


@pytest.mark.asyncio
async def test_hardware_route(db_client, tmp_path, monkeypatch):
    setup_trainer(tmp_path, monkeypatch)
    monkeypatch.setattr(studio, "settings", lambda: hw_config(tmp_path))
    fake_smi(monkeypatch, "NVIDIA RTX PRO 6000, 40, 0, 20.00, 600.00, 30, 0, 97887")
    fake_meminfo(tmp_path, monkeypatch)
    response = await db_client.get(f"{BASE}/hardware")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["gpu"]["fan_percent"] == 30 and body["gpu"]["utilization_percent"] == 0
    assert body["memory"] is None and set(body["cpu"]) == {"load_1m", "cores"}
