"""LoRA 测试器(kind: "test"):LoRA 列表、提交校验、执行期重新校验、可空 dataset_id、预览强度。"""

import json
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from sqlalchemy import text

from src.models.training import TrainingRun
from src.services import training_datasets as ds
from src.services import training_preview
from src.services import training_studio as studio

from .test_training_edit import fresh_png, upload_inputs
from .test_training_params import execute, load_run, seed_source, use_db
from .test_training_studio import create_sample, setup_trainer

BASE = "/api/v1/training"
RUNS = f"{BASE}/runs"
RUN = "a" * 32
FAKE_PREVIEW = """
import json, pathlib, sys
config = json.loads(pathlib.Path(sys.argv[1]).read_text())
for item in config["loras"]:
    assert pathlib.Path(item["path"]).is_file()
output = pathlib.Path(config["output"])
for name in ("base", "lora"):
    (output / f"{name}.png").write_bytes(name.encode())
"""


def lora_root(tmp_path, monkeypatch) -> Path:
    root = tmp_path / "loras"
    (root / "qwen2.1").mkdir(parents=True)
    monkeypatch.setenv("NOUS_TRAINING_LORA_ROOT", str(root))
    return root


def use_fake_preview(tmp_path, monkeypatch):
    fake = tmp_path / "fake_preview.py"
    fake.write_text(FAKE_PREVIEW)
    monkeypatch.setattr(studio, "PREVIEW_SCRIPT", fake)


def body_for(loras, **extra):
    return {"name": "对照", "loras": loras, "prompt": "一只猫", "seed": 3, "size": 512, "steps": 5, **extra}


async def source_run(client, db_session, config):
    """一个已完成的训练任务,目录里有 epoch-0.safetensors。"""
    dataset_id, _ = await create_sample(client)
    return dataset_id, await seed_source(db_session, config, dataset_id)


# ---------------------------------------------------------------- GET /loras

@pytest.mark.asyncio
async def test_list_loras_only_regular_safetensors(db_client, tmp_path, monkeypatch):
    setup_trainer(tmp_path, monkeypatch)
    root = lora_root(tmp_path, monkeypatch)
    folder = root / "qwen2.1"
    (folder / "b 风格.safetensors").write_bytes(b"bb")
    (folder / "a.safetensors").write_bytes(b"aaa")
    (folder / "b.txt").write_bytes(b"x")
    (tmp_path / "elsewhere.safetensors").write_bytes(b"x")
    (folder / "c.safetensors").symlink_to(tmp_path / "elsewhere.safetensors")
    (folder / "d").mkdir()
    (folder / "d" / "e.safetensors").write_bytes(b"x")
    (folder / "f.safetensors").mkdir()
    (root / "other").mkdir()
    (root / "other" / "g.safetensors").write_bytes(b"x")
    response = await db_client.get(f"{BASE}/loras")
    assert response.status_code == 200
    body = response.json()
    assert body["root_configured"] is True
    assert [item["file"] for item in body["items"]] == ["qwen2.1/a.safetensors", "qwen2.1/b 风格.safetensors"]
    assert body["items"][0]["size"] == 3 and body["items"][0]["modified_at"]


@pytest.mark.asyncio
async def test_loras_without_root(db_client, tmp_path, monkeypatch):
    setup_trainer(tmp_path, monkeypatch)
    monkeypatch.delenv("NOUS_TRAINING_LORA_ROOT", raising=False)
    assert (await db_client.get(f"{BASE}/loras")).json() == {"root_configured": False, "items": []}


# ---------------------------------------------------------------- POST /tests 校验

@pytest.mark.asyncio
@pytest.mark.parametrize("lora", [
    {"file": "qwen2.1/../x.safetensors"}, {"file": "/etc/passwd"}, {"file": "qwen2.1/a.txt"},
    {"file": "other/a.safetensors"}, {"file": "qwen2.1/a.safetensors\n"}, {},
    {"run": RUN, "checkpoint": "epoch-0.safetensors", "file": "qwen2.1/a.safetensors"},
    {"run": RUN}, {"checkpoint": "epoch-0.safetensors"}, {"file": "qwen2.1/a.safetensors", "strength": 2.5},
    {"file": "qwen2.1/a.safetensors", "strength": -0.1},
])
async def test_test_rejects_bad_lora(db_client, tmp_path, monkeypatch, lora):
    setup_trainer(tmp_path, monkeypatch)
    root = lora_root(tmp_path, monkeypatch)
    (root / "qwen2.1" / "a.safetensors").write_bytes(b"x")
    (tmp_path / "x.safetensors").write_bytes(b"x")
    response = await db_client.post(f"{BASE}/tests", json=body_for([lora]))
    assert response.status_code in (400, 422), response.text
    assert (await db_client.get(RUNS)).json() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("name", [
    "qwen2.1/../x.safetensors", "qwen2.1/a/b.safetensors", "qwen2.1/.hidden.safetensors", "qwen2.1/a\\b.safetensors",
    "qwen2.1/a\nb.safetensors", "/etc/passwd", "other/a.safetensors", "qwen2.1/a.txt",
])
async def test_test_rejects_library_names_that_are_not_one_component(db_client, tmp_path, monkeypatch, name):
    setup_trainer(tmp_path, monkeypatch)
    root = lora_root(tmp_path, monkeypatch)
    (root / "qwen2.1" / "a").mkdir()
    (root / "qwen2.1" / "a" / "b.safetensors").write_bytes(b"x")
    (root / "qwen2.1" / ".hidden.safetensors").write_bytes(b"x")
    (root / "x.safetensors").write_bytes(b"x")
    response = await db_client.post(f"{BASE}/tests", json=body_for([{"file": name}]))
    assert response.status_code == 422, response.text
    assert (await db_client.get(RUNS)).json() == []


@pytest.mark.asyncio
async def test_library_accepts_punctuation_in_file_names(db_client, tmp_path, monkeypatch):
    setup_trainer(tmp_path, monkeypatch)
    root = lora_root(tmp_path, monkeypatch)
    name = "qwen2.1/Qwen2.1_换脸换头(2合1)_GH_v1.0.safetensors"
    (root / name).write_bytes(b"x")
    assert [item["file"] for item in (await db_client.get(f"{BASE}/loras")).json()["items"]] == [name]
    response = await db_client.post(f"{BASE}/tests", json=body_for([{"file": name}]))
    assert response.status_code == 202, response.text


@pytest.mark.asyncio
async def test_library_skips_undecodable_names(db_client, tmp_path, monkeypatch):
    setup_trainer(tmp_path, monkeypatch)
    root = lora_root(tmp_path, monkeypatch)
    (root / "qwen2.1" / "a.safetensors").write_bytes(b"x")
    undecodable = os.fsdecode(b"\xb6.safetensors")  # 非 UTF-8(如 GBK)文件名 → 孤立代理
    try:
        (root / "qwen2.1" / undecodable).write_bytes(b"x")
    except (OSError, UnicodeEncodeError) as exc:
        pytest.skip(f"test filesystem refuses non-UTF-8 file names: {exc}")
    response = await db_client.get(f"{BASE}/loras")
    assert response.status_code == 200, response.text
    assert [item["file"] for item in response.json()["items"]] == ["qwen2.1/a.safetensors"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("name", "status"), [
    ("\udcb6", 400),  # pydantic 已拒孤立代理(不是合法字符串);名字规则里的排除管的是列目录
    ("a\u2028b", 422), ("a\x85", 422), ("a\u202eb", 422), ("a\u2066b", 422),
])
async def test_test_rejects_surrogates_and_invisible_controls(db_client, tmp_path, monkeypatch, name, status):
    setup_trainer(tmp_path, monkeypatch)
    lora_root(tmp_path, monkeypatch)
    # 孤立代理只能以 JSON 转义(\udcb6)发出:ensure_ascii 的 json.dumps 正是这样编码
    body = json.dumps(body_for([{"file": f"qwen2.1/{name}.safetensors"}]))
    response = await db_client.post(f"{BASE}/tests", content=body, headers={"content-type": "application/json"})
    assert response.status_code == status, response.text
    assert not studio.LORA_FILE.fullmatch(f"qwen2.1/{name}.safetensors")
    assert (await db_client.get(RUNS)).json() == []


@pytest.mark.asyncio
async def test_test_treats_an_overlong_library_name_as_missing(db_client, tmp_path, monkeypatch):
    setup_trainer(tmp_path, monkeypatch)
    lora_root(tmp_path, monkeypatch)
    # 300 个字符超过单个文件名 255 字节的上限(ENAMETOOLONG),请求体仍在 file 的 300 字符上限之内
    name = f"qwen2.1/{'长' * 100}.safetensors"
    assert studio.lora_library_file(f"qwen2.1/{'a' * 300}.safetensors") is None
    response = await db_client.post(f"{BASE}/tests", json=body_for([{"file": name}]))
    assert response.status_code == 404, response.text
    assert (await db_client.get(RUNS)).json() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("loras", [[], [{"file": "qwen2.1/a.safetensors"}] * 4])
async def test_test_requires_one_to_three_loras(db_client, tmp_path, monkeypatch, loras):
    setup_trainer(tmp_path, monkeypatch)
    root = lora_root(tmp_path, monkeypatch)
    (root / "qwen2.1" / "a.safetensors").write_bytes(b"x")
    assert (await db_client.post(f"{BASE}/tests", json=body_for(loras))).status_code in (400, 422)


@pytest.mark.asyncio
async def test_test_rejects_missing_or_linked_library_file(db_client, tmp_path, monkeypatch):
    setup_trainer(tmp_path, monkeypatch)
    root = lora_root(tmp_path, monkeypatch)
    (tmp_path / "x.safetensors").write_bytes(b"x")
    (root / "qwen2.1" / "link.safetensors").symlink_to(tmp_path / "x.safetensors")
    for name in ("missing", "link"):
        response = await db_client.post(f"{BASE}/tests", json=body_for([{"file": f"qwen2.1/{name}.safetensors"}]))
        assert response.status_code == 404, name
    monkeypatch.delenv("NOUS_TRAINING_LORA_ROOT")
    response = await db_client.post(f"{BASE}/tests", json=body_for([{"file": "qwen2.1/x.safetensors"}]))
    assert response.status_code == 409


@pytest.mark.asyncio
async def test_test_checks_the_source_run(db_client, db_session, tmp_path, monkeypatch):
    config = setup_trainer(tmp_path, monkeypatch)
    dataset_id, source = await source_run(db_client, db_session, config)
    missing = await db_client.post(f"{BASE}/tests", json=body_for([{"run": source, "checkpoint": "epoch-9.safetensors"}]))
    assert missing.status_code == 404
    unknown = await db_client.post(f"{BASE}/tests", json=body_for([{"run": "0" * 32, "checkpoint": "epoch-0.safetensors"}]))
    assert unknown.status_code == 404
    preview = await seed_source(db_session, config, dataset_id, kind="preview")
    rejected = await db_client.post(f"{BASE}/tests", json=body_for([{"run": preview, "checkpoint": "epoch-0.safetensors"}]))
    assert rejected.status_code == 422


# ---------------------------------------------------------------- 执行

@pytest.mark.asyncio
async def test_test_run_writes_loras_with_strength(db_client, db_session, tmp_path, monkeypatch):
    config = setup_trainer(tmp_path, monkeypatch)
    use_db(db_session, monkeypatch)
    use_fake_preview(tmp_path, monkeypatch)
    root = lora_root(tmp_path, monkeypatch)
    (root / "qwen2.1" / "a.safetensors").write_bytes(b"library")
    _, source = await source_run(db_client, db_session, config)
    response = await db_client.post(f"{BASE}/tests", json=body_for([
        {"run": source, "checkpoint": "epoch-0.safetensors", "strength": 0.6},
        {"file": "qwen2.1/a.safetensors", "strength": 1.2},
    ]))
    assert response.status_code == 202, response.text
    test_id = response.json()["id"]
    spec = (await load_run(test_id)).spec
    assert spec["kind"] == "test" and "trainer" not in spec and spec["edit_images"] == []
    assert spec["loras"] == [{"run": source, "checkpoint": "epoch-0.safetensors", "strength": 0.6},
                             {"file": "qwen2.1/a.safetensors", "strength": 1.2}]
    run = await execute(config, test_id)
    assert run.status == "completed", run.error
    run_dir = config.data / "runs" / test_id
    config_json = json.loads((run_dir / "preview.json").read_text())
    assert [(Path(x["path"]).name, x["strength"]) for x in config_json["loras"]] == [
        ("epoch-0.safetensors", 0.6), ("a.safetensors", 1.2)]
    assert "checkpoint" not in config_json and config_json["prompt"] == "一只猫"
    view = (await db_client.get(f"{RUNS}/{test_id}")).json()
    assert view["kind"] == "test" and view["dataset_id"] is None and view["total_steps"] == 2
    assert view["step"] == 2 and view["loras"] == spec["loras"]
    assert (await db_client.get(f"{RUNS}/{test_id}/preview/lora")).content == b"lora"


@pytest.mark.asyncio
async def test_test_allows_zero_strength_and_uploaded_inputs(db_client, db_session, tmp_path, monkeypatch):
    setup_trainer(tmp_path, monkeypatch)
    root = lora_root(tmp_path, monkeypatch)
    (root / "qwen2.1" / "a.safetensors").write_bytes(b"x")
    dataset_id, _ = await create_sample(db_client)
    owner = TrainingRun(id=uuid4().hex, dataset_id=dataset_id, name="编辑", status="completed",
                        spec={"mode": "edit", "samples": []})
    plain = TrainingRun(id=uuid4().hex, dataset_id=dataset_id, name="普通", status="completed", spec={"samples": []})
    db_session.add_all([owner, plain])
    await db_session.commit()
    token = (await upload_inputs(db_client, owner.id, fresh_png())).json()["token"]
    lora = [{"file": "qwen2.1/a.safetensors", "strength": 0}]
    for extra, status in (({"inputs_token": token}, 422), ({"inputs_run": owner.id}, 422),
                          ({"inputs_token": token, "inputs_run": plain.id}, 422),
                          ({"inputs_token": token, "inputs_run": "0" * 32}, 404),
                          ({"inputs_token": "b" * 32, "inputs_run": owner.id}, 404)):
        response = await db_client.post(f"{BASE}/tests", json=body_for(lora, **extra))
        assert response.status_code == status, (extra, response.text)
    response = await db_client.post(f"{BASE}/tests", json=body_for(lora, inputs_token=token, inputs_run=owner.id))
    assert response.status_code == 202, response.text
    spec = (await db_session.get(TrainingRun, response.json()["id"])).spec
    assert spec["edit_images"] == [f"preview-inputs/{token}/1.png"] and spec["loras"][0]["strength"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["remove", "symlink"])
async def test_test_fails_readably_when_file_removed_while_queued(db_client, db_session, tmp_path, monkeypatch,
                                                                  change):
    config = setup_trainer(tmp_path, monkeypatch)
    use_db(db_session, monkeypatch)
    root = lora_root(tmp_path, monkeypatch)
    target = root / "qwen2.1" / "a.safetensors"
    target.write_bytes(b"x")
    response = await db_client.post(f"{BASE}/tests", json=body_for([{"file": "qwen2.1/a.safetensors"}]))
    assert response.status_code == 202, response.text
    target.unlink()
    if change == "symlink":
        (tmp_path / "x.safetensors").write_bytes(b"x")
        target.symlink_to(tmp_path / "x.safetensors")
    spawn = AsyncMock()
    monkeypatch.setattr(studio.asyncio, "create_subprocess_exec", spawn)
    run = await execute(config, response.json()["id"])
    assert run.status == "failed" and "LoRA 文件不存在" in run.error and "qwen2.1/a.safetensors" in run.error
    spawn.assert_not_called()


@pytest.mark.asyncio
async def test_test_fails_readably_when_checkpoint_removed_while_queued(db_client, db_session, tmp_path, monkeypatch):
    config = setup_trainer(tmp_path, monkeypatch)
    use_db(db_session, monkeypatch)
    _, source = await source_run(db_client, db_session, config)
    response = await db_client.post(f"{BASE}/tests", json=body_for([{"run": source, "checkpoint": "epoch-0.safetensors"}]))
    assert response.status_code == 202, response.text
    (config.data / "runs" / source / "epoch-0.safetensors").unlink()
    spawn = AsyncMock()
    monkeypatch.setattr(studio.asyncio, "create_subprocess_exec", spawn)
    run = await execute(config, response.json()["id"])
    assert run.status == "failed" and run.error == "选定的 LoRA 文件不存在:epoch-0.safetensors"
    spawn.assert_not_called()


# ---------------------------------------------------------------- 可空 dataset_id

@pytest.mark.asyncio
async def test_runs_list_and_detail_tolerate_null_dataset(db_client, db_session, tmp_path, monkeypatch):
    config = setup_trainer(tmp_path, monkeypatch)
    root = lora_root(tmp_path, monkeypatch)
    (root / "qwen2.1" / "a.safetensors").write_bytes(b"x")
    dataset_id, source = await source_run(db_client, db_session, config)
    queued = await db_client.post(f"{BASE}/tests", json=body_for([{"file": "qwen2.1/a.safetensors"}]))
    test_id = queued.json()["id"]
    runs = (await db_client.get(RUNS)).json()
    assert {item["id"]: item["dataset_id"] for item in runs} == {test_id: None, source: dataset_id}
    detail = await db_client.get(f"{RUNS}/{test_id}")
    assert detail.status_code == 200 and detail.json()["dataset_id"] is None
    # 删除保护只看本数据集的 run:无数据集的测试任务既不报错也不混进来
    assert await ds.referenced_files(db_session, dataset_id) == {"a.png"}
    cancelled = await db_client.post(f"{RUNS}/{test_id}/cancel")
    assert cancelled.status_code == 200 and cancelled.json()["status"] == "cancelled"
    retried = await db_client.post(f"{RUNS}/{test_id}/retry")
    assert retried.status_code == 202, retried.text
    again = retried.json()
    assert again["kind"] == "test" and again["dataset_id"] is None and again["loras"] == [
        {"file": "qwen2.1/a.safetensors", "strength": 1.0}]
    # 测试任务不能当续训或预览的来源,也不能上传编辑输入图
    assert (await db_client.post(f"{RUNS}/{test_id}/preview", json={
        "checkpoint": "epoch-0.safetensors", "prompt": "x"})).status_code == 409
    assert (await upload_inputs(db_client, test_id, fresh_png())).status_code == 409


@pytest.mark.asyncio
async def test_publish_refuses_test_runs(db_client, db_session, tmp_path, monkeypatch):
    config = setup_trainer(tmp_path, monkeypatch)
    lora_root(tmp_path, monkeypatch)
    run = TrainingRun(id=uuid4().hex, dataset_id=None, name="测试", status="completed", spec={
        "kind": "test", "loras": [{"file": "qwen2.1/a.safetensors", "strength": 1.0}], "prompt": "x", "seed": 1,
        "size": 512, "steps": 5, "edit_images": []})
    db_session.add(run)
    await db_session.commit()
    (config.data / "runs" / run.id).mkdir(parents=True)
    response = await db_client.post(f"{RUNS}/{run.id}/publish", json={"filename": "x"})
    assert response.status_code == 409


# ---------------------------------------------------------------- 预览强度

@pytest.mark.asyncio
async def test_preview_strength_defaults_to_one_and_is_forwarded(db_client, db_session, tmp_path, monkeypatch):
    config = setup_trainer(tmp_path, monkeypatch)
    _, source = await source_run(db_client, db_session, config)
    for extra, strength in (({}, 1.0), ({"strength": 0.5}, 0.5)):
        response = await db_client.post(f"{RUNS}/{source}/preview", json={
            "checkpoint": "epoch-0.safetensors", "prompt": "x", **extra})
        assert response.status_code == 202, response.text
        spec = (await db_session.get(TrainingRun, response.json()["id"])).spec
        assert spec["strength"] == strength
        output = tmp_path / f"out-{strength}"
        output.mkdir()
        studio.preview_command(config, tmp_path / "model", output, spec)
        config_json = json.loads((output / "preview.json").read_text())
        assert config_json["loras"] == [
            {"path": str(config.data / "runs" / source / "epoch-0.safetensors"), "strength": strength}]
    for bad in (-0.1, 2.01):
        response = await db_client.post(f"{RUNS}/{source}/preview", json={
            "checkpoint": "epoch-0.safetensors", "prompt": "x", "strength": bad})
        assert response.status_code in (400, 422)


def test_legacy_preview_spec_still_builds_command(tmp_path):
    config = studio.TrainingConfig(tmp_path / "data", tmp_path / "trainer", tmp_path / "models", "GPU-x")
    checkpoint = config.data / "runs" / "src" / "epoch-0.safetensors"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"x")
    output = tmp_path / "out"
    output.mkdir()
    spec = {"source_run": "src", "checkpoint": "epoch-0.safetensors", "prompt": "p", "seed": 1, "size": 512,
            "steps": 5}
    argv = studio.preview_command(config, tmp_path / "model", output, spec)
    assert argv == [str(config.trainer / ".venv/bin/python"), str(studio.PREVIEW_SCRIPT), str(output / "preview.json")]
    config_json = json.loads((output / "preview.json").read_text())
    assert config_json["loras"] == [{"path": str(checkpoint), "strength": 1.0}]


# ---------------------------------------------------------------- 预览脚本

def fake_preview_modules(monkeypatch, calls, *, bad=None):
    class Result:
        def save(self, path):
            Path(path).write_bytes(b"png")

    class Pipe:
        device, torch_dtype, dit = "cuda", "bf16", object()

        @classmethod
        def from_pretrained(cls, **_kwargs):
            return cls()

        def lora_loader(self, **_kwargs):
            return SimpleNamespace(convert_state_dict=lambda state: state)

        def load_lora(self, module, state_dict, alpha, hotload):
            assert module is self.dit and hotload is False
            calls.append(("load_lora", state_dict["name"], alpha))

        def __call__(self, prompt, **_kwargs):
            calls.append(("render", prompt))
            return Result()

    def validate(_module, weights):
        if weights["name"] == bad:
            raise ValueError("LoRA 参数与底模不匹配：x")
        return 1

    pipeline = ModuleType("diffsynth.pipelines.qwen_image_21")
    pipeline.ModelConfig = lambda path: path
    pipeline.QwenImage21Pipeline = Pipe
    safetensors_torch = ModuleType("safetensors.torch")
    safetensors_torch.load_file = lambda path, device: {"name": Path(path).name}
    for name, module in {"torch": SimpleNamespace(bfloat16="bf16"), "diffsynth": ModuleType("diffsynth"),
                         "diffsynth.pipelines": ModuleType("diffsynth.pipelines"),
                         "diffsynth.pipelines.qwen_image_21": pipeline,
                         "safetensors": ModuleType("safetensors"), "safetensors.torch": safetensors_torch}.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(training_preview, "validate_lora_targets", validate)


def run_preview_script(tmp_path, monkeypatch, config):
    config_file = tmp_path / "preview.json"
    config_file.write_text(json.dumps({"output": str(tmp_path), "weights": [], "processor": "p", "prompt": "猫",
                                       "seed": 1, "size": 512, "steps": 5, "edit_images": [], **config}))
    monkeypatch.setattr(sys, "argv", ["training_preview.py", str(config_file)])
    training_preview.main()


def test_preview_script_fuses_each_lora_with_its_strength(tmp_path, monkeypatch):
    calls = []
    fake_preview_modules(monkeypatch, calls)
    run_preview_script(tmp_path, monkeypatch, {"loras": [
        {"path": str(tmp_path / "one.safetensors"), "strength": 0.6},
        {"path": str(tmp_path / "two.safetensors"), "strength": 1.2}]})
    assert calls == [("render", "猫"), ("load_lora", "one.safetensors", 0.6),
                     ("load_lora", "two.safetensors", 1.2), ("render", "猫")]
    calls.clear()
    run_preview_script(tmp_path, monkeypatch, {"checkpoint": str(tmp_path / "old.safetensors")})
    assert calls == [("render", "猫"), ("load_lora", "old.safetensors", 1.0), ("render", "猫")]


def test_preview_script_names_the_mismatched_lora(tmp_path, monkeypatch):
    calls = []
    fake_preview_modules(monkeypatch, calls, bad="two.safetensors")
    with pytest.raises(ValueError, match="第 2 个 LoRA"):
        run_preview_script(tmp_path, monkeypatch, {"loras": [
            {"path": str(tmp_path / "one.safetensors"), "strength": 1},
            {"path": str(tmp_path / "two.safetensors"), "strength": 1}]})
    assert not any(call[0] == "load_lora" for call in calls)


class _Rows:
    """只支持 shape 与按行切片的假张量:测试环境不装 torch。"""

    def __init__(self, rows, cols, tag="w"):
        self.shape, self.tag = (rows, cols), tag

    def __getitem__(self, key):
        start, stop, _ = key.indices(self.shape[0])
        return _Rows(stop - start, self.shape[1], f"{self.tag}[{start}:{stop}]")


def test_normalize_strips_comfyui_and_diffusers_prefixes():
    from src.services import training_preview as preview
    state = {
        "diffusion_model.transformer_blocks.0.attn.to_k.lora_A.weight": _Rows(4, 8),
        "diffusion_model.transformer_blocks.0.attn.to_k.lora_B.weight": _Rows(8, 4),
        "transformer.img_in.lora_A.weight": _Rows(4, 8),
        "transformer.modulation.1.lora_B.weight": _Rows(8, 4),
        "transformer_blocks.1.attn.to_q.lora_A.weight": _Rows(4, 8),
    }
    assert sorted(preview.normalize_lora_keys(state)) == [
        "img_in.lora_A.weight", "modulation.1.lora_B.weight",
        "transformer_blocks.0.attn.to_k.lora_A.weight", "transformer_blocks.0.attn.to_k.lora_B.weight",
        "transformer_blocks.1.attn.to_q.lora_A.weight",
    ]


def test_normalize_splits_fused_gate_up_into_gate_layer_then_proj():
    # ComfyUI 把 gate_layer 与 proj 按行拼成 gate_up(前一半 gate_layer,后一半 proj);LoRA 的 B 按行拆开、A 共用,数学上等价
    from src.services import training_preview as preview
    down, up = _Rows(32, 4096, "A"), _Rows(24576, 32, "B")
    out = preview.normalize_lora_keys({
        "diffusion_model.transformer_blocks.3.img_mlp.gate_up.lora_A.weight": down,
        "diffusion_model.transformer_blocks.3.img_mlp.gate_up.lora_B.weight": up,
    })
    block = "transformer_blocks.3.img_mlp."
    assert set(out) == {block + "gate_layer.lora_A.weight", block + "gate_layer.lora_B.weight",
                        block + "proj.lora_A.weight", block + "proj.lora_B.weight"}
    assert out[block + "gate_layer.lora_A.weight"] is down and out[block + "proj.lora_A.weight"] is down
    assert out[block + "gate_layer.lora_B.weight"].tag == "B[0:12288]"
    assert out[block + "proj.lora_B.weight"].tag == "B[12288:24576]"


def test_normalize_leaves_odd_gate_up_for_validation_to_reject():
    from src.services import training_preview as preview
    key = "transformer_blocks.0.img_mlp.gate_up.lora_B.weight"
    assert list(preview.normalize_lora_keys({"diffusion_model." + key: _Rows(7, 4)})) == [key]


def test_failed_script_reason_is_read_from_the_log(tmp_path):
    from src.services import training_studio as studio
    log = tmp_path / "train.log"
    log.write_text("Loading models\nTraceback (most recent call last):\n  File x\n"
                   "ValueError: 第 1 个 LoRA:LoRA 参数与底模不匹配:transformer_blocks.0.img_mlp.gate_up\n", encoding="utf-8")
    assert studio.script_failure(log) == "第 1 个 LoRA:LoRA 参数与底模不匹配:transformer_blocks.0.img_mlp.gate_up"
    log.write_text("RuntimeError: CUDA out of memory\n", encoding="utf-8")
    assert studio.script_failure(log) is None
    assert studio.script_failure(tmp_path / "missing.log") is None


# ---------------------------------------------------------------- 迁移

@pytest.mark.asyncio
async def test_migration_statements_are_idempotent(db_session):
    from src.api.main import _MICRO_MIGRATIONS, _run_micro_migrations
    statements = tuple(s for s in _MICRO_MIGRATIONS if "training_runs" in s)
    assert statements == ("ALTER TABLE training_runs ALTER COLUMN dataset_id DROP NOT NULL",
                          "ALTER TABLE training_runs ADD COLUMN IF NOT EXISTS notes TEXT",
                          "ALTER TABLE training_runs ADD COLUMN IF NOT EXISTS queue_order DOUBLE PRECISION")
    async with db_session.bind.connect() as conn:
        async with conn.begin():
            await conn.execute(text("ALTER TABLE training_runs DROP COLUMN notes"))
            await conn.execute(text("ALTER TABLE training_runs DROP COLUMN queue_order"))
            await conn.execute(text("ALTER TABLE training_runs ALTER COLUMN dataset_id SET NOT NULL"))
            await _run_micro_migrations(conn, statements)
            await _run_micro_migrations(conn, statements)
            columns = dict((await conn.execute(text(
                "SELECT column_name, is_nullable FROM information_schema.columns "
                "WHERE table_name = 'training_runs' AND column_name IN ('dataset_id', 'notes', 'queue_order')"
            ))).all())
    assert columns == {"dataset_id": "YES", "notes": "YES", "queue_order": "YES"}


def test_alembic_revision_chains_after_edit_datasets():
    versions = Path(__file__).resolve().parents[1] / "alembic" / "versions"
    source = (versions / "20261218_c7e4f1a92b30_training_tester_notes.py").read_text()
    assert 'revision = "c7e4f1a92b30"' in source and 'down_revision = "a3f8c2d71e56"' in source
    assert "DROP NOT NULL" in source and "ADD COLUMN IF NOT EXISTS notes TEXT" in source
