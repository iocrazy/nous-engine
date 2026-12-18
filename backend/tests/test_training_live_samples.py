"""训练中样图(Task 4):入口脚本包住训练器,每次保存 checkpoint 后在训练进程里出图。"""
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from uuid import uuid4

import pytest
from PIL import Image

from src.models.training import TrainingRun
from src.services import training_entry
from src.services import training_studio as studio

from .test_training_params import AUTO, RUNS, execute, load_run, submit, use_db
from .test_training_studio import create_sample, setup_trainer

SPEC = {
    "epochs": 2, "repeat": 3, "rank": 16, "learning_rate": 0.0002, "max_pixels": 1048576,
    "save_steps": 100, "samples": [{"file": "a.png", "caption": "x"}],
}
SAMPLES = {**AUTO, "when": "after"}
DURING = {**AUTO, "when": "during"}


def config_for(tmp_path):
    return studio.TrainingConfig(tmp_path / "storage", tmp_path / "DiffSynth-Studio", tmp_path / "models", "GPU-test")


def build(tmp_path, spec):
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    return studio.training_command(config_for(tmp_path), tmp_path / "model", tmp_path / "dataset", out, spec)


# ---------------------------------------------------------------- 命令行


def test_default_and_after_mode_command_is_unchanged(tmp_path):
    plain = build(tmp_path, SPEC)
    assert plain[1].endswith(studio.TRAINER_SCRIPT)
    assert build(tmp_path, {**SPEC, "auto_samples": AUTO}) == plain  # 旧 spec 没有 when
    assert build(tmp_path, {**SPEC, "auto_samples": SAMPLES}) == plain
    assert not (tmp_path / "out" / "live_samples.json").exists()


def test_during_mode_wraps_trainer_script(tmp_path):
    plain = build(tmp_path, SPEC)
    argv = build(tmp_path, {**SPEC, "auto_samples": DURING})
    assert argv[0] == plain[0]
    assert argv[1].endswith("training_entry.py") and argv[1] == str(studio.ENTRY_SCRIPT)
    assert argv[3].endswith(studio.TRAINER_SCRIPT) and argv[3] == plain[1]
    assert argv[4:] == plain[2:]  # 训练器参数原样
    assert Path(argv[2]) == tmp_path / "out" / "live_samples.json"
    written = json.loads(Path(argv[2]).read_text())
    assert written == {"prompts": AUTO["prompts"], "seed": AUTO["seed"], "size": AUTO["size"],
                       "steps": AUTO["steps"], "edit_images": [], "output": str(tmp_path / "out"),
                       "base": True}


def test_live_sample_names_follow_trainer_naming():
    spec = {"samples": [{"file": f"{i}.png"} for i in range(10)], "repeat": 1, "epochs": 3,
            "auto_samples": {**DURING, "prompts": ["a", "b"]}}
    assert studio.live_sample_stems({**spec, "save_steps": 0}) == ["base", "epoch-0", "epoch-1", "epoch-2"]
    assert studio.live_sample_stems({**spec, "save_steps": 12}) == ["base", "step-12", "step-24", "step-30"]
    assert studio.live_sample_stems({**spec, "save_steps": 10}) == ["base", "step-10", "step-20", "step-30"]
    assert studio.live_sample_stems({**spec, "save_steps": 100}) == ["base", "step-30"]
    assert studio.live_sample_images({**spec, "save_steps": 12}) == [
        f"{stem}-p{i}.png" for stem in ("base", "step-12", "step-24", "step-30") for i in (0, 1)]
    assert all(studio.SAMPLE_IMAGE.fullmatch(name) for name in studio.live_sample_images({**spec, "save_steps": 0}))


# ---------------------------------------------------------------- 路由与执行

FAKE_ENTRY = """
import json, pathlib, runpy, sys
config = json.loads(pathlib.Path(sys.argv[1]).read_text())
output = pathlib.Path(config["output"])
for index, _ in enumerate(config["prompts"]):
    (output / f"base-p{index}.png").write_bytes(b"base")
sys.argv = [sys.argv[2], *sys.argv[3:]]
runpy.run_path(sys.argv[0], run_name="__main__")
for index, _ in enumerate(config["prompts"]):
    (output / f"epoch-0-p{index}.png").write_bytes(b"epoch-0")
"""


def use_fake_entry(tmp_path, monkeypatch):
    fake = tmp_path / "fake_entry.py"
    fake.write_text(FAKE_ENTRY)
    monkeypatch.setattr(studio, "ENTRY_SCRIPT", fake)


@pytest.mark.asyncio
async def test_during_mode_enqueues_no_samples_run(db_client, db_session, tmp_path, monkeypatch):
    config = setup_trainer(tmp_path, monkeypatch)
    use_db(db_session, monkeypatch)
    use_fake_entry(tmp_path, monkeypatch)
    dataset_id, sample_id = await create_sample(db_client)
    run_id = await submit(db_client, dataset_id, sample_id, auto_samples=DURING)
    assert (await load_run(run_id)).spec["auto_samples"]["when"] == "during"
    queued = (await db_client.get(f"{RUNS}/{run_id}")).json()
    assert queued["live_samples"] == {"prompts": AUTO["prompts"], "stems": ["base", "epoch-0"], "done": 0, "present": []}

    trained = await execute(config, run_id)
    assert trained.status == "completed" and trained.error is None
    runs = (await db_client.get(RUNS)).json()
    assert [item["kind"] for item in runs] == ["training"]  # 没有排样图任务
    view = runs[0]
    assert view["samples_run"] is None
    assert view["live_samples"] == {"prompts": AUTO["prompts"], "stems": ["base", "epoch-0"], "done": 4,
                                    "present": ["base-p0.png", "base-p1.png", "epoch-0-p0.png", "epoch-0-p1.png"]}
    assert (config.data / "runs" / run_id / "live_samples.json").is_file()


@pytest.mark.asyncio
async def test_after_mode_still_enqueues_samples_and_has_no_live_view(db_client, db_session, tmp_path, monkeypatch):
    config = setup_trainer(tmp_path, monkeypatch)
    use_db(db_session, monkeypatch)
    dataset_id, sample_id = await create_sample(db_client)
    run_id = await submit(db_client, dataset_id, sample_id, auto_samples=SAMPLES)
    assert (await execute(config, run_id)).status == "completed"
    view = (await db_client.get(f"{RUNS}/{run_id}")).json()
    assert view["samples_run"] is not None and view["live_samples"] is None


@pytest.mark.asyncio
async def test_during_with_cpu_offload_is_422(db_client, tmp_path, monkeypatch):
    setup_trainer(tmp_path, monkeypatch)
    dataset_id, sample_id = await create_sample(db_client)
    response = await db_client.post(RUNS, json={
        "name": "x", "dataset_id": dataset_id, "sample_ids": [sample_id],
        "model_cpu_offload": True, "auto_samples": DURING,
    })
    assert response.status_code == 422
    assert "模型 CPU 卸载时不能在训练中出样图,请改为训练完成后" in response.text
    assert (await db_client.get(RUNS)).json() == []
    # 训练完成后出图不受卸载限制;非法的 when 被拒
    ok = await db_client.post(RUNS, json={
        "name": "x", "dataset_id": dataset_id, "sample_ids": [sample_id],
        "model_cpu_offload": True, "auto_samples": SAMPLES,
    })
    assert ok.status_code == 202, ok.text
    bad = await db_client.post(RUNS, json={
        "name": "x", "dataset_id": dataset_id, "sample_ids": [sample_id], "auto_samples": {**AUTO, "when": "soon"},
    })
    assert bad.status_code in (400, 422)


async def seed_training(db_session, dataset_id, auto_samples, *, status="running", epochs=1):
    spec = {"epochs": epochs, "repeat": 1, "save_steps": 0, "samples": [{"file": "a.png", "caption": "x"}]}
    if auto_samples is not None:
        spec["auto_samples"] = auto_samples
    run = TrainingRun(id=uuid4().hex, dataset_id=dataset_id, name="训练", status=status, spec=spec)
    db_session.add(run)
    await db_session.commit()
    return run.id


@pytest.mark.asyncio
async def test_live_sample_file_is_served_from_training_run(db_client, db_session, tmp_path, monkeypatch):
    config = setup_trainer(tmp_path, monkeypatch)
    dataset_id, _ = await create_sample(db_client)
    run_id = await seed_training(db_session, dataset_id, {**DURING, "prompts": ["a"]})
    directory = config.data / "runs" / run_id
    directory.mkdir(parents=True)
    (directory / "base-p0.png").write_bytes(b"base")
    (directory / ".epoch-0-p0.png").write_bytes(b"half")  # 正在写的半张不算
    (directory / "train.log").write_bytes(b"log")
    image = await db_client.get(f"{RUNS}/{run_id}/samples/base-p0.png")
    assert image.status_code == 200 and image.content == b"base" and image.headers["content-type"] == "image/png"
    assert (await db_client.get(f"{RUNS}/{run_id}/samples/epoch-0-p0.png")).status_code == 404
    assert (await db_client.get(f"{RUNS}/{run_id}/samples/train.log")).status_code == 404
    (directory / "epoch-0-p0.png").symlink_to(directory / "train.log")
    assert (await db_client.get(f"{RUNS}/{run_id}/samples/epoch-0-p0.png")).status_code == 404
    view = (await db_client.get(f"{RUNS}/{run_id}")).json()
    assert view["live_samples"] == {"prompts": ["a"], "stems": ["base", "epoch-0"], "done": 1, "present": ["base-p0.png"]}

    # 训练完成后出图模式与旧任务:训练目录里的图不经这个接口给出
    for auto in (SAMPLES, None):
        other = await seed_training(db_session, dataset_id, auto)
        (config.data / "runs" / other).mkdir()
        (config.data / "runs" / other / "base-p0.png").write_bytes(b"x")
        assert (await db_client.get(f"{RUNS}/{other}/samples/base-p0.png")).status_code == 404
        assert (await db_client.get(f"{RUNS}/{other}")).json()["live_samples"] is None


@pytest.mark.asyncio
async def test_live_view_lists_present_images_in_grid_order(db_client, db_session, tmp_path, monkeypatch):
    """present 只含应有的文件名、按网格顺序(列 → 提示词),中间缺的图留空;done == len(present)。"""
    config = setup_trainer(tmp_path, monkeypatch)
    dataset_id, _ = await create_sample(db_client)
    run_id = await seed_training(db_session, dataset_id, {**DURING, "prompts": ["a", "b"]}, epochs=3)
    directory = config.data / "runs" / run_id
    directory.mkdir(parents=True)
    # 写入顺序打乱;epoch-0 整列失败,epoch-1 只出了第 2 张之前的一张,另有无关文件与越界的列
    for name in ("epoch-2-p1.png", "base-p1.png", "epoch-1-p0.png", "base-p0.png", "epoch-2-p0.png",
                 "epoch-3-p0.png", "base-p2.png", "notes.png"):
        (directory / name).write_bytes(b"x")
    (directory / "epoch-1-p1.png").mkdir()  # 不是常规文件
    live = (await db_client.get(f"{RUNS}/{run_id}")).json()["live_samples"]
    assert live["stems"] == ["base", "epoch-0", "epoch-1", "epoch-2"]
    assert live["present"] == ["base-p0.png", "base-p1.png", "epoch-1-p0.png", "epoch-2-p0.png", "epoch-2-p1.png"]
    assert live["done"] == len(live["present"])


@pytest.mark.asyncio
async def test_edit_during_mode_passes_group_inputs(db_client, db_session, tmp_path, monkeypatch):
    from .test_training_edit import two_slot_group

    config, dataset_id, out, in1, in2 = await two_slot_group(db_client, tmp_path, monkeypatch)
    use_db(db_session, monkeypatch)
    response = await db_client.post(RUNS, json={"name": "编辑", "dataset_id": dataset_id, "group_keys": ["1"],
                                                "epochs": 1, "auto_samples": {**DURING, "group": "1"}})
    assert response.status_code == 202, response.text
    spec = (await load_run(response.json()["id"])).spec
    dataset = config.data / "datasets" / dataset_id
    output = tmp_path / "o"
    output.mkdir()
    argv = studio.training_command(config, tmp_path / "m", dataset, output, spec)
    written = json.loads(Path(argv[2]).read_text())
    assert written["edit_images"] == [str((dataset / item["file"]).resolve()) for item in (in1, in2)]


# ---------------------------------------------------------------- 入口脚本(假 torch / diffsynth)

FAKE_TRAINER = """
import sys
from diffsynth.diffusion import *
from diffsynth.diffusion.logger import ModelLogger
EVENTS.append(("argv", list(sys.argv)))
launch_training_task(ACCELERATOR, "dataset", MODEL, ModelLogger(), num_epochs=1)
EVENTS.append("trainer done")
"""


def fake_training(tmp_path, monkeypatch, *, fail_on=None, fail_save=None, fail_restore=None, base=None):
    """装好假 torch / diffsynth;返回 (events, 训练器脚本, 输出目录)。fail_on:第几次出图调用抛 OOM;
    fail_save:写到这个文件名时先写一半再抛错;fail_restore:第几次 set_timesteps 抛错;base:写进配置的 base 键。"""
    events = []
    calls = {"n": 0, "restore": 0}

    class Result:
        def save(self, path):
            Path(path).write_bytes(b"png")
            events.append(("save", Path(path).name))
            if Path(path).name == fail_save:
                raise OSError("No space left on device")

    class Scheduler:
        def set_timesteps(self, steps, training=False):
            calls["restore"] += 1
            events.append(("set_timesteps", steps, training))
            if calls["restore"] == fail_restore:
                raise RuntimeError("scheduler broken")

    class Pipe:
        scheduler = Scheduler()

        def __call__(self, prompt, **kwargs):
            calls["n"] += 1
            events.append(("render", prompt, kwargs))
            if calls["n"] == fail_on:
                raise RuntimeError("CUDA out of memory")
            return Result()

    model = SimpleNamespace(pipe=Pipe())
    wrapped = SimpleNamespace(module=model)
    accelerator = SimpleNamespace(is_main_process=True, unwrap_model=lambda value: value.module if value is wrapped else value)

    class ModelLogger:
        def save_model(self, accelerator, model, file_name):
            events.append(("checkpoint", file_name))

    def launch_training_task(accelerator, dataset, model, model_logger, **kwargs):
        events.append(("launch", kwargs))
        model_logger.save_model(accelerator, wrapped, "step-3.safetensors")
        model_logger.save_model(accelerator, wrapped, "step-6.safetensors")

    torch = ModuleType("torch")
    torch.no_grad = nullcontext
    torch.cuda = SimpleNamespace(is_available=lambda: True, empty_cache=lambda: events.append("empty_cache"))
    diffsynth = ModuleType("diffsynth")
    diffusion = ModuleType("diffsynth.diffusion")
    logger = ModuleType("diffsynth.diffusion.logger")
    runner = ModuleType("diffsynth.diffusion.runner")
    logger.ModelLogger = ModelLogger
    runner.launch_training_task = launch_training_task

    def submodule(name):  # `from diffsynth.diffusion import logger, runner` 时记下当时的 sys.path[0]
        if name not in ("logger", "runner"):
            raise AttributeError(name)
        events.append(("import", name, sys.path[0]))
        return {"logger": logger, "runner": runner}[name]

    diffusion.__getattr__ = submodule
    diffusion.launch_training_task = launch_training_task
    diffusion.EVENTS, diffusion.ACCELERATOR, diffusion.MODEL = events, accelerator, model
    diffusion.__all__ = ["launch_training_task", "EVENTS", "ACCELERATOR", "MODEL"]
    diffsynth.diffusion = diffusion
    for name, module in {"torch": torch, "diffsynth": diffsynth, "diffsynth.diffusion": diffusion,
                         "diffsynth.diffusion.logger": logger, "diffsynth.diffusion.runner": runner}.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(logger.ModelLogger, "save_model", ModelLogger.save_model)  # 测试结束复原类属性

    trainer = tmp_path / "trainer" / "train.py"
    trainer.parent.mkdir()
    trainer.write_text(FAKE_TRAINER)
    edit = tmp_path / "in.png"
    Image.new("RGBA", (8, 6), (255, 0, 0, 0)).save(edit)
    output = tmp_path / "out"
    output.mkdir()
    config_file = output / "live_samples.json"
    config = {"prompts": ["p0", "p1"], "seed": 3, "size": 512, "steps": 5,
              "edit_images": [str(edit)], "output": str(output)}
    if base is not None:
        config["base"] = base
    config_file.write_text(json.dumps(config))
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "argv", ["training_entry.py", str(config_file), str(trainer), "--output_path", "x"])
    return events, trainer, output


def test_entry_script_renders_after_each_save_and_restores_training_mode(tmp_path, monkeypatch, capsys):
    events, trainer, output = fake_training(tmp_path, monkeypatch)
    training_entry.main()

    assert events[:2] == [("import", "logger", str(trainer.parent)), ("import", "runner", str(trainer.parent))]
    assert events[2] == ("argv", [str(trainer), "--output_path", "x"])
    assert "empty_cache" not in events
    shape = [event if isinstance(event, str) else
             (event[0], event[1]) if event[0] in ("render", "checkpoint", "save") else
             event if event[0] == "set_timesteps" else event[0] for event in events[3:]]
    stem_block = lambda stem: [("render", "p0"), ("save", f".{stem}-p0.png"),  # noqa: E731
                               ("render", "p1"), ("save", f".{stem}-p1.png"), ("set_timesteps", 1000, True)]
    assert shape == [*stem_block("base"), "launch",
                     ("checkpoint", "step-3.safetensors"), *stem_block("step-3"),
                     ("checkpoint", "step-6.safetensors"), *stem_block("step-6"), "trainer done"]
    assert sorted(path.name for path in output.iterdir()) == sorted([
        "live_samples.json", *(f"{stem}-p{i}.png" for stem in ("base", "step-3", "step-6") for i in (0, 1))])
    renders = [event[2] for event in events if isinstance(event, tuple) and event[0] == "render"]
    assert all(kwargs.keys() == {"seed", "width", "height", "num_inference_steps", "edit_image"} for kwargs in renders)
    assert all((kwargs["seed"], kwargs["width"], kwargs["height"], kwargs["num_inference_steps"]) == (3, 512, 512, 5)
               for kwargs in renders)
    passed = renders[0]["edit_image"]
    assert all(kwargs["edit_image"] is passed for kwargs in renders) and [image.mode for image in passed] == ["RGB"]
    assert passed[0].getpixel((0, 0)) == (255, 255, 255)  # 透明区域铺白
    printed = capsys.readouterr().out
    for stem in ("base", "step-3", "step-6"):
        assert f"[samples] {stem}: 2 images in " in printed


@pytest.mark.parametrize(("fail_on", "stem"), [(4, "step-3"), (5, "step-6")])
def test_entry_script_survives_render_failure(tmp_path, monkeypatch, capsys, fail_on, stem):
    """第 fail_on 次出图调用抛 OOM(base 两次,之后每个 checkpoint 两次)→ 训练仍跑完,日志里有一行原因。"""
    events, _trainer, output = fake_training(tmp_path, monkeypatch, fail_on=fail_on)
    training_entry.main()

    assert events[-1] == "trainer done"
    assert [event[1] for event in events if isinstance(event, tuple) and event[0] == "checkpoint"] == [
        "step-3.safetensors", "step-6.safetensors"]
    # 每个 checkpoint 之后都切回了训练态,包括出图失败的那一次
    assert events.count(("set_timesteps", 1000, True)) == 3
    assert events.count("empty_cache") == 1
    captured = capsys.readouterr()
    assert f"[samples] {stem} failed: CUDA out of memory" in captured.out
    assert "Traceback" in captured.err and "RuntimeError: CUDA out of memory" in captured.err
    names = {path.name for path in output.iterdir()}
    assert f"{stem}-p1.png" not in names and f".{stem}-p1.png" not in names
    other = "step-6" if stem == "step-3" else "step-3"
    assert {"base-p0.png", "base-p1.png", f"{other}-p0.png", f"{other}-p1.png"} <= names


def test_entry_script_runs_trainer_with_its_own_directory_first_on_path(tmp_path, monkeypatch):
    _events, trainer, _output = fake_training(tmp_path, monkeypatch)
    training_entry.main()
    assert sys.path[0] == str(trainer.parent)


def test_entry_script_removes_partial_file_when_save_fails(tmp_path, monkeypatch, capsys):
    events, _trainer, output = fake_training(tmp_path, monkeypatch, fail_save=".step-3-p0.png")
    training_entry.main()
    assert events[-1] == "trainer done"
    names = {path.name for path in output.iterdir()}
    assert ".step-3-p0.png" not in names and "step-3-p0.png" not in names
    assert {"step-6-p0.png", "step-6-p1.png"} <= names
    assert "[samples] step-3 failed: No space left on device" in capsys.readouterr().out
    assert events.count("empty_cache") == 1


def test_entry_script_fails_training_when_scheduler_cannot_be_restored(tmp_path, monkeypatch, capsys):
    """切不回训练态就不能继续训:异常往外抛,训练进程失败,原因进日志。"""
    events, _trainer, _output = fake_training(tmp_path, monkeypatch, fail_restore=2)  # step-3 之后那一次
    with pytest.raises(training_entry.TrainingModeLost, match="scheduler broken"):
        training_entry.main()
    assert "trainer done" not in events
    assert ("checkpoint", "step-6.safetensors") not in events
    assert "[samples] step-3 failed" not in capsys.readouterr().out


def test_entry_script_skips_base_when_config_says_so(tmp_path, monkeypatch):
    events, _trainer, output = fake_training(tmp_path, monkeypatch, base=False)
    training_entry.main()
    kinds = [event if isinstance(event, str) else event[0] for event in events]
    assert kinds.index("launch") < kinds.index("render")
    assert not any(path.name.startswith("base") for path in output.iterdir())
    assert {"step-3-p0.png", "step-6-p1.png"} <= {path.name for path in output.iterdir()}


# ---------------------------------------------------------------- 续训不出 base、checkpoint 上限


def test_resume_run_has_no_base_column(tmp_path):
    resume = {"run": "0" * 32, "checkpoint": "epoch-0.safetensors"}
    spec = {**SPEC, "save_steps": 0, "auto_samples": DURING, "resume": resume}
    assert studio.live_sample_stems(spec) == ["epoch-0", "epoch-1"]
    assert studio.live_sample_images(spec)[0] == "epoch-0-p0.png"
    argv = build(tmp_path, spec)
    assert json.loads(Path(argv[2]).read_text())["base"] is False
    argv = build(tmp_path, {**spec, "resume": None})
    assert json.loads(Path(argv[2]).read_text())["base"] is True


def test_live_checkpoint_count_is_arithmetic():
    spec = {"samples": [{}] * 10, "repeat": 1, "epochs": 3}
    assert studio.live_checkpoint_count({**spec, "save_steps": 0}) == 3
    assert studio.live_checkpoint_count({**spec, "save_steps": 12}) == 3
    assert studio.live_checkpoint_count({**spec, "save_steps": 10}) == 3
    huge = {"samples": [{}] * 2000, "repeat": 100, "epochs": 100, "save_steps": 1}
    assert studio.live_checkpoint_count(huge) == 20_000_000  # 不建列表,瞬间算出


CAP = "训练中出样图最多支持 30 个 checkpoint,请调大保存间隔或改为训练完成后"


@pytest.mark.asyncio
async def test_during_mode_caps_checkpoints(db_client, tmp_path, monkeypatch):
    setup_trainer(tmp_path, monkeypatch)
    dataset_id, sample_id = await create_sample(db_client)

    async def post(auto, **extra):
        return await db_client.post(RUNS, json={"name": "x", "dataset_id": dataset_id, "sample_ids": [sample_id],
                                                "auto_samples": auto, **extra})

    for extra in ({"epochs": 31}, {"epochs": 1, "repeat": 31, "save_steps": 1}):
        response = await post(DURING, **extra)
        assert response.status_code == 422 and CAP in response.text, extra
    assert (await db_client.get(RUNS)).json() == []
    for extra in ({"epochs": 30}, {"epochs": 1, "repeat": 31, "save_steps": 2}):
        response = await post(DURING, **extra)
        assert response.status_code == 202, response.text
    assert (await post(SAMPLES, epochs=31)).status_code == 202  # 训练完成后出图不受此限


@pytest.mark.asyncio
async def test_odd_row_over_cap_lists_no_live_samples(db_client, db_session, tmp_path, monkeypatch):
    setup_trainer(tmp_path, monkeypatch)
    dataset_id, _ = await create_sample(db_client)
    run = TrainingRun(id=uuid4().hex, dataset_id=dataset_id, name="异常", status="queued", spec={
        "epochs": 100, "repeat": 100, "save_steps": 1, "samples": [{"file": "a.png", "caption": "x"}] * 2000,
        "auto_samples": DURING,
    })
    db_session.add(run)
    await db_session.commit()
    view = next(item for item in (await db_client.get(RUNS)).json() if item["id"] == run.id)
    assert view["live_samples"] is None
