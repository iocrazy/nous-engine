# 训练工坊三期 · LoRA 测试器、训练中样图与训练观测 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 补上对照 ai-toolkit 缺的功能:LoRA 测试器、训练中样图、损失曲线增强、硬件面板、配置视图与备注、训练器支持的几项参数。

**Architecture:** 测试器是一种新的任务 `kind: "test"`(不属于数据集),复用预览脚本并把单个 checkpoint 扩成带强度的 LoRA 列表。训练中样图由一个包在训练器外面的入口脚本在保存 checkpoint 后进程内出图。其余是只读接口与前端。全部任务共用现有串行队列。

**Tech Stack:** FastAPI + SQLAlchemy async + PostgreSQL;React + TS + TanStack Query + recharts + vitest;训练器 DiffSynth-Studio 固定提交 `4f67cdf`。

**Spec:** `docs/superpowers/specs/2026-12-18-training-studio-tester-and-live-samples-design.md`

## Global Constraints

- 二期三份计划(`2026-12-17-training-{1,2,3}-*.md`)的 Global Constraints 全部继续适用。
- 新路由只加在 `/api/v1/training/*`(已有 `require_admin`)。
- 语义拒绝用显式 422 / 409 / 404(全局处理器把 pydantic 校验错误映射成 400)。
- 默认值不得改变今天的训练命令行(不追加任何新 flag,入口脚本只在「训练中样图」开启时使用);旧任务行(spec 无新键)在所有视图、列表、命令路径上行为不变。
- 生产不跑 Alembic:改表 = `_MICRO_MIGRATIONS` 追加幂等语句 + Alembic 修订(`down_revision = "a3f8c2d71e56"`)+ 模型同步。
- 测试不得真起训练或出图进程;在训练器环境里运行的脚本(torch / diffsynth 在函数内 import)用假模块测试,样例见 `backend/tests/test_training_edit.py::test_preview_script_passes_edit_images_to_both_calls` 与 `test_training_params.py` 里样图脚本的测试。
- 所有任务与训练、预览、样图共用同一串行队列与训练卡,不新增并行度。
- 请求里出现的文件名、任务 id 在触碰文件系统前先按正则校验;解析后的路径必须落在允许的根目录内且不是符号链接。
- 训练器事实(已对照生产机源码核实):步数 = dataloader 迭代数;设了 `--save_steps` 只写 `step-N.safetensors`(末尾不整除时补一个),否则每轮写 `epoch-<i>`(从 0 起);`--customized_optimizer` 是可 import 的类路径,构造参数为 `lr`、`weight_decay`;学习率调度只有线性预热到恒定:第 `s` 次参数更新(从 0 起)的学习率 = `lr * min(1, (s + 1) / max(1, warm_up_steps))`;`pipe.load_lora(module, state_dict=…, alpha=…, hotload=False)` 把 LoRA 融合进权重,`clear_lora` 对此无效。

## Review Focus

1. 测试器引用的 LoRA 文件在排队期间被删掉或换成符号链接 → 任务以可读原因失败,进程不启动;`qwen2.1/../x`、绝对路径、非 `.safetensors` → 422。(Task 1)
2. `dataset_id` 可空之后,所有按数据集取任务、取快照引用文件、列表与详情视图的路径遇到 `None` 不抛异常。(Task 1)
3. 训练中出图抛异常(显存不足、提示词编码失败)→ 训练继续并正常完成,该列样图缺失,日志里有一行原因。(Task 4)
4. 只保留最近 N 个 checkpoint 时,被续训任务引用、或已发布预览所用的 checkpoint 被删 → 相关入口给出可读原因而不是 500;保留集合必含最终权重。(Task 3)
5. 备注或触发词含换行、引号、超长 → 存取往返一致,超长 422,不进命令行。(Task 2、3)

## File Structure

| 文件 | 职责 |
| --- | --- |
| `backend/src/models/training.py`、`backend/src/api/main.py`、`backend/alembic/versions/20261218_c7e4f1a92b30_training_tester_notes.py` | `dataset_id` 可空、`notes` 列 |
| `backend/src/api/routes/training.py`(改) | 测试器、LoRA 列表、备注、配置、硬件、新参数、样图文件接口扩展 |
| `backend/src/services/training_studio.py`(改) | `test_command`、`training_command` 新参数与入口脚本、裁剪 checkpoint、硬件读取 |
| `backend/src/services/training_preview.py`(改) | LoRA 列表与强度 |
| `backend/src/services/training_entry.py`(建) | 训练器环境里的入口脚本:训练中样图 |
| `backend/tests/test_training_tester.py`、`test_training_observe.py`、`test_training_live_samples.py`(建) | 后端测试 |
| `frontend/src/pages/training/TesterTab.tsx`、`tester.ts`、`tester.test.ts`(建) | 测试器页签 |
| `frontend/src/pages/training/LossChart.tsx`、`loss.ts`、`loss.test.ts`、`HardwarePanel.tsx`、`RunConfig.tsx`(建);`PreviewTab.tsx`、`RunsTab.tsx`、`JobShell.tsx`、`LaunchTab.tsx`、`launch/*`、`SamplesGrid.tsx`、`samples.ts`、`api.ts`、`TrainingStudio.tsx`、`TrainingStudio.css`(改) | 界面 |
| `docs/training-studio.md`、`backend/tests/manual/verify_training_params.md`(改)、`backend/tests/manual/verify_training_tester.md`(建) | 文档与真机清单 |

---

### Task 1: LoRA 测试器(后端)

**Files:**
- Modify: `backend/src/models/training.py`, `backend/src/api/main.py`, `backend/src/api/routes/training.py`, `backend/src/services/training_studio.py`, `backend/src/services/training_preview.py`
- Create: `backend/alembic/versions/20261218_c7e4f1a92b30_training_tester_notes.py`, `backend/tests/test_training_tester.py`

**Interfaces:**
- Produces(结构):`TrainingRun.dataset_id: Mapped[str | None]`;微迁移 `ALTER TABLE training_runs ALTER COLUMN dataset_id DROP NOT NULL`;`TrainingRun.notes: Mapped[str | None]`(Text)与微迁移 `ALTER TABLE training_runs ADD COLUMN IF NOT EXISTS notes TEXT`(Task 2 使用,本任务一并建列);Alembic 修订 `c7e4f1a92b30` 含两者。
- Produces(预览脚本):配置文件键 `loras: [{"path": str, "strength": float}]`;保留对旧键 `checkpoint` 的支持(等价于一项强度 1.0)。流程:出底模图 → 对每个 LoRA `convert_state_dict` → `validate_lora_targets` → `pipe.load_lora(pipe.dit, state_dict=…, alpha=strength, hotload=False)` → 出 LoRA 图。`validate_lora_targets` 不通过时报错信息要带上是第几个 LoRA。
- Produces(路由):
  - `GET /loras` → `{"root_configured": bool, "items": [{"file": "qwen2.1/<name>.safetensors", "size": int, "modified_at": iso}]}`,只列 `NOUS_TRAINING_LORA_ROOT/qwen2.1/` 下的常规 `.safetensors` 文件(不含符号链接),按名称排序;根目录未配置时 `root_configured: false`、`items: []`。
  - `POST /tests`(202)body `TestInput`:`name: str`(1–120,非空白)、`loras: list[TestLora]`(1–3 项)、`prompt`、`seed`、`size`、`steps`(同 `PreviewInput`)、`inputs_token: str | None`、`inputs_run: str | None`。`TestLora = {run: str | None, checkpoint: str | None, file: str | None, strength: float 0–2 默认 1}`:要么 `run` + `checkpoint`(该任务 `kind` 为训练且文件存在),要么 `file`(匹配 `^qwen2\.1/[\w.\- \u4e00-\u9fff]+\.safetensors$` 且解析后在 LoRA 根的 `qwen2.1/` 内、是常规文件);两种都给或都不给 → 422。强度 0 的项允许(用来做对照)。`inputs_token` 需同时给 `inputs_run`(上传时所属任务,沿用 `POST /runs/{id}/preview-inputs` 的目录约定);给了输入图即按编辑方式出图。
  - 入队:`TrainingRun(dataset_id=None, name=body.name, spec={"kind": "test", "loras": [{"run"|"file", "checkpoint", "strength"}…], prompt/seed/size/steps, "edit_images": […], "gpu", "model_path", "recipe_revision"})`;环境预检与训练相同(未就绪 409)。
  - `_run_view`:`kind == "test"` 时 `total_steps = 2`,增加 `"loras"`;`dataset_id` 可为 `None`。`GET /runs/{id}/preview/{variant}` 对 `kind in ("preview", "test")` 可用。`cancel`、`retry` 对 test 任务可用(retry 复制 spec 重新入队)。`publish` 仍只接受预览任务。
- Produces(`training_studio.py`):`test_command(config, model: Path, output: Path, spec: dict) -> list[str]` — 重新解析并校验每个 LoRA 路径(不存在 / 符号链接 → `ValueError("选定的 LoRA 文件不存在:<显示名>")`),写 `output / "preview.json"`(键同预览,`loras` 代替 `checkpoint`),argv 同 `preview_command`;`_execute` 对 `kind == "test"` 走它,成功条件同预览(`base.png` 与 `lora.png` 存在)。
- Produces(现有预览):`PreviewInput.strength: float = Field(default=1.0, ge=0, le=2)` → `spec["strength"]` → 预览配置 `loras: [{"path", "strength"}]`;旧预览 spec 无该键时取 1.0。

- [ ] **Step 1: 写失败的测试**(`test_training_tester.py`,沿用 `test_training_params.py` 的假训练器与建任务辅助函数)

```python
async def test_list_loras_only_regular_safetensors(client, tmp_path, monkeypatch):
    # LoRA 根下 qwen2.1/ 放 a.safetensors、b.txt、一个指向别处的符号链接 c.safetensors、子目录 d/
    assert [item["file"] for item in body["items"]] == ["qwen2.1/a.safetensors"]

async def test_loras_without_root(client, monkeypatch):
    assert (await client.get(f"{BASE}/loras")).json() == {"root_configured": False, "items": []}

@pytest.mark.parametrize("lora", [{"file": "qwen2.1/../x.safetensors"}, {"file": "/etc/passwd"},
                                  {"file": "qwen2.1/a.txt"}, {"file": "other/a.safetensors"},
                                  {}, {"run": RUN, "checkpoint": "epoch-0.safetensors", "file": "qwen2.1/a.safetensors"},
                                  {"run": RUN}])
async def test_test_rejects_bad_lora(client, tmp_path, monkeypatch, lora): ...   # 422 或 400(pydantic)

async def test_test_run_writes_loras_with_strength(client, tmp_path, monkeypatch):
    # 一个训练 checkpoint(强度 0.6)+ 一个 qwen2.1 文件(强度 1.2)
    config = json.loads((run_dir / "preview.json").read_text())
    assert [(Path(x["path"]).name, x["strength"]) for x in config["loras"]] == [("epoch-0.safetensors", 0.6), ("a.safetensors", 1.2)]
    assert view["kind"] == "test" and view["dataset_id"] is None and view["total_steps"] == 2

async def test_test_fails_readably_when_file_removed_while_queued(client, tmp_path, monkeypatch):
    assert run.status == "failed" and "LoRA 文件不存在" in run.error and spawn_not_called

async def test_runs_list_and_detail_tolerate_null_dataset(client, tmp_path, monkeypatch): ...
async def test_preview_strength_defaults_to_one_and_is_forwarded(client, tmp_path, monkeypatch): ...
async def test_legacy_preview_spec_still_builds_command(tmp_path): ...       # spec 无 strength
def test_preview_script_fuses_each_lora_with_its_strength(tmp_path, monkeypatch):
    # 假 pipe 记录 load_lora 的 alpha;两个 LoRA → alpha == [0.6, 1.2],底模图先于任何 load_lora
async def test_publish_refuses_test_runs(client, tmp_path, monkeypatch): ...  # 409
def test_migration_statements_are_idempotent(): ...   # 两条新微迁移在同一库上连续执行两次不报错
```

- [ ] **Step 2: 运行确认失败** → **Step 3: 实现** → **Step 4: 通过**;全量 `uv run pytest tests -n 8`、`ruff`
- [ ] **Step 5: Commit** — `git commit -m "Add a LoRA tester that stacks checkpoints and library LoRAs with strengths"`

---

### Task 2: 备注、配置视图、硬件(后端)

**Files:**
- Modify: `backend/src/api/routes/training.py`, `backend/src/services/training_studio.py`
- Create: `backend/tests/test_training_observe.py`

**Interfaces:**
- Consumes:Task 1 建好的 `TrainingRun.notes`。
- Produces:
  - `PATCH /runs/{run_id}` body `{"notes": str}`(0–4000 字符;空串存 `None`)→ 返回任务视图;`_run_view` 增加 `"notes"`。超长 → 422(显式)。
  - `GET /runs/{run_id}/config` → `{"spec": <spec 的副本,`samples` 换成 `{"count": n}`,其余原样>, "arguments": <任务目录下 `training_args.json` 的内容,不存在或不是 JSON 对象时为 None>, "command": <`train.log` 不解析;此键不提供>}` — 即只有 `spec` 与 `arguments` 两个键。
  - `GET /hardware` → `{"gpu": {"name", "temperature_c", "utilization_percent", "power_w", "power_limit_w", "fan_percent", "memory_used_mib", "memory_total_mib"} | None, "cpu": {"load_1m": float, "cores": int}, "memory": {"used_mib": int, "total_mib": int} | None}`。`training_studio.hardware(config) -> dict`:GPU 用一次 `nvidia-smi --id <uuid> --query-gpu=name,temperature.gpu,utilization.gpu,power.draw,power.limit,fan.speed,memory.used,memory.total --format=csv,noheader,nounits`(`[N/A]` → `None`;命令失败或未配置训练卡 → `gpu: None`);CPU `os.getloadavg()[0]`、`os.cpu_count()`;内存读 `/proc/meminfo`(`MemTotal - MemAvailable`),文件不存在 → `None`。

- [ ] **Step 1: 写失败的测试**

```python
async def test_notes_round_trip(client, tmp_path, monkeypatch):
    text = '第一行\n"引号" 与 \\ 反斜杠'
    assert (await client.patch(f"{BASE}/runs/{rid}", json={"notes": text})).json()["notes"] == text
    assert (await client.get(f"{BASE}/runs/{rid}")).json()["notes"] == text
    assert (await client.patch(f"{BASE}/runs/{rid}", json={"notes": ""})).json()["notes"] is None
async def test_notes_too_long_is_422(client, tmp_path, monkeypatch): ...      # 4001 字符
async def test_config_hides_sample_details(client, tmp_path, monkeypatch):
    assert body["spec"]["samples"] == {"count": 3} and body["arguments"] is None
async def test_config_reads_training_args(client, tmp_path, monkeypatch): ...  # 写一个 training_args.json
async def test_config_tolerates_garbage_args_file(client, tmp_path, monkeypatch): ...
def test_hardware_parses_nvidia_smi_row(monkeypatch):
    # 假输出 "NVIDIA RTX PRO 6000, 61, 97, 285.40, 600.00, [N/A], 38012, 97887"
    assert gpu == {"name": "NVIDIA RTX PRO 6000", "temperature_c": 61, "utilization_percent": 97, "power_w": 285.4,
                   "power_limit_w": 600.0, "fan_percent": None, "memory_used_mib": 38012, "memory_total_mib": 97887}
def test_hardware_without_gpu_or_meminfo(monkeypatch): ...   # gpu None,memory None,cpu 仍有
```

- [ ] **Step 2: 运行确认失败** → **Step 3: 实现** → **Step 4: 通过**
- [ ] **Step 5: Commit** — `git commit -m "Add run notes, a config view and a hardware readout to the training studio"`

---

### Task 3: 优化器、触发词等参数与 checkpoint 保留数(后端)

**Files:**
- Modify: `backend/src/api/routes/training.py`, `backend/src/services/training_studio.py`
- Test: `backend/tests/test_training_observe.py`

**Interfaces:**
- Produces(`RunInput` 新字段,全部进 `spec`,默认值不追加 flag):

| 字段 | 类型与范围 | 默认 | 效果 |
| --- | --- | --- | --- |
| `optimizer` | `Literal["adamw", "adam", "sgd"]` | `"adamw"` | 非默认:`--customized_optimizer torch.optim.Adam` / `torch.optim.SGD` |
| `optimizer_cpu_offload` | bool | False | `--enable_optimizer_cpu_offload`;未开 `model_cpu_offload` 时给它 → 422「优化器 CPU 卸载需要先开启模型 CPU 卸载」 |
| `dataset_num_workers` | int 0–8 | 0 | `--dataset_num_workers N` |
| `trigger` | `str \| None`,去首尾空白后 1–100 字符,不含换行 | None | `metadata_rows` 里每条 prompt 变成 `f"{trigger}, {prompt}"`;原描述已包含该词(大小写敏感的子串)则不变;空描述变成 `trigger` 本身。数据集里存的描述不变 |
| `keep_checkpoints` | `int \| None`,1–100 | None | 见下 |

- Produces(`training_studio.py`):`prune_checkpoints(directory: Path, keep: int) -> list[str]` — 按 `artifact_order` 排序,保留最后 `keep` 个,删除其余并返回被删文件名;只删匹配 `ARTIFACT` 的常规文件。训练成功、写 `completed` 之前调用(在准备自动样图之前);删除失败只记日志。`_run_view` 增加 `"optimizer"`、`"trigger"`、`"keep_checkpoints"`(取自 spec,缺键给默认)。
- 既有入口遇到被删的 checkpoint:续训提交(已有:404)、预览(已有:`选定的 checkpoint 不存在`)、测试器(Task 1:`选定的 LoRA 文件不存在`)。本任务补一个测试确认三者都不是 500。

- [ ] **Step 1: 写失败的测试**

```python
def test_default_new_fields_append_nothing(tmp_path): ...   # 与 EXPECTED_PHASE_ONE_ARGV 相同
def test_optimizer_maps_to_class_path(tmp_path):
    assert argv[argv.index("--customized_optimizer") + 1] == "torch.optim.SGD"
async def test_optimizer_offload_requires_model_offload(client, tmp_path, monkeypatch): ...   # 422
def test_trigger_prefixes_captions_once():
    rows = studio.metadata_rows({**SPEC, "trigger": "lauren"})   # 描述 "a photo" / "lauren on a beach" / ""
    assert [r["prompt"] for r in rows] == ["lauren, a photo", "lauren on a beach", "lauren"]
@pytest.mark.parametrize("bad", ["", "   ", "a\nb", "x" * 101])
async def test_trigger_validation(client, tmp_path, monkeypatch, bad): ...   # 422 或 400
def test_prune_keeps_latest_numerically(tmp_path):
    # step-500, step-1000, step-1500, step-2000 → keep=2 留 step-1500、step-2000
    assert studio.prune_checkpoints(tmp_path, 2) == ["step-500.safetensors", "step-1000.safetensors"]
def test_prune_ignores_foreign_files_and_symlinks(tmp_path): ...
async def test_keep_checkpoints_applies_before_samples(client, tmp_path, monkeypatch):
    # 3 轮、keep_checkpoints=1、带 auto_samples → 样图任务的 checkpoints == ["epoch-2.safetensors"]
async def test_pruned_checkpoint_is_reported_not_500(client, tmp_path, monkeypatch): ...  # 续训 404、预览失败原因可读
```

- [ ] **Step 2: 运行确认失败** → **Step 3: 实现** → **Step 4: 通过**;全量回归
- [ ] **Step 5: Commit** — `git commit -m "Add optimizer choice, trigger word, loader workers and checkpoint retention"`

---

### Task 4: 训练中样图(后端)

**前提:** 生产机试验确认「训练态的 pipeline 在保存 checkpoint 后直接推理、再切回训练态」可行(由控制方完成,结论写在派发说明里)。试验不通过则跳过本任务与 Task 6 中的网格改动。

**Files:**
- Create: `backend/src/services/training_entry.py`, `backend/tests/test_training_live_samples.py`
- Modify: `backend/src/api/routes/training.py`, `backend/src/services/training_studio.py`

**Interfaces:**
- Produces(提交):`AutoSamples.when: Literal["during", "after"] = "after"`(默认保持现有行为)。`when == "during"` 且同时 `model_cpu_offload` → 422「模型 CPU 卸载时不能在训练中出样图,请改为训练完成后」。
- Produces(入口脚本,运行于训练器环境,文件名约定同样图任务:`base-p{i}.png`、`{checkpoint 去掉 .safetensors}-p{i}.png`):
  - 用法:`python training_entry.py <live_samples.json> <训练器脚本路径> <训练器参数…>`;配置键 `prompts`、`seed`、`size`、`steps`、`edit_images`(绝对路径)、`output`。
  - `render(pipe, stem)`:`torch.no_grad()` 下对每条提示词调用 `pipe(prompt, seed=…, width=size, height=size, num_inference_steps=steps[, edit_image=[…]])`,先写 `.<name>` 再 `os.replace`;结束后 `pipe.scheduler.set_timesteps(1000, training=True)`;打印一行 `[samples] <stem>: n images in t s`。
  - 包一层 `safe(pipe, stem)`:任何 `Exception` → `traceback.print_exc()` 并打印 `[samples] <stem> failed: <原因>`,不向外抛。
  - 替换 `diffsynth.diffusion.logger.ModelLogger.save_model`:先调原函数,主进程里再 `safe(unwrap(model).pipe, stem)`;替换 `diffsynth.diffusion.runner.launch_training_task` 与包级同名属性:先 `safe(model.pipe, "base")` 再调原函数。之后 `sys.argv = [脚本, *参数]`,`runpy.run_path(脚本, run_name="__main__")`。
  - 编辑输入图用 `training_preview.flatten_rgb` 读取。
- Produces(`training_studio.py`):`training_command` 在 `spec.get("auto_samples", {}).get("when") == "during"` 时写 `output / "live_samples.json"` 并把 argv 变成 `[python, ENTRY_SCRIPT, live_samples.json, TRAINER_SCRIPT, …原有参数]`;其余情况 argv 与今天完全相同。`when == "during"` 的训练完成后**不再**排样图任务。`live_sample_images(spec) -> list[str]` 给出该训练应有的全部样图名(底模 + 每个将保存的 checkpoint;checkpoint 名按 Global Constraints 里的命名规则由 `save_steps`、轮数、步数推出)。
- Produces(路由):`GET /runs/{run_id}/samples/{name}` 对 `when == "during"` 的训练任务同样可用(从训练任务目录取);`_run_view` 训练任务增加 `"live_samples": {"prompts": [...], "stems": ["base", "step-500", …], "done": <已存在的样图数>} | None`。

- [ ] **Step 1: 写失败的测试**

```python
def test_default_and_after_mode_command_is_unchanged(tmp_path): ...      # argv[1] 是训练器脚本
def test_during_mode_wraps_trainer_script(tmp_path):
    argv = studio.training_command(config, model, d, o, {**SPEC, "auto_samples": {**SAMPLES, "when": "during"}})
    assert argv[1].endswith("training_entry.py") and argv[3].endswith(studio.TRAINER_SCRIPT)
    assert json.loads(Path(argv[2]).read_text())["prompts"] == SAMPLES["prompts"]
def test_live_sample_names_follow_trainer_naming():
    # 10 张 × repeat 1 × 3 轮,save_steps=0 → base + epoch-0..2;save_steps=12 → base + step-12, step-24, step-30
async def test_during_mode_enqueues_no_samples_run(client, tmp_path, monkeypatch): ...
async def test_during_with_cpu_offload_is_422(client, tmp_path, monkeypatch): ...
async def test_live_sample_file_is_served_from_training_run(client, tmp_path, monkeypatch): ...
def test_entry_script_renders_after_each_save_and_restores_training_mode(tmp_path, monkeypatch):
    # 假 diffsynth:ModelLogger.save_model、launch_training_task(调两次 save_model)、pipe 记录调用与 scheduler.set_timesteps
    # 断言:base 先出;每次保存后出图;每次出图后 set_timesteps(1000, training=True);文件名正确;edit_image 每次都带
def test_entry_script_survives_render_failure(tmp_path, monkeypatch):
    # pipe 第二次调用抛 RuntimeError("CUDA out of memory") → 训练函数仍跑完,输出含 "[samples] step-6 failed"
```

- [ ] **Step 2: 运行确认失败** → **Step 3: 实现** → **Step 4: 通过**;全量回归
- [ ] **Step 5: Commit** — `git commit -m "Render sample images inside the training process after each checkpoint"`

---

### Task 5: 前端——测试器、损失曲线、硬件面板、配置与备注、新参数

**Files:**
- Create: `frontend/src/pages/training/TesterTab.tsx`, `tester.ts`, `tester.test.ts`, `LossChart.tsx`, `loss.ts`, `loss.test.ts`, `HardwarePanel.tsx`, `RunConfig.tsx`
- Modify: `frontend/src/pages/training/{PreviewTab,RunsTab,JobShell,LaunchTab,api}.tsx/ts`, `launch/{AdvancedParams.tsx}`, `launch.ts`, `frontend/src/pages/TrainingStudio.tsx`, `frontend/src/pages/TrainingStudio.css`

**Interfaces:**
- Produces(`loss.ts`):
  - `smooth(points: {step: number, loss: number}[], factor: number): {step, loss, smoothed}[]` — 指数滑动平均,`factor` 0–0.99,0 时 `smoothed === loss`;带偏差修正(首点不被拉向 0)。
  - `learningRate(step: number, lr: number, warmUp: number, accumulation: number): number` — `update = floor((step - 1) / accumulation)`;返回 `lr * min(1, (update + 1) / max(1, warmUp))`。
- Produces(`tester.ts`):`testBody(form) -> 请求体`(只发所选来源对应的键)、`testProblem(form) -> string | null`(「至少选择一个 LoRA」「提示词未填写」「强度需在 0–2 之间」「同一个 LoRA 不能选两次」)。
- [ ] **Step 1: 写失败的测试**

```ts
expect(smooth([{step:1,loss:1},{step:2,loss:0}], 0)[1].smoothed).toBe(0)
expect(smooth([{step:1,loss:1},{step:2,loss:1}], 0.9)[0].smoothed).toBeCloseTo(1)
expect(learningRate(1, 1e-4, 5, 1)).toBeCloseTo(2e-5)
expect(learningRate(5, 1e-4, 5, 1)).toBeCloseTo(1e-4)
expect(learningRate(8, 1e-4, 5, 4)).toBeCloseTo(4e-5)     // 第 8 步属于第 2 次更新
expect(testProblem({ loras: [], prompt: 'x' })).toBe('至少选择一个 LoRA')
expect(testBody(form).loras[0]).toEqual({ run: 'r'.repeat(32), checkpoint: 'epoch-0.safetensors', strength: 0.6 })
```

- [ ] **Step 2: 运行确认失败** → **Step 3: 实现两个纯函数模块** → **Step 4: 通过**
- [ ] **Step 5: 实现界面**
  - 页签「LoRA 测试」(放在「效果预览」之后):LoRA 行(最多 3 行,可增删):来源单选「训练任务」(任务下拉 + checkpoint 下拉)/「LoRA 库」(`GET /loras` 的文件下拉;根目录未配置时显示「尚未配置 ComfyUI 的 LoRA 根目录」)、强度滑杆 0–2 步进 0.05;提示词、种子、尺寸、步数;可选「上传输入图」(沿用 `EditPreviewInputs`,需先选一个编辑训练任务作为归属);按钮「生成对比」;下方列出最近的测试任务(`kind === 'test'`),选中后用现有滑动对比组件显示底模与 LoRA 图,并列出各 LoRA 与强度。
  - `LossChart`(替换 `PreviewTab` 里的内联图表,`RunsTab` 的训练任务详情也显示):Loss 原始线(淡色)+ 平滑线、右轴学习率线(用任务的 `learning_rate`、`warm_up_steps`、`gradient_accumulation_steps`,旧任务缺键取 1e-4 / 5 / 1);控件:平滑度滑杆(默认 0.6)、「对数坐标」开关、「学习率」开关。
  - `HardwarePanel`:放在「训练记录」页右侧;轮询 `GET /hardware`(有活动任务时 2 秒,否则 10 秒;页签不可见时停);显示训练卡名称、温度、负载、功耗(含上限)、显存条、CPU 负载 / 核数、内存条;缺失项显示「—」。
  - `RunConfig`:任务详情里两个折叠区「提交参数」「训练器实际参数」(等宽、可复制),以及「备注」文本框(失焦保存,保存失败有提示)。
  - `AdvancedParams`:新增优化器下拉(AdamW / Adam / SGD)、「优化器 CPU 卸载」(仅在模型 CPU 卸载开启时可用)、数据加载线程数、「只保留最近 N 个 checkpoint」(空 = 全部保留);基础区新增「触发词」输入框(说明:「训练时加在每条描述前」)。
  - 「效果预览」的手动对比增加「LoRA 强度」滑杆(默认 1)。
- [ ] **Step 6:** `npm test`、`npm run lint`、`npx tsc -b` → 通过(构建由 CI 跑)
- [ ] **Step 7: Commit** — `git commit -m "Add the LoRA tester tab, loss chart controls, hardware panel, run config and notes"`

---

### Task 6: 前端——训练中样图;文档;真机清单

**Files:**
- Modify: `frontend/src/pages/training/{SamplesGrid.tsx,samples.ts,samples.test.ts,RunsTab.tsx,api.ts}`, `launch/SampleSettings.tsx`, `launch.ts`, `docs/training-studio.md`, `backend/tests/manual/verify_training_params.md`
- Create: `backend/tests/manual/verify_training_tester.md`

- [ ] **Step 1:** `SampleSettings` 增加「出图时机」单选:「训练中(每次保存 checkpoint 后)」/「训练完成后」;模型 CPU 卸载开启时前者禁用并说明原因。提交体带 `when`。
- [ ] **Step 2:** `SamplesGrid` 支持两种数据源:样图任务(现有)与训练任务的 `live_samples`(列 = `stems` 去掉 `base`,图片从训练任务自己取;训练运行中按 `done` 递增逐张出现;某列在其后的列已出现而它仍缺失时显示「未生成」而不是加载占位)。把「某格是否应已存在」的判断放进 `samples.ts` 并加单元测试。点格子进入对比的行为不变。
- [ ] **Step 3:** `npm test`、`npm run lint`、`npx tsc -b` → 通过
- [ ] **Step 4: 文档** — `docs/training-studio.md` 增加「LoRA 测试器」「训练中样图」「训练观测(损失曲线、硬件、配置、备注)」三节,并在「高级参数」补上新参数;写明训练器不支持、因此没有的选项(见 spec 非目标),以及 `dataset_id` 可空后只进不退。
- [ ] **Step 5: 更正 `verify_training_params.md`** — checkpoint 名从 `epoch-0` 起;第 6 项改为「样图任务里最后一个 checkpoint 的图与手动预览同参数的 `lora.png` 逐像素一致」。
- [ ] **Step 6: 写 `verify_training_tester.md`**(格式同其他清单,结果栏留空):测试器(训练 checkpoint 强度 0 / 0.5 / 1 三次,强度 0 的图应与底模一致;LoRA 库文件;两个 LoRA 叠加;编辑输入图);训练中样图(每 N 步保存,训练不中断、每列在保存后出现、训练结束后的最终 loss 与不出样图的同参数任务量级一致、显存峰值);优化器 Adam / SGD 各跑一个最小任务;触发词出现在 `metadata.json`;只保留最近 2 个;硬件面板数值与 `nvidia-smi` 一致;备注保存。
- [ ] **Step 7: Commit** — `git commit -m "Show samples as they are rendered during training and document the tester"`
- [ ] **Step 8: 真机验收(合并上线后由控制方在生产机执行)** — 按两份清单执行;起不来的参数从界面与 `RunInput` 删掉。
