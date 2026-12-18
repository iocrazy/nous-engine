# 训练工坊二期 · PR 3 训练参数与自动样图 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 发起训练页用上训练器已支持的参数(梯度累积、分辨率策略、预热、权重衰减、两种 CPU 卸载、从已有 LoRA 续训),显示预计步数;训练成功后自动生成「checkpoint × 提示词」样图网格。

**Architecture:** 新参数只是 `RunInput` → `run.spec` → `training_command` 的映射,旧 spec 缺键时取与今天行为一致的默认值。自动样图是一种新的任务 `kind: "samples"`:一个进程加载一次模型,先出各提示词的底模图,再逐个 checkpoint 加载 LoRA 出图、卸载,走现有串行队列。

**Tech Stack:** 同 PR 1;训练器 DiffSynth-Studio 固定提交 `4f67cdf`。

**Spec:** `docs/superpowers/specs/2026-12-17-training-studio-dataset-and-training-design.md`(「三、训练页」)。**前置:PR 1、PR 2 已合并。**

## Global Constraints

- PR 1、PR 2 的 Global Constraints 全部继续适用。
- 参数名以固定提交的 `diffsynth/diffusion/parsers.py` 为准(已核实):`--gradient_accumulation_steps`、`--height`、`--width`、`--max_pixels`、`--min_pixels`、`--warm_up_steps`(默认 5)、`--weight_decay`(默认 0.01)、`--use_gradient_checkpointing_offload`、`--enable_model_cpu_offload`、`--lora_checkpoint`。
- 新参数的默认值必须让命令行与今天**完全相同**(默认值不追加任何新 flag)。
- `--use_gradient_checkpointing` 保持常开,不做成开关。`gpu` 不可选。不暴露 `--fp8_models`、`--quant_options`。
- 没有「训练中预览」:样图任务在训练成功后入队;界面文案固定为「训练完成后自动生成」。
- 样图任务与训练、预览共用同一串行队列与训练卡,不新增并行度。
- 测试不得真起训练或出图进程。

## Review Focus

1. 重试一个 PR 3 之前提交的旧任务(spec 里没有任何新键)→ 命令行与当年一致,不 KeyError。(Task 1)
2. 固定分辨率只填了宽没填高,或不是 32 的倍数 → 422,不带着半套参数入队。(Task 1)
3. 续训选的 checkpoint 所属任务 Rank 不同 / 模式不同 / 文件已被清理 → 422 / 404,不让训练器启动后才失败。(Task 2)
4. checkpoint 文件名按字典序排会把 `step-1000` 排在 `step-500` 前面 → 取样与网格列顺序都必须按数字排,且必含最后一个。(Task 3)
5. 训练成功但自动样图入队时预检不通过(GPU 配置变了、磁盘满)→ 训练任务仍是 `completed`,样图缺失的原因写在训练任务上可见,不把训练标成失败。(Task 3)

## File Structure

| 文件 | 职责 |
| --- | --- |
| `backend/src/api/routes/training.py`(改) | `RunInput` 新字段与校验、续训解析、样图设置、样图文件接口 |
| `backend/src/services/training_studio.py`(改) | `RECIPE`、`total_steps`、`training_command` 新参数、`pick_checkpoints`、`samples_command`、训练成功后入队 |
| `backend/src/services/training_sample_sheet.py`(建) | 在 DiffSynth 环境里运行的出图脚本(与 `training_preview.py` 并列) |
| `backend/tests/test_training_params.py`(建) | 本 PR 后端测试 |
| `backend/tests/manual/verify_training_params.md`(建) | 真机验收清单 |
| `frontend/src/pages/training/launch/{steps.ts,steps.test.ts,AdvancedParams.tsx,SampleSettings.tsx}`(建);`LaunchTab.tsx`、`RunsTab.tsx`、`PreviewTab.tsx`、`api.ts`(改) | 界面 |

---

### Task 1: 新训练参数与预计步数

**Files:**
- Modify: `backend/src/api/routes/training.py`, `backend/src/services/training_studio.py`
- Test: `backend/tests/test_training_params.py`

**Interfaces:**
- Produces(`RunInput` 新字段,全部进 `spec`):

| 字段 | 类型与范围 | 默认 | 命令行(仅在非默认时追加) |
| --- | --- | --- | --- |
| `gradient_accumulation_steps` | int 1–16 | 1 | `--gradient_accumulation_steps N` |
| `height`、`width` | int \| None,256–2048,32 的倍数,必须同时给或同时不给 | None | 给了:`--height H --width W`,且**不传** `--max_pixels` |
| `min_pixels` | int \| None,65536–`max_pixels`;固定分辨率时不得给 | None | `--min_pixels N` |
| `warm_up_steps` | int 0–1000 | 5 | `--warm_up_steps N` |
| `weight_decay` | float 0–0.1 | 0.01 | `--weight_decay X` |
| `gradient_checkpointing_offload` | bool | False | `--use_gradient_checkpointing_offload` |
| `model_cpu_offload` | bool | False | `--enable_model_cpu_offload` |

- Produces(`training_studio.py`):
  - `RECIPE = {"id": MODEL_ID, "trainer": "diffsynth", "modes": ("image", "edit")}`;`_enqueue` 往训练任务的 spec 写 `"trainer": "diffsynth"`;`preflight` 返回值加 `"trainer": "diffsynth"`
  - `total_steps(spec: dict) -> int` — `ceil(len(samples) * repeat * epochs / spec.get("gradient_accumulation_steps", 1))`;`_run_view` 的训练分支改用它
  - `training_command` 读新键一律用 `spec.get(key, 默认值)`

- [ ] **Step 1: 写失败的测试**

```python
def test_legacy_spec_command_is_unchanged(tmp_path):
    # LEGACY_SPEC 只有一期的键:epochs, repeat, rank, learning_rate, max_pixels, save_steps, samples
    assert studio.training_command(config, model, d, o, LEGACY_SPEC) == EXPECTED_PHASE_ONE_ARGV

def test_new_params_map_to_flags(tmp_path):
    spec = {**LEGACY_SPEC, "gradient_accumulation_steps": 4, "height": 1024, "width": 768,
            "warm_up_steps": 0, "weight_decay": 0.0, "gradient_checkpointing_offload": True,
            "model_cpu_offload": True}
    argv = studio.training_command(config, model, d, o, spec)
    assert argv[argv.index("--gradient_accumulation_steps") + 1] == "4"
    assert argv[argv.index("--height") + 1] == "1024" and argv[argv.index("--width") + 1] == "768"
    assert "--max_pixels" not in argv
    assert argv[argv.index("--warm_up_steps") + 1] == "0" and argv[argv.index("--weight_decay") + 1] == "0.0"
    assert "--use_gradient_checkpointing_offload" in argv and "--enable_model_cpu_offload" in argv

def test_total_steps_divides_by_accumulation():
    assert studio.total_steps({"samples": [0] * 10, "repeat": 3, "epochs": 2}) == 60
    assert studio.total_steps({"samples": [0] * 10, "repeat": 3, "epochs": 2, "gradient_accumulation_steps": 8}) == 8

@pytest.mark.parametrize("extra", [{"height": 1024}, {"height": 1000, "width": 1024},
                                   {"height": 1024, "width": 1024, "min_pixels": 65536},
                                   {"min_pixels": 2_000_000}])            # > 默认 max_pixels
async def test_run_rejects_bad_resolution(client, tmp_path, monkeypatch, extra): ...   # 422

async def test_run_spec_records_trainer(client, tmp_path, monkeypatch):
    assert run_row.spec["trainer"] == "diffsynth"
```

`EXPECTED_PHASE_ONE_ARGV` 在改代码**之前**用当前 `training_command` 的输出生成并粘进测试。

- [ ] **Step 2: 运行确认失败** → **Step 3: 实现** → **Step 4: 通过**
- [ ] **Step 5: Commit** — `git commit -m "Expose gradient accumulation, resolution, warm-up and offload options for training"`

---

### Task 2: 从已有 LoRA 续训

**Files:**
- Modify: `backend/src/api/routes/training.py`, `backend/src/services/training_studio.py`
- Test: `backend/tests/test_training_params.py`

**Interfaces:**
- Produces:
  - `RunInput.resume_run: str | None`(`^[0-9a-f]{32}$`)、`resume_checkpoint: str | None`(同 `PreviewInput.checkpoint` 的正则);必须同时给或同时不给
  - 校验(在 `create_run` 里):源任务存在(否则 404)、`status == "completed"`、`kind` 是训练、`spec.get("mode", "image")` 与本次数据集模式相同、`spec["rank"] == body.rank`,任一不满足 → 422 并说明哪一条(文案:「只能从已完成的训练继续」「模式不一致」「Rank 必须与原任务相同(原任务为 N)」);checkpoint 文件不存在或是符号链接 → 404
  - `spec["resume"] = {"run": resume_run, "checkpoint": resume_checkpoint}`
  - `training_command`:有 `spec.get("resume")` 时追加 `"--lora_checkpoint", str(config.data / "runs" / run / checkpoint)`
  - `_execute` 启动前再次确认该文件存在,否则 `ValueError("续训所用的 checkpoint 已不存在")`
  - `_run_view` 增加 `"resume": spec.get("resume")`;`"rank": spec.get("rank")`(前端续训下拉要用)

- [ ] **Step 1: 写失败的测试**

```python
async def test_resume_maps_to_lora_checkpoint(client, tmp_path, monkeypatch):
    # 先跑完一个任务(假训练器产出 epoch-0.safetensors)→ 再提交带 resume 的任务
    argv = studio.training_command(config, model, d, o, second.spec)
    assert argv[argv.index("--lora_checkpoint") + 1].endswith(f"runs/{first_id}/epoch-0.safetensors")
async def test_resume_rejects_rank_mismatch(client, tmp_path, monkeypatch):
    assert resp.status_code == 422 and "Rank" in resp.json()["detail"]
async def test_resume_rejects_unfinished_or_preview_source(client, tmp_path, monkeypatch): ...
async def test_resume_rejects_mode_mismatch(client, tmp_path, monkeypatch): ...
async def test_resume_missing_checkpoint_is_404(client, tmp_path, monkeypatch): ...
async def test_resume_requires_both_fields(client, tmp_path, monkeypatch): ...   # 422
```

- [ ] **Step 2: 运行确认失败** → **Step 3: 实现** → **Step 4: 通过**
- [ ] **Step 5: Commit** — `git commit -m "Continue LoRA training from an earlier checkpoint"`

---

### Task 3: 训练完成后自动样图

**Files:**
- Create: `backend/src/services/training_sample_sheet.py`
- Modify: `backend/src/api/routes/training.py`, `backend/src/services/training_studio.py`
- Test: `backend/tests/test_training_params.py`

**Interfaces:**
- Produces(提交):`RunInput.auto_samples: AutoSamples | None`,`AutoSamples = {prompts: list[str](1–4 条,每条 1–2000 字且非空白), seed: int = 42, size: Literal[512, 768, 1024] = 768, steps: int 5–50 = 25, group: str | None}`。编辑数据集必须给 `group` 且它在本次提交的 `group_keys` 里;普通数据集不得给 `group`;违反 → 422。存入 `spec["auto_samples"]`
- Produces(`training_studio.py`):
  - `artifact_order(name: str) -> tuple[bool, int]` — 返回 `(name.startswith("epoch"), int(文件名里的数字))`:`step-*` 在前、`epoch-*` 在后,各自按数字升序(每轮结束保存的是 `epoch-*`,所以最后一个 epoch 文件就是最终权重)。不用字典序,也不用 `mtime`
  - `run_metrics` 返回的 `artifacts` 改用 `artifact_order` 排序(现有字典序是错的)
  - `pick_checkpoints(artifacts: list[str], limit: int = 8) -> list[str]` — 输入已排序;不超过 `limit` 原样返回;否则等距取 `limit` 个下标 `round(i * (n - 1) / (limit - 1))`,去重保序,必含首尾
  - `samples_command(config, model: Path, output: Path, spec: dict) -> list[str]` — 写 `output / "samples.json"`:`{"prompts", "seed", "size", "steps", "checkpoints": [绝对路径…], "edit_images": [绝对路径…], "output", "processor", "weights"}`,argv = `[trainer python, SAMPLE_SHEET_SCRIPT, samples.json]`
  - `_execute`:`kind == "samples"` 走 `samples_command`;成功条件是 `samples.json` 里预期的全部图片都存在,否则 `ValueError("训练器未生成完整的样图")`
  - 入队:训练任务 `completed` 之后、且 `spec` 有 `auto_samples` 时,新建一个 `TrainingRun`:`name = f"{run.name[:105]} · 自动样图"`,`spec = {"kind": "samples", "source_run": run.id, "checkpoints": pick_checkpoints(...), **auto_samples 的 prompts/seed/size/steps, "edit_images": […相对路径], "gpu": run.spec["gpu"], "model_path": run.spec["model_path"], "recipe_revision": …}`。入队本身抛任何异常 → `logger.exception`,并把训练任务的 `error` 写成 `"训练已完成;自动样图未能入队:<原因>"`,`status` 保持 `completed`
- Produces(出图脚本,输出文件名是前后端的契约):底模图 `base-p{i}.png`;LoRA 图 `{checkpoint 去掉 .safetensors}-p{i}.png`,`i` 从 0 起。流程:加载模型一次 → 每条提示词出底模图 → 对每个 checkpoint:`convert_state_dict` → `validate_lora_targets`(从 `training_preview.py` import)→ `pipe.load_lora(pipe.dit, state_dict=…, hotload=False)` → 每条提示词出图 → `pipe.clear_lora()`。`edit_images` 非空时每次调用带 `edit_image`
- Produces(路由):
  - `GET /runs/{run_id}/samples/{name}` — `name` 匹配 `^(?:base|(?:step|epoch)-[0-9]+)-p[0-3]\.png$`;仅 `kind == "samples"` 的任务;`FileResponse(media_type="image/png")`;不存在 404
  - `_run_view`:`total_steps` 对 `samples` 任务 = `len(prompts) * (len(checkpoints) + 1)`;增加 `"prompts"`、`"checkpoints"`(仅 samples 任务);训练任务增加 `"samples_run": <其自动样图任务 id 或 None>`(查 `spec["source_run"] == run.id` 且 `kind == "samples"` 的最新一条;列表接口一次查询取全,避免 N+1)
  - `get_run`:samples 任务运行中时 `step` = 输出目录里已有的 png 数
  - 取消样图任务走现有 `POST /runs/{id}/cancel`;`retry` 对 samples 任务同样可用(复制 spec 重新入队)

- [ ] **Step 1: 写失败的测试**

```python
def test_artifacts_sort_numerically(tmp_path):
    for n in ("step-1000", "step-500", "epoch-10", "epoch-2"): (tmp_path / f"{n}.safetensors").write_bytes(b"x")
    assert studio.run_metrics(tmp_path)["artifacts"] == [
        "step-500.safetensors", "step-1000.safetensors", "epoch-2.safetensors", "epoch-10.safetensors"]

def test_pick_checkpoints():
    names = [f"step-{i}.safetensors" for i in range(1, 21)]
    picked = studio.pick_checkpoints(names)
    assert len(picked) == 8 and picked[0] == names[0] and picked[-1] == names[-1]
    assert studio.pick_checkpoints(names[:3]) == names[:3]

async def test_completed_training_enqueues_one_samples_run(client, tmp_path, monkeypatch):
    # 提交带 auto_samples(2 条提示词)的训练 → 驱动 worker 跑完(假训练器)
    assert samples_run.spec["kind"] == "samples" and samples_run.spec["source_run"] == run_id
    assert samples_run.spec["checkpoints"] == ["epoch-0.safetensors"]
    assert view["total_steps"] == 4 and training_view["samples_run"] == samples_run.id

async def test_no_auto_samples_means_no_extra_run(client, tmp_path, monkeypatch): ...
async def test_failed_training_enqueues_nothing(client, tmp_path, monkeypatch): ...

async def test_enqueue_failure_keeps_training_completed(client, tmp_path, monkeypatch):
    # monkeypatch 入队函数抛 RuntimeError("disk full")
    assert run.status == "completed" and run.error.startswith("训练已完成;自动样图未能入队")

async def test_edit_auto_samples_requires_group_in_selection(client, tmp_path, monkeypatch): ...   # 422

async def test_samples_file_route_validates_name(client, tmp_path, monkeypatch):
    for bad in ("../train.log", "base-p9.png", "epoch-0.safetensors"):
        assert (await client.get(f"/api/v1/training/runs/{sid}/samples/{bad}")).status_code in (404, 422)
```

- [ ] **Step 2: 运行确认失败** → **Step 3: 实现** → **Step 4: 通过**;`uv run pytest tests -n 8` 全量回归
- [ ] **Step 5: Commit** — `git commit -m "Generate a checkpoint by prompt sample grid after training completes"`

---

### Task 4: 前端——高级参数、预计步数、续训、样图设置

**Files:**
- Create: `frontend/src/pages/training/launch/steps.ts`, `steps.test.ts`, `AdvancedParams.tsx`, `SampleSettings.tsx`
- Modify: `frontend/src/pages/training/LaunchTab.tsx`, `api.ts`

**Interfaces:**
- Produces(`steps.ts`):
  - `estimateSteps(count: number, repeat: number, epochs: number, accumulation: number): number` — 与后端 `total_steps` 同式
  - `checkpointCount(steps: number, saveSteps: number, epochs: number): number` — `saveSteps > 0` 时 `floor(steps / saveSteps) + 1`(末尾的 epoch 权重),否则 `epochs`
- Produces(`api.ts`):`Environment` 加 `trainer: string`;`Run` 加 `mode`、`rank`、`resume`、`samples_run`、`prompts?`、`checkpoints?`

- [ ] **Step 1: 写失败的测试**

```ts
expect(estimateSteps(56, 50, 5, 1)).toBe(14000)
expect(estimateSteps(10, 3, 2, 8)).toBe(8)
expect(checkpointCount(14000, 500, 5)).toBe(29)
expect(checkpointCount(60, 0, 3)).toBe(3)
```

- [ ] **Step 2: 运行确认失败** → **Step 3: 实现 `steps.ts`** → **Step 4: 通过**
- [ ] **Step 5: 实现界面**
  - 基础区在轮数旁实时显示「预计 N 步 · 将保存 M 个 checkpoint」。
  - `AdvancedParams`(折叠,默认收起):梯度累积;分辨率策略单选「动态 · 保持宽高比」(显示最大像素、最小像素)/「固定」(显示宽、高,步进 32);预热步数;权重衰减;开关「梯度检查点卸载到内存」;开关「模型 CPU 卸载」(说明文案:「省显存,明显变慢」)。
  - 显存提示条:`训练卡空闲 X GiB / 配方下限 40 GiB`;空闲低于下限时加一行「可开启模型 CPU 卸载,或等待设备空闲;任务会排队等待」。不自动改开关。
  - 「从已有 LoRA 继续」:下拉列出 `status === 'completed'`、训练类型、`mode` 与当前数据集一致的任务;选中后第二个下拉选它的 checkpoint;选中时把 Rank 输入框设为该任务的 `rank` 并禁用。
  - `SampleSettings`:开关「训练完成后自动生成样图」;打开后 1–4 条提示词(可增删)、种子、尺寸、步数;编辑模式另有「输入图取自」下拉(本次所选的组)。
  - 只读行「训练器 · DiffSynth-Studio」(取 `check.data.trainer`)。
  - 提交体带上全部新字段;未改动的字段照常发默认值。
- [ ] **Step 6:** `npm run build && npm test` → 通过
- [ ] **Step 7: Commit** — `git commit -m "Add advanced parameters, step estimate, resume and sample settings to launch tab"`

---

### Task 5: 前端——样图网格;文档;真机验收

**Files:**
- Modify: `frontend/src/pages/training/RunsTab.tsx`, `PreviewTab.tsx`, `frontend/src/pages/TrainingStudio.css`, `docs/training-studio.md`
- Create: `backend/tests/manual/verify_training_params.md`

- [ ] **Step 1: `RunsTab`** — 训练任务有 `samples_run` 时显示「自动样图」区块:状态(排队 / 生成中 a/b / 完成 / 失败原因)、「取消」按钮(调 samples 任务的 cancel)。网格:行 = 提示词(行首显示提示词,第一列是「底模」),列 = checkpoint(列头显示 `step-500` 这类名字);格子图片 `ROOT + /runs/{samples_run}/samples/{name}`,未生成的显示占位。训练任务的 `error` 以「训练已完成;」开头时用提示样式而不是错误样式。任务列表里 `kind === 'samples'` 的行显示徽标「样图」。
- [ ] **Step 2: 点格子进入对比** — 点任一 LoRA 格子 → 切到「效果预览」,用现有滑动对比组件显示 `base-p{i}.png` 与该格图片,并预选该 checkpoint 供发布;此时不发起新的预览任务。手动「生成底模与 LoRA 对比」入口保留不变。
- [ ] **Step 3:** `npm run build && npm test` → 通过
- [ ] **Step 4: 文档** — `docs/training-studio.md` 加两节:「高级参数」(逐项对应训练器 flag)与「自动样图」(写明是训练完成后生成、超过 8 个 checkpoint 等距取 8 个)。
- [ ] **Step 5: 写 `backend/tests/manual/verify_training_params.md`** — 真机清单,留空结果栏:
  1. 基线:默认参数、少量素材 1 轮,记录显存峰值与耗时。
  2. 逐个只改一项各跑一个最小任务并记录显存峰值 / 耗时 / 是否成功:梯度累积 4;固定 768×768;最小像素;预热 0;权重衰减 0;梯度检查点卸载;模型 CPU 卸载;从基线任务的 checkpoint 续训。
  3. `loss.csv` 的 `step` 列在梯度累积 4 时的最大值是否等于界面的预计步数(验证 `total_steps` 的口径)。
  4. 自动样图:3 个 checkpoint × 2 条提示词,网格完整;期间生产推理与 ComfyUI 正常。
  5. 编辑任务的自动样图(输入图取自快照组)。
- [ ] **Step 6: Commit** — `git commit -m "Show the automatic sample grid on training runs"`
- [ ] **Step 7: 真机验收(合并上线后由用户在生产机执行,非 CI)** — 按 Step 5 清单执行并填回结果。**第 2 项里起不来的参数**:开一个后续小 PR 从 `RunInput` 与 `AdvancedParams` 里删掉它(spec 反目标:界面上不留点了起不来的参数)。**第 3 项不一致**:改 `total_steps` 与 `estimateSteps` 两处公式及其测试。
