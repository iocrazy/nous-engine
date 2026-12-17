# 训练工坊二期 · PR 2 编辑数据集与编辑 LoRA Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 管理员能建「1–4 路输入 → 一路输出」的编辑数据集,用它训练 Qwen-Image-2.1 编辑 LoRA,并用同一组输入图对比底模与 LoRA。

**Architecture:** 数据集加 `mode` 与输入分类列表,素材加 `slot` 与可手动覆盖的 `group_key`;分组是从素材实时算出来的,不单独存。训练快照每项多带 `edit_files`,训练命令与预览脚本按 `spec["mode"]` 分支。

**Tech Stack:** 同 PR 1;训练器 DiffSynth-Studio 固定提交 `4f67cdf`。

**Spec:** `docs/superpowers/specs/2026-12-17-training-studio-dataset-and-training-design.md`(「二、编辑数据集与编辑 LoRA」)。**前置:PR 1 已合并**(`2026-12-17-training-1-dataset-studio.md`)。

## Global Constraints

- PR 1 的 Global Constraints 全部继续适用。
- 给**已存在**的表加列必须双写:`src/api/main.py` 的 `_MICRO_MIGRATIONS` 加 `ALTER TABLE … ADD COLUMN IF NOT EXISTS …`(生产走这条),同时加一个 Alembic 迁移。
- 数据集模式建后不可改。输入分类 1–4 路。
- 编辑训练的命令行与一期唯一的差别:`--data_file_keys image,edit_image` 加 `--extra_inputs edit_image`;metadata 每行 `{"image": 输出文件, "edit_image": [输入文件…], "prompt": 指令}`。已在固定提交核实:`UnifiedDataset.default_image_operator` 接受列表,`QwenImage21Pipeline.__call__` 的 `edit_image` 接受列表。
- 普通数据集与历史 run 的行为逐字节不变(`spec` 里没有 `mode` 键即视为 `image`)。
- 测试不得真起训练或预览进程;`setup_trainer` 的假训练脚本是唯一的执行方式。

## Review Focus

1. 一组里某路输入有两张图(用户把 `1_start_1.jpg` 传了两个版本)→ 该组标为不可训练并说明「输入 N 多于一张」,不是悄悄取第一张。(Task 1)
2. 素材名没有 `_`(`7.png`)→ 整个 stem 当组键,能和 `7_in.png` 配成一组。(Task 1)
3. 删除一个还有素材的输入分类 → 409,不丢素材。(Task 2)
4. 编辑数据集提交训练后,某组的输入图被删 → 文件保留(`referenced_files` 必须把 `edit_files` 也算进去),重试仍可用。(Task 3)
5. 对编辑任务发起预览却不给输入图 → 422;给了不属于该快照的组键 → 422。(Task 4)

## File Structure

| 文件 | 职责 |
| --- | --- |
| `backend/src/models/training.py`(改) | `TrainingDataset.mode`、`.slots`;`TrainingSample.slot`、`.group_key` |
| `backend/src/api/main.py`(改)+ `backend/alembic/versions/20261217_<rev>_training_edit_datasets.py`(建) | 四个新列 |
| `backend/src/services/training_groups.py`(建) | 组键、分组、可训练性判定——纯逻辑 |
| `backend/src/api/routes/training_datasets.py`(改) | 建数据集带模式、分类管理、上传带 `slot`、`regroup`、编辑反推、编辑导出 |
| `backend/src/api/routes/training.py`、`backend/src/services/training_studio.py`、`backend/src/services/training_preview.py`(改) | 按组提交、编辑命令、编辑预览 |
| `backend/tests/test_training_edit.py`(建) | 本 PR 后端测试 |
| `backend/tests/manual/verify_training_edit.md`(建) | 真机验收步骤与结果记录 |
| `frontend/src/pages/training/EditDatasetTab.tsx`、`dataset/groups.ts`(建);`DatasetTab.tsx`、`LaunchTab.tsx`、`PreviewTab.tsx`、`api.ts`(改) | 界面 |

---

### Task 1: 模式、分类与分组逻辑

**Files:**
- Modify: `backend/src/models/training.py`, `backend/src/api/main.py`
- Create: `backend/alembic/versions/20261217_<rev>_training_edit_datasets.py`, `backend/src/services/training_groups.py`
- Test: `backend/tests/test_training_edit.py`

**Interfaces:**
- Produces(列):`training_datasets.mode VARCHAR(8) NOT NULL DEFAULT 'image'`、`training_datasets.slots JSON`(输入分类名列表,普通模式为 NULL);`training_samples.slot INTEGER`(NULL = 普通模式,0 = 输出,1..n = 第 n 路输入)、`training_samples.group_key VARCHAR(255)`(NULL = 用推导值)
- Produces(`training_groups.py`):
  - `derive_key(stem: str) -> str` — `stem.split("_", 1)[0]`
  - `@dataclass Group: key: str; output: dict | None; inputs: list[dict | None]; problems: list[str]`(`output`/`inputs` 里是 `sample_view`)
  - `build_groups(samples: list[dict], slot_count: int) -> list[Group]` — 输入是带 `slot`、`group_key`、`stem` 的 `sample_view`(本任务给 `sample_view` 加这三个键);组按其首个素材的 `position` 排序
  - `trainable(group: Group, *, allow_blank: bool) -> bool` — `problems` 去掉「缺少描述」(当 `allow_blank`)后为空
  - `problems` 的固定文案:`"缺少输出"`、`"输出多于一张"`、`f"输入 {n} 缺少"`、`f"输入 {n} 多于一张"`、`"缺少描述"`

- [ ] **Step 1: 写失败的测试**

```python
def test_derive_key():
    assert [g.derive_key(s) for s in ("1_end", "1_start_1", "7", "a_b_c")] == ["1", "1", "7", "a"]

def test_build_groups_reports_every_problem():
    samples = [S("1_end", 0, caption="x"), S("1_start_1", 1), S("1_start_2", 2),
               S("2_end", 0, caption=""), S("2_start_1", 1), S("2_start_1b", 1),
               S("3_start_1", 1)]
    one, two, three = g.build_groups(samples, 2)
    assert one.problems == [] and len(one.inputs) == 2
    assert two.problems == ["输入 1 多于一张", "输入 2 缺少", "缺少描述"]
    assert three.problems == ["缺少输出", "输入 2 缺少"]
    assert g.trainable(one, allow_blank=False) and not g.trainable(two, allow_blank=True)

def test_manual_group_key_overrides_derived():
    samples = [S("x_end", 0, caption="c"), S("y_in", 1, group_key="x")]
    assert g.build_groups(samples, 1)[0].problems == []
```

- [ ] **Step 2: 运行确认失败** → **Step 3: 实现**(多于一张时 `output` / 该路 `inputs[n-1]` 取 `position` 最小的那张用于显示,但 `problems` 必须记录)→ **Step 4: 通过**
- [ ] **Step 5: Commit** — `git commit -m "Add edit dataset mode and grouping rules"`

---

### Task 2: 编辑数据集接口

**Files:**
- Modify: `backend/src/api/routes/training_datasets.py`, `backend/src/services/training_datasets.py`
- Test: `backend/tests/test_training_edit.py`

**Interfaces:**
- Consumes: Task 1 的 `build_groups`、`Group`。
- Produces(路由):
  - `POST /datasets` body 增加 `mode: Literal["image","edit"] = "image"`、`slots: list[str] | None`(edit 时默认 `["输入"]`,1–4 项,每项过 `check_label`、互不重名);列表与详情都返回 `mode`、`slots`
  - `PUT /datasets/{id}/slots` body `{"slots": [{"from": int | None, "name": str}, …]}`(1–4 项)— `from` 是原来的分类序号(1 起),`None` 表示新建;同一 `from` 出现两次 → 422;没被任何项引用的原分类如果还有素材 → 409「输入 N 还有素材,请先移走或删除」;其余素材的 `slot` 按新位置重写。普通数据集调用 → 409
  - 上传:编辑数据集必须带表单字段 `slot`(0..分类数),否则 422;普通数据集带 `slot` → 422
  - `POST …/samples/batch` 新增 `action: "regroup"`,字段 `group_key: str | None`(过 `check_label`;`None` = 恢复推导值)
  - `GET /datasets/{id}`:编辑数据集额外返回 `groups: [{key, output, inputs, problems}]`
  - 反推:编辑数据集只允许对 `slot == 0` 的素材反推(否则 422);发给视觉模型的内容是「该组各路输入图(按分类顺序)+ 输出图 + 指令」。该组任一路输入缺失 → 422「该组输入不完整」
  - 导出:编辑数据集的 ZIP 布局为 `output/<显示名>`、`input_<n>/<显示名>`、根目录 `metadata.json`(只含可训练的组,`allow_blank=True` 口径,行格式同训练用 metadata,路径相对 ZIP 根)
- Produces(服务):`async def caption_images(images: list[str], question: str, model: str) -> str` — 放在 `services/training_datasets.py`;请求体与 `routes/understand.py::call_vllm` 相同,只是 `content` 里有多个 `image_url`;非 200 抛 `httpx.HTTPStatusError`。普通数据集仍走 `call_vllm`。

- [ ] **Step 1: 写失败的测试**

```python
async def test_create_edit_dataset_defaults(client): ...   # mode == "edit", slots == ["输入"]
async def test_slots_reorder_remaps_samples(client): ...   # [{"from":2,"name":"背景"},{"from":1,"name":"人物"}] 后原 slot 1 的素材变 slot 2
async def test_slots_delete_nonempty_is_409(client): ...
async def test_upload_requires_slot_in_edit_dataset(client): ...   # 无 slot → 422;slot 超范围 → 422
async def test_dataset_returns_groups_with_problems(client): ...   # 只传输出 → problems == ["输入 1 缺少", "缺少描述"]
async def test_regroup_moves_sample_between_groups(client): ...
async def test_edit_caption_sends_inputs_then_output(client, monkeypatch):
    # monkeypatch caption_images,断言 len(images) == 2 且保存后的描述是其返回值
async def test_edit_caption_rejects_input_sample(client): ...      # 422
async def test_edit_export_layout(client, tmp_path, monkeypatch):
    assert sorted(names) == ["input_1/1_start_1.png", "metadata.json", "output/1_end.png"]
    assert json.loads(z.read("metadata.json")) == [
        {"image": "output/1_end.png", "edit_image": ["input_1/1_start_1.png"], "prompt": "把背景换成雪地"}]
```

- [ ] **Step 2: 运行确认失败** → **Step 3: 实现** → **Step 4: 通过**
- [ ] **Step 5: Commit** — `git commit -m "Add edit dataset endpoints for slots, grouping, captioning and export"`

---

### Task 3: 按组提交训练

**Files:**
- Modify: `backend/src/api/routes/training.py`, `backend/src/services/training_studio.py`, `backend/src/services/training_datasets.py`
- Test: `backend/tests/test_training_edit.py`

**Interfaces:**
- Produces:
  - `RunInput.sample_ids` 改为可选,新增 `group_keys: list[str] | None`(1–2000,不重复)。普通数据集必须给 `sample_ids`、不得给 `group_keys`;编辑数据集相反;违反 → 422
  - 编辑提交的校验:每个组键存在且 `trainable(group, allow_blank=body.allow_blank)`,否则 422,`detail = {"message": "有样本组不能训练", "groups": [{"key": k, "problems": […]}]}`
  - 编辑快照:`spec["mode"] = "edit"`;`spec["samples"]` 每项 = 输出图的 `sample_view` 再加 `"group": key`、`"edit_files": [输入1文件, …]`(按分类顺序)
  - `training_studio.metadata_rows(spec: dict) -> list[dict]` — 普通:`{"image", "prompt"}`;编辑:加 `"edit_image": sample["edit_files"]`。`_execute` 改用它
  - `training_command`:`spec.get("mode") == "edit"` 时 `--data_file_keys` 的值为 `"image,edit_image"`,并追加 `"--extra_inputs", "edit_image"`
  - `referenced_files` 把每项的 `edit_files` 也并入

- [ ] **Step 1: 写失败的测试**

```python
async def test_edit_run_snapshot_and_command(client, tmp_path, monkeypatch):
    config = setup_trainer(tmp_path, monkeypatch)
    # 建 2 路编辑数据集、1 个完整组 → POST /runs {"group_keys": ["1"], …}
    spec = run_row.spec
    assert spec["mode"] == "edit" and spec["samples"][0]["edit_files"] == [in1_file, in2_file]
    assert studio.metadata_rows(spec) == [{"image": out_file, "edit_image": [in1_file, in2_file], "prompt": "指令"}]
    command = studio.training_command(config, model, dataset_dir, out_dir, spec)
    assert command[command.index("--data_file_keys") + 1] == "image,edit_image"
    assert command[command.index("--extra_inputs") + 1] == "edit_image"

def test_image_run_command_is_unchanged(tmp_path):
    command = studio.training_command(config, model, d, o, IMAGE_SPEC)   # 无 mode 键
    assert command[command.index("--data_file_keys") + 1] == "image" and "--extra_inputs" not in command

async def test_edit_run_rejects_untrainable_group(client, tmp_path, monkeypatch):
    assert resp.status_code == 422 and resp.json()["detail"]["groups"] == [{"key": "2", "problems": ["输入 2 缺少"]}]
async def test_run_rejects_wrong_selector_for_mode(client, tmp_path, monkeypatch): ...
async def test_delete_input_keeps_file_referenced_by_edit_run(client, tmp_path, monkeypatch): ...
```

- [ ] **Step 2: 运行确认失败** → **Step 3: 实现** → **Step 4: 通过**
  `uv run pytest tests/test_training_studio.py tests/test_training_datasets.py tests/test_training_edit.py -n 4`
- [ ] **Step 5: Commit** — `git commit -m "Submit edit LoRA training from sample groups"`

---

### Task 4: 编辑预览

**Files:**
- Modify: `backend/src/api/routes/training.py`, `backend/src/services/training_studio.py`, `backend/src/services/training_preview.py`
- Test: `backend/tests/test_training_edit.py`

**Interfaces:**
- Produces:
  - `POST /runs/{run_id}/preview-inputs`(multipart,字段名 `files`,1–4 张,每张过 `_inspect_image` 与 24 MiB 限制;仅当源任务 `mode == "edit"`,否则 409)→ 201 `{"token": <32 位 hex>}`;文件存 `settings().data / "preview-inputs" / token / f"{序号}.{扩展名}"`
  - `PreviewInput` 新增 `group: str | None`、`inputs_token: str | None`(`^[0-9a-f]{32}$`)。源任务是编辑任务时二者必须**恰好给一个**,否则 422;`group` 必须是源任务快照里的组键,否则 422;`inputs_token` 目录不存在 → 404。源任务是普通任务时二者都不得给 → 422
  - 预览 `spec["edit_images"]: list[str]` — 相对 `settings().data` 的路径(`datasets/<dataset_id>/<file>` 或 `preview-inputs/<token>/<file>`)
  - `preview_command` 写入 `preview.json` 的新键 `"edit_images": [绝对路径…]`(普通任务为 `[]`);每个路径必须是普通文件且解析后仍在 `config.data` 之内,否则 `ValueError("预览输入图不存在")`
  - `training_preview.py`:`edit_images` 非空时两次 `pipe(...)` 调用都加 `edit_image=[Image.open(p) for p in config["edit_images"]]`
  - `_run_view` 增加 `"mode": run.spec.get("mode", "image")` 与 `"groups": [s["group"] for s in spec["samples"]]`(仅编辑训练任务,否则 `[]`)

- [ ] **Step 1: 写失败的测试**

```python
async def test_edit_preview_requires_exactly_one_input_source(client, tmp_path, monkeypatch): ...  # 都不给 / 都给 → 422
async def test_edit_preview_from_snapshot_group(client, tmp_path, monkeypatch):
    config_json = json.loads((out / "preview.json").read_text())
    assert [Path(p).name for p in config_json["edit_images"]] == [in1_file, in2_file]
async def test_edit_preview_unknown_group_is_422(client, tmp_path, monkeypatch): ...
async def test_preview_inputs_upload_and_use(client, tmp_path, monkeypatch): ...
async def test_image_preview_rejects_group(client, tmp_path, monkeypatch): ...
def test_preview_command_rejects_path_outside_data(tmp_path): ...   # spec["edit_images"] = ["../x.png"] → ValueError
```

- [ ] **Step 2: 运行确认失败** → **Step 3: 实现** → **Step 4: 通过**;`uv run pytest tests -n 8` 全量回归
- [ ] **Step 5: Commit** — `git commit -m "Compare base and LoRA on edit inputs in training preview"`

---

### Task 5: 前端——编辑数据集页

**Files:**
- Create: `frontend/src/pages/training/EditDatasetTab.tsx`, `frontend/src/pages/training/dataset/groups.ts`, `groups.test.ts`
- Modify: `frontend/src/pages/training/DatasetTab.tsx`, `api.ts`, `frontend/src/pages/TrainingStudio.css`

**Interfaces:**
- Produces(`api.ts`):`Dataset` 加 `mode: 'image' | 'edit'; slots: string[] | null`;`Group = { key: string; output: Sample | null; inputs: (Sample | null)[]; problems: string[] }`
- Produces(`groups.ts`):`slotForFolder(path: string, slots: string[]): number | null` — 导入文件夹时把一级子目录名映射到分类:`output`/`输出` → 0,`input_<n>` 或与分类名相同 → n,其余 `null`
- 外壳的 `picked` 在编辑数据集里存**组键**;`LaunchTab` 据 `dataset.mode` 决定发 `sample_ids` 还是 `group_keys`(Task 6)

- [ ] **Step 1: 写 `groups.test.ts`**

```ts
expect(slotForFolder('output', ['人物','背景'])).toBe(0)
expect(slotForFolder('input_2', ['人物','背景'])).toBe(2)
expect(slotForFolder('背景', ['人物','背景'])).toBe(2)
expect(slotForFolder('misc', ['人物'])).toBeNull()
```

- [ ] **Step 2: 运行确认失败** → **Step 3: 实现 `groups.ts`** → **Step 4: 通过**
- [ ] **Step 5: 实现界面**(布局见 spec「二 · 数据集」的示意)
  - 新建数据集处加模式单选「普通 / 编辑」;`DatasetTab` 按 `dataset.mode` 渲染普通页或 `EditDatasetTab`。
  - 顶部「添加输入分类」输入框 + 按钮(满 4 路禁用);每列头可改名、左右移动、删除(都走 `PUT /slots`)。
  - 第一列「输出与提示词」+ 每路输入一列;每列有上传与「导入文件夹」;素材缩略图下显示显示名,输出图带 `TXT` 徽标表示有描述。
  - 行按组对齐:同一组的素材在同一行;缺失的格子显示「缺少」并标红;整行 `problems` 非空时行首显示原因。
  - 选择以组为单位(全选 / 反选 / 清空 / 按间隔),复用 `selection.ts`。
  - 复用 `BatchPanel`:反推(默认指令换成「对比输入图和输出图,用一句编辑指令描述从输入到输出的变化。」,只对所选组的输出图)、描述、去重;新增「改组」:把所选素材的组键改为输入值或恢复自动。重命名 / 重排页签在编辑模式下隐藏。
  - 「训练数据集 →」:选中的可训练组键写入 `picked` 后切到发起训练;有不可训练的组被选中时先列出再确认是否只带可训练的。
- [ ] **Step 6:** `npm run build && npm test` → 通过
- [ ] **Step 7: Commit** — `git commit -m "Add edit dataset tab with input slots and grouped samples"`

---

### Task 6: 前端——发起训练与预览的编辑模式;真机验收

**Files:**
- Modify: `frontend/src/pages/training/LaunchTab.tsx`, `PreviewTab.tsx`, `RunsTab.tsx`, `api.ts`, `docs/training-studio.md`
- Create: `backend/tests/manual/verify_training_edit.md`

- [ ] **Step 1: `LaunchTab`** — 标题随模式显示「Qwen-Image-2.1 · 文生图 LoRA」或「Qwen-Image-2.1 · 编辑 LoRA」;编辑模式下右侧样本区每组一行显示「输入 1 … 输入 n → 目标」缩略图;提交体用 `group_keys`;422 且 `detail.groups` 存在时逐组列出原因。
- [ ] **Step 2: `PreviewTab`** — `run.mode === 'edit'` 时在提示词上方加「输入图」:下拉选该任务的某一组(`run.groups`),或「上传输入图」(1–4 张 → `POST /preview-inputs` 得 `token`);二者互斥;未选时「生成对比」禁用。发布文件名的占位建议加 `-edit` 后缀。
- [ ] **Step 3: `RunsTab`** — 任务行显示模式徽标「文生图 / 编辑」。
- [ ] **Step 4:** `npm run build && npm test` → 通过
- [ ] **Step 5: 文档** — `docs/training-studio.md` 加一节「编辑数据集与编辑 LoRA」:配对规则、可训练条件、预览输入图两种来源。
- [ ] **Step 6: 写 `backend/tests/manual/verify_training_edit.md`** — 真机验收清单,留空结果栏:
  1. 生产机上建 2 路编辑数据集,6 组,跑 1 轮;记录:训练器是否接受列表形式的 `edit_image`、显存峰值、耗时。
  2. 用快照里的一组做预览,底模与 LoRA 两张图都生成。
  3. 发布到 `qwen2.1/`,在目标 ComfyUI 编辑工作流里加载,记录是否生效。
  4. 验收期间确认 ComfyUI 没在渲染、推理服务正常。
- [ ] **Step 7: Commit** — `git commit -m "Launch and preview edit LoRA training from the studio"`
- [ ] **Step 8: 真机验收(合并上线后由用户在生产机执行,非 CI)** — 按 Step 6 的清单执行并把结果填回该文件。**第 1 项不通过时不要在代码里绕**:回到 spec「二 · 训练」改 metadata 写法后再改本计划 Task 3。
