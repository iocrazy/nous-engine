# 训练工坊二期 · PR 1 数据集工坊 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 管理员能在训练工坊里批量整理一个数据集:文件夹、改名、移动、删除、重排、去重、并发反推、批量改描述、导入文件夹、导出 ZIP。

**Architecture:** 素材从 `training_datasets.samples` JSON 列迁到 `training_samples` 表;纯逻辑放 `services/training_datasets.py`,数据集路由从 `routes/training.py` 搬到 `routes/training_datasets.py`。前端把 557 行的 `TrainingStudio.tsx` 按页签拆开,数据集页重做。训练命令、队列、预览、发布不动。

**Tech Stack:** FastAPI + SQLAlchemy async + Alembic + PostgreSQL;Pillow(已有依赖,dHash 不加新包);React + TanStack Query + vitest。

**Spec:** `docs/superpowers/specs/2026-12-17-training-studio-dataset-and-training-design.md`(「一、数据集工坊」)。后续:`2026-12-17-training-2-edit-dataset.md`、`2026-12-17-training-3-params-auto-samples.md`。

## Global Constraints

- 所有路由在 `/api/v1/training/*`,router 带 `dependencies=[Depends(require_admin)]`;不新增无鉴权路由。
- 单个数据集上限 2000 份素材、单张 24 MiB(沿用 `MAX_IMAGE_BYTES`)。
- 磁盘文件名永远是 `<素材 ID>.<扩展名>`;改名只改显示名。
- `run.spec.samples` 快照的形状不变:每项至少含 `id`、`file`、`name`、`caption`。历史快照不迁移。
- 删除素材:磁盘文件只在没有任何 `training_runs` 快照引用它时才删。
- `GET /datasets/{id}` 的 `samples` 每项字段只加不改。
- **生产不跑 Alembic**:启动时 `_connect_and_init_db`(`src/api/main.py`)只做 `create_all` + 幂等微迁移。新表靠 `create_all` 建;旧 JSON 数据靠启动时的幂等函数搬(Task 1)。Alembic 迁移只为保持仓库内 schema 记录一致,只建表、不搬数据、不删列。
- `training_datasets.samples` 列**保留不删**(模型里改名为 `legacy_samples`,仍映射到 `samples` 列),搬完后写成 `[]`。
- 新增的 model 类都写在已有的 `src/models/training.py`(conftest 与 `alembic/env.py` 已 import 该模块,不需要再加)。
- 测试只用 PostgreSQL 临时库,`uv run pytest tests/test_training_studio.py tests/test_training_datasets.py -n 4`;不得真起训练进程。
- 前端构建用 `cd frontend && npm run build`(`tsc -b`,不能用裸 `npx tsc`);测试 `npm test`。
- 提交信息末尾加 `Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>`。

## Review Focus

1. 从图库加入的素材显示名全是 `gallery-image` → 迁移与上传都必须自动加 `-2`、`-3` 后缀,不能因唯一约束失败。(Task 1、2 有测试)
2. 删除一份正被排队/运行中任务快照引用的素材 → 行删掉、文件保留,任务照常跑完。(Task 3)
3. 改名前缀或文件夹名含 `/`、`\`、`..`、前导 `.` → 422;否则导出 ZIP 会写出目录之外。(Task 2、3)
4. 磁盘上文件已丢失的历史素材 → 指纹计算、查找相似、导出都跳过它并继续,不 500。(Task 4)
5. 重排时列表已过期(期间有人加/删了素材)→ 整批 409,不做部分重排。(Task 3)

## File Structure

| 文件 | 职责 |
| --- | --- |
| `backend/src/models/training.py`(改) | 新增 `TrainingFolder`、`TrainingSample`;`TrainingDataset.samples` 改名 `legacy_samples`(列名不变) |
| `backend/alembic/versions/20261217_<rev>_training_samples_table.py`(建) | 只建两张表(`if_not_exists=True`) |
| `backend/src/services/training_datasets.py`(建) | 纯逻辑:视图、唯一名、改名、描述编辑、dHash、相似分组、指纹、被引用文件、导出 |
| `backend/src/api/routes/training_datasets.py`(建) | 全部 `/datasets*` 与 `/caption-model` 路由(旧的搬来 + 新的) |
| `backend/src/api/routes/training.py`(改) | 只留 preflight / 下载 / runs;`create_run` 改读表 |
| `backend/src/api/main.py`(改) | `include_router(training_datasets.router)`;`_connect_and_init_db()` 之后调 `migrate_legacy_samples()` |
| `backend/tests/test_training_datasets.py`(建) | 本 PR 的后端测试 |
| `frontend/src/pages/training/api.ts`(建) | `ROOT`、`request`、全部类型 |
| `frontend/src/pages/training/{ModelsTab,LaunchTab,RunsTab,PreviewTab}.tsx`(建) | 从 `TrainingStudio.tsx` 原样搬出 |
| `frontend/src/pages/training/DatasetTab.tsx` + `dataset/{selection.ts,pool.ts,SelectionBar.tsx,BatchPanel.tsx,FolderList.tsx}`(建) | 新数据集页 |
| `frontend/src/pages/TrainingStudio.tsx`(改) | 只剩外壳与跨页状态(`tab`、`datasetId`、`picked`、`jobId`) |

---

### Task 1: 素材表与迁移

**Files:**
- Modify: `backend/src/models/training.py`
- Create: `backend/alembic/versions/20261217_<rev>_training_samples_table.py`(`down_revision = "3086dd44af5b"`)
- Create: `backend/src/services/training_datasets.py`
- Create: `backend/src/api/routes/training_datasets.py`
- Modify: `backend/src/api/routes/training.py`, `backend/src/api/main.py`
- Test: `backend/tests/test_training_datasets.py`;已有 `backend/tests/test_training_studio.py` 必须继续通过(其中对 `training.call_vllm` 等的 monkeypatch 改指向新模块)

**Interfaces:**
- Produces(模型):
  - `TrainingFolder(id: str32 PK, dataset_id FK index, name: String(120), position: int)`,`UniqueConstraint(dataset_id, name)`
  - `TrainingSample(id: str32 PK, dataset_id FK index, folder_id FK nullable ondelete SET NULL, position: int, name: String(255), stem: String(255), file: String(64), caption: Text default "", origin: String(16), type: String(32), width: int, height: int, size: int|None, sha256: String(64)|None, dhash: String(16)|None, caption_model: Text|None, caption_instruction: Text|None, caption_error: Text|None, created_at)`,`UniqueConstraint(dataset_id, stem)`
- Produces(`services/training_datasets.py`):
  - `sample_view(row: TrainingSample) -> dict` — 键:`id, file, name, caption, origin, type, width, height, folder_id, position, size, caption_error`
  - `unique_name(taken_stems: set[str], name: str) -> str` — 冲突时在扩展名前加 `-2`、`-3`…
  - `async def load_samples(session, dataset_id: str, *, lock: bool = False) -> list[TrainingSample]` — 按 `position` 升序;`lock=True` 时 `FOR UPDATE`
  - `expand_samples(dataset_id: str, created_at: datetime, samples: list[dict]) -> list[dict]` — 纯函数,旧 JSON → 新表的行字典
  - `async def migrate_legacy_samples() -> int` — 对每个 `legacy_samples` 非空的数据集:`FOR UPDATE` 锁行 → 已存在的素材 ID 跳过 → 插入其余 → `legacy_samples = []`;一个数据集一个事务;返回搬运的素材数。可重复调用

- [ ] **Step 1: 写失败的测试**

```python
def test_unique_name_suffixes():
    assert ds.unique_name(set(), "a.jpg") == "a.jpg"
    assert ds.unique_name({"gallery-image"}, "gallery-image") == "gallery-image-2"
    assert ds.unique_name({"a", "a-2"}, "a.jpg") == "a-3.jpg"

def test_migration_expands_json_in_order():
    rows = ds.expand_samples("d" * 32, NOW, [
        {"id": "1" * 32, "file": "1.png", "name": "gallery-image", "caption": "x",
         "origin": "gallery", "type": "image/png", "width": 64, "height": 64},
        {"id": "2" * 32, "file": "2.png", "name": "gallery-image", "caption": "",
         "origin": "gallery", "type": "image/png", "width": 64, "height": 64,
         "caption_model": "m", "caption_instruction": "i"},
    ])
    assert [r["position"] for r in rows] == [0, 1]
    assert [r["name"] for r in rows] == ["gallery-image", "gallery-image-2"]
    assert rows[1]["caption_model"] == "m" and rows[0]["sha256"] is None

async def test_migrate_legacy_samples_is_idempotent(client):
    # 直接往库里写一个 legacy_samples 有 2 项的 TrainingDataset
    assert await ds.migrate_legacy_samples() == 2
    assert await ds.migrate_legacy_samples() == 0
    # GET /datasets/{id} 的 samples 顺序与 legacy 顺序一致,且 legacy_samples == []

async def test_get_dataset_shape_is_backward_compatible(client, tmp_path, monkeypatch):
    # 上传两张 → GET /datasets/{id}
    assert [s["name"] for s in body["samples"]] == ["a.png", "b.png"]
    assert {"id","file","name","caption","origin","type","width","height"} <= body["samples"][0].keys()
    assert body["folders"] == []
```

- [ ] **Step 2: 运行,确认失败**
  Run: `cd backend && uv run pytest tests/test_training_datasets.py -n 4` → FAIL(模块不存在)

- [ ] **Step 3: 实现模型与 `unique_name` / `sample_view` / `load_samples`**

- [ ] **Step 4: 实现 `expand_samples`、`migrate_legacy_samples`,并接到启动流程**
  `src/api/main.py` 里 `await _connect_and_init_db()` 的下一行调用 `migrate_legacy_samples()`,包在 `try/except Exception` 里:失败 `logger.exception` 后**继续抛出**(素材不可见比起不来更糟,宁可启动失败被 deploy 的健康检查拦下)。
  Alembic 迁移:`upgrade` 用 `op.create_table(..., if_not_exists=True)` 建两张表及索引 / 唯一约束;`downgrade` 删两张表。

- [ ] **Step 5: 搬路由并改读表**
  把 `Named`、`Caption`、`CaptionRequest`、`_dataset`、`_inspect_image`、`_caption_data_uri` 与全部 `/datasets*`、`/caption-model` 处理函数搬到 `routes/training_datasets.py`(`router = APIRouter(prefix="/api/v1/training", dependencies=[Depends(require_admin)])`)。`_sample` 改为按 `(dataset_id, sample_id)` 查行,404 文案不变。`list_datasets` 的 `count` 用 `GROUP BY` 计数。`get_dataset` 返回 `{id, name, samples: [sample_view…], folders: [{id, name, count}]}`。上传时 `position = 当前最大 + 1`,`name = unique_name(...)`。
  `training.py::create_run` 改为 `load_samples` 后按 `body.sample_ids` 顺序取 `sample_view`。

- [ ] **Step 6: 运行**
  Run: `uv run pytest tests/test_training_studio.py tests/test_training_datasets.py -n 4` → 全部 PASS

- [ ] **Step 7: Commit** — `git commit -m "Move training samples into their own table"`

---

### Task 2: 文件夹、上传去重、指纹

**Files:**
- Modify: `backend/src/services/training_datasets.py`, `backend/src/api/routes/training_datasets.py`
- Test: `backend/tests/test_training_datasets.py`

**Interfaces:**
- Produces(服务):
  - `SAFE_LABEL = re.compile(r"^(?!\.)[^/\\\x00-\x1f]{1,120}$")`;`check_label(value: str) -> str`(strip 后不匹配或含 `..` → `ValueError`)
  - `dhash(path: Path) -> str` — 16 位十六进制
  - `fingerprint(path: Path) -> tuple[int, str, str] | None` — `(size, sha256, dhash)`;文件缺失或无法解码 → `None`
  - `async def ensure_fingerprints(session, dataset_id: str, root: Path) -> None` — 给 `sha256 IS NULL` 的行补 `size/sha256/dhash`,在线程里算,缺文件的跳过
- Produces(路由):
  - `POST /datasets/{id}/folders` body `{name}` → 201 `{id, name, count: 0}`;重名 409;非法名 422
  - `PATCH /datasets/{id}/folders/{fid}` body `{name}`;`DELETE …/{fid}` → 204(素材 `folder_id` 置空)
  - 上传新增表单字段 `folder_id`(可空,须属于该数据集否则 404);内容与已有素材 SHA-256 相同 → 409,`detail = {"message": "与已有素材「<name>」内容相同", "duplicate_of": "<sample_id>"}`;成功时写入 `size/sha256/dhash`

**dHash 算法(固定,前后端与后续 PR 都依赖这个值):**

```python
def dhash(path: Path) -> str:
    with Image.open(path) as image:
        pixels = list(ImageOps.exif_transpose(image).convert("L").resize((9, 8), Image.Resampling.LANCZOS).getdata())
    bits = 0
    for row in range(8):
        for col in range(8):
            bits = (bits << 1) | (pixels[row * 9 + col] > pixels[row * 9 + col + 1])
    return f"{bits:016x}"
```

- [ ] **Step 1: 写失败的测试**

```python
async def test_folder_crud_and_delete_keeps_samples(client): ...
    # 建 16_9 → 上传时带 folder_id → 删文件夹 → 素材仍在且 folder_id is None
async def test_folder_name_rejects_path_parts(client):
    for bad in ("a/b", "..", ".hidden", "a\\b", " "):
        assert (await client.post(f"{base}/folders", json={"name": bad})).status_code == 422
async def test_upload_rejects_identical_content(client):
    first = await upload(png()); second = await upload(png())
    assert second.status_code == 409
    assert second.json()["detail"]["duplicate_of"] == first.json()["id"]
async def test_upload_same_filename_gets_suffix(client):   # 内容不同、文件名相同
    assert names == ["gallery-image", "gallery-image-2"]
def test_fingerprint_missing_file_returns_none(tmp_path):
    assert ds.fingerprint(tmp_path / "gone.png") is None
```

- [ ] **Step 2: 运行确认失败** → **Step 3: 实现** → **Step 4: 运行通过**
  上传查重前先 `ensure_fingerprints`(一期遗留素材没有指纹)。
- [ ] **Step 5: Commit** — `git commit -m "Add dataset folders and duplicate detection on upload"`

---

### Task 3: 批量操作接口

**Files:**
- Modify: `backend/src/services/training_datasets.py`, `backend/src/api/routes/training_datasets.py`
- Test: `backend/tests/test_training_datasets.py`

**Interfaces:**
- Produces(服务):
  - `rename_names(old_names: list[str], prefix: str, start: int, digits: int) -> list[str]` — 第 i 项 → `f"{prefix}{start + i:0{digits}d}{原扩展名}"`
  - `edit_caption(caption: str, *, prefix: str = "", suffix: str = "", find: str = "", replace: str = "") -> str` — 顺序:先查找替换,再加前缀、后缀;已以该前缀开头 / 该后缀结尾则不重复加;前后缀原样拼接(分隔符由用户自己写)
  - `async def referenced_files(session, dataset_id: str) -> set[str]` — 该数据集所有 run 的 `spec["samples"][*]["file"]`
- Produces(路由):`POST /datasets/{id}/samples/batch`,body 按 `action` 区分(pydantic discriminated union),`sample_ids: list[str]`(1–2000,去重,须全部属于该数据集,否则 422),返回 `{"affected": int}`。整个处理在一个事务里,`load_samples(lock=True)`:

| action | 其他字段 | 规则 |
| --- | --- | --- |
| `rename` | `prefix: str`(过 `check_label`,≤100)、`start: int ≥ 0 = 1`、`digits: int 1–6 = 1` | 按 `sample_ids` 顺序编号;新 stem 与**未选中**素材冲突 → 409,`detail = {"message": …, "conflicts": [name…]}`,不改任何一行 |
| `move` | `folder_id: str \| None` | 文件夹不属于该数据集 → 404 |
| `delete` | — | 删行;文件不在 `referenced_files` 里才 `unlink(missing_ok=True)` |
| `reorder` | — | `sample_ids` 必须恰好是该数据集全部素材的一个排列,否则 409「素材列表已变化,请刷新后重试」;`position = 下标` |
| `caption_edit` | `prefix, suffix, find, replace`(各 ≤ 500,至少一个非空;`replace` 非空时 `find` 必须非空) | 任一结果超过 8000 字 → 422,不改任何一行;同时清空这些素材的 `caption_error` |

- [ ] **Step 1: 写失败的测试**

```python
def test_rename_names():
    assert ds.rename_names(["x.jpg", "y.PNG"], "摄影_", 9, 3) == ["摄影_009.jpg", "摄影_010.PNG"]
def test_edit_caption_is_idempotent_for_prefix():
    assert ds.edit_caption("a cat", prefix="ohwx, ") == "ohwx, a cat"
    assert ds.edit_caption("ohwx, a cat", prefix="ohwx, ") == "ohwx, a cat"
    assert ds.edit_caption("a cat", find="cat", replace="dog", suffix=".") == "a dog."
async def test_rename_conflict_changes_nothing(client): ...        # 409 且 GET 后名字全没变
async def test_rename_within_selection_can_swap_names(client): ... # 选中的两张互换编号不算冲突
async def test_delete_keeps_file_referenced_by_run(client, tmp_path, monkeypatch):
    # 提交训练(setup_trainer)→ batch delete → 行没了、文件还在;
    # 再 POST /runs/{id}/retry → 202,且新 run 的 spec.samples 与原来相同
async def test_delete_unreferenced_removes_file(client, tmp_path, monkeypatch): ...
async def test_reorder_requires_full_permutation(client): ...      # 少一个 id → 409,顺序不变
async def test_caption_edit_too_long_rejects_whole_batch(client): ...
async def test_batch_rejects_foreign_sample_id(client): ...        # 422
```

- [ ] **Step 2: 运行确认失败** → **Step 3: 实现** → **Step 4: 运行通过**
  改名时为避开 `(dataset_id, stem)` 唯一约束的中间态,先把选中行的 stem 改成临时值(`f"~tmp~{id}"`,`flush`)再写最终值,同一事务。
- [ ] **Step 5: Commit** — `git commit -m "Add batch rename, move, delete, reorder and caption edit for datasets"`

---

### Task 4: 查找相似、导出、反推失败记录

**Files:**
- Modify: `backend/src/services/training_datasets.py`, `backend/src/api/routes/training_datasets.py`
- Test: `backend/tests/test_training_datasets.py`

**Interfaces:**
- Produces(服务):
  - `SIMILAR_DISTANCE = 6`
  - `similar_groups(hashes: dict[str, str], threshold: int = SIMILAR_DISTANCE) -> list[list[str]]` — 汉明距离 ≤ 阈值的连通分量,只返回大小 ≥ 2 的组;组内与组间都按输入顺序
  - `write_export(target: Path, root: Path, samples: list[TrainingSample], folders: dict[str, str]) -> int` — `ZIP_STORED`;路径 `<文件夹名>/<显示名>`(无文件夹在根);描述非空时同目录写 `<stem>.txt`(UTF-8);磁盘缺文件的跳过;返回写入的图片数
- Produces(路由):
  - `GET /datasets/{id}/duplicates` → `{"groups": [[sample_id, …], …]}`(先 `ensure_fingerprints`)
  - `GET /datasets/{id}/export` → `FileResponse`(`application/zip`,文件名 `<数据集名>.zip`);临时文件写在 `settings().data / "tmp"`,用 `BackgroundTask` 删除
  - 反推接口:调用失败时把 `caption_error` 写成 `"视觉标注失败"` / `"视觉模型未返回有效描述"` 并提交,再抛原来的 502;成功时清空 `caption_error`;素材在反推期间被删 → 404,不重建行

- [ ] **Step 1: 写失败的测试**

```python
def test_similar_groups():
    assert ds.similar_groups({"a": "0"*16, "b": "0"*15 + "3", "c": "f"*16}) == [["a", "b"]]
    assert ds.similar_groups({"a": "0"*16, "c": "f"*16}) == []
async def test_export_layout(client, tmp_path, monkeypatch):
    names = zipfile.ZipFile(io.BytesIO(resp.content)).namelist()
    assert sorted(names) == ["16_9/a.png", "16_9/a.txt", "b.png"]   # b 无描述、无文件夹
async def test_export_skips_missing_file(client, tmp_path, monkeypatch): ...   # 200,不含缺失项
async def test_duplicates_skips_missing_file(client, tmp_path, monkeypatch): ... # 200
async def test_caption_failure_is_recorded_and_cleared(client, monkeypatch):
    # call_vllm 抛 httpx.HTTPError → 502,GET 后 caption_error == "视觉标注失败"
    # 再成功一次 → caption_error is None
async def test_caption_after_delete_returns_404(client, monkeypatch): ...
```

- [ ] **Step 2: 运行确认失败** → **Step 3: 实现** → **Step 4: 运行通过**
- [ ] **Step 5: 全量后端回归** — `uv run pytest tests -n 8` → PASS
- [ ] **Step 6: Commit** — `git commit -m "Add similar-image search, dataset export and caption failure records"`

---

### Task 5: 前端按页签拆分(不改行为)

**Files:**
- Create: `frontend/src/pages/training/api.ts`, `ModelsTab.tsx`, `LaunchTab.tsx`, `RunsTab.tsx`, `PreviewTab.tsx`, `DatasetTab.tsx`
- Modify: `frontend/src/pages/TrainingStudio.tsx`

**Interfaces:**
- Produces(`api.ts`):`ROOT`、`request<T>(path, method, body?)`、类型 `Dataset`、`Sample`(加 `folder_id: string | null; position: number; size: number | null; caption_error: string | null`)、`Folder = { id: string; name: string; count: number }`、`Run`、`RunDetail`、`Download`、`Environment`。
- 外壳保留并下传的跨页状态:`tab/setTab`、`datasetId/setDatasetId`、`picked/setPicked`、`jobId/setJobId`、`status/setStatus`。每个页签自己持有自己的 query 和表单状态。

- [ ] **Step 1:** 原样搬代码,JSX 与文案不变。
- [ ] **Step 2:** `cd frontend && npm run build && npm test` → 通过;`TrainingStudio.tsx` 不超过 120 行。
- [ ] **Step 3: Commit** — `git commit -m "Split training studio page into per-tab components"`

---

### Task 6: 数据集页——文件夹、选择、排序、视图

**Files:**
- Create: `frontend/src/pages/training/dataset/selection.ts`, `selection.test.ts`, `SelectionBar.tsx`, `FolderList.tsx`
- Modify: `frontend/src/pages/training/DatasetTab.tsx`, `frontend/src/pages/TrainingStudio.css`

**Interfaces:**
- Produces(`selection.ts`):
  - `type SortMode = 'manual' | 'name' | 'imported'`
  - `naturalCompare(a: string, b: string): number`
  - `sortSamples(samples: Sample[], mode: SortMode): Sample[]` — `manual`/`imported` 都按 `position`(`imported` 是只读含义,`manual` 允许固化)
  - `selectInterval(ids: string[], start: number, step: number): string[]` — `start` 从 1 计,`step ≥ 1`
  - `invertSelection(ids: string[], picked: string[]): string[]`

- [ ] **Step 1: 写失败的测试**

```ts
expect(['10.jpg','2.jpg','1.jpg'].sort(naturalCompare)).toEqual(['1.jpg','2.jpg','10.jpg'])
expect(selectInterval(['a','b','c','d','e'], 1, 2)).toEqual(['a','c','e'])
expect(selectInterval(['a','b','c','d','e'], 2, 2)).toEqual(['b','d'])
expect(selectInterval(['a','b'], 5, 1)).toEqual([])
expect(invertSelection(['a','b','c'], ['b'])).toEqual(['a','c'])
```

- [ ] **Step 2: 运行确认失败** → **Step 3: 实现 `selection.ts`** → **Step 4: 通过**
- [ ] **Step 5: 实现界面**(布局见 spec「一 · 页面」的示意)
  - 左栏 `FolderList`:「全部素材 N」+ 各文件夹及数量 + 新建 / 改名 / 删除(删除走 `confirmDialog`)。
  - 筛选:搜索、`全部 | 有描述 | 无描述 | 反推失败`、排序下拉(名称 / 导入时间 / 手动)。
  - `SelectionBar`:全选、反选、清空、起始 / 间隔输入 + 「按间隔选择」、已选数量。全部作用于当前筛选结果;切换文件夹或筛选不清空已选。
  - 网格 / 列表切换;列表列:缩略图、显示名、描述状态(已标注 / 待标注 / 反推失败)、大小、尺寸。
  - 顶部「训练所选素材 →」:`setPicked` 保持当前显示顺序后 `setTab('发起训练')`。
- [ ] **Step 6:** `npm run build && npm test` → 通过
- [ ] **Step 7: Commit** — `git commit -m "Rebuild dataset tab with folders, selection tools and sorting"`

---

### Task 7: 数据集页——批量操作、并发反推、导入导出

**Files:**
- Create: `frontend/src/pages/training/dataset/pool.ts`, `pool.test.ts`, `BatchPanel.tsx`
- Modify: `frontend/src/pages/training/DatasetTab.tsx`, `docs/training-studio.md`

**Interfaces:**
- Produces(`pool.ts`):`runPool<T>(items: T[], limit: number, worker: (item: T) => Promise<void>, signal?: AbortSignal): Promise<void>` — 同时最多 `limit` 个;单项抛错不中断其余;`signal` 中止后不再取新项。

- [ ] **Step 1: 写失败的测试**

```ts
it('never exceeds the limit', async () => { /* 20 项、limit 3,记录并发峰值 */ expect(peak).toBe(3) })
it('continues after a failing item', async () => { expect(done).toEqual([1, 3]) })
it('stops taking new items after abort', async () => { expect(started).toBeLessThan(items.length) })
```

- [ ] **Step 2: 运行确认失败** → **Step 3: 实现 `pool.ts`** → **Step 4: 通过**
- [ ] **Step 5: 实现 `BatchPanel`**(六个页签,全部对「已选素材」生效,未选时按钮禁用并显示「先选择素材」)

| 页签 | 内容 |
| --- | --- |
| 重命名 | 前缀、起始序号、位数;下方预览前 3 个新名字;提交 `action: rename`,409 时列出冲突名 |
| 整理 | 移入文件夹(下拉含「移出文件夹」);删除所选(确认框写明数量,并注明「已用于训练的素材文件会保留给历史任务」) |
| AI 反推 | 描述指令、覆盖已有描述、并发数 1–8(默认 1);用 `runPool` 调逐张接口;进度「已标注 a · 跳过 b · 失败 c / n」;「停止」按钮;「仅重试失败项」= 选中 `caption_error` 非空的素材后再跑 |
| 描述 | 前缀(提示「可填触发词」)、后缀、查找、替换;提交前显示「将修改 n 份素材」 |
| 重排 | 「把当前排序写成手动顺序」→ `action: reorder`,发送当前排序下**全部**素材 id;409 时提示刷新 |
| 去重 | 「查找相似」→ `GET /duplicates`;每组并排显示,默认勾选除第一张外的其余;「删除所勾选」走 `action: delete` |

- [ ] **Step 6: 导入文件夹与导出**
  - 「导入文件夹」:`<input type="file" webkitdirectory multiple>`;复选框「把一级子目录作为文件夹」——勾选时按 `webkitRelativePath` 的第二段取名,缺的先 `POST /folders` 再带 `folder_id` 上传;TXT 配对逻辑沿用现有 `upload`,配对键改为「目录 + stem」。409 重复项计入结果摘要「跳过 n 张重复」。
  - 「导出数据集」:`<a href={ROOT + '/datasets/' + id + '/export'} download>`。
- [ ] **Step 7: 更新 `docs/training-studio.md`**:在首段后加一节「数据集整理」,逐条列出上表六项与导入 / 导出。
- [ ] **Step 8:** `npm run build && npm test` → 通过;本地 `backend/scripts/dev-serve.sh` + `npm run dev`,在 `/training` 手动走一遍:建文件夹 → 导入含子目录与 TXT 的文件夹 → 间隔选择 → 改名 → 加触发词 → 重排 → 查找相似 → 导出并解压核对。
- [ ] **Step 9: Commit** — `git commit -m "Add batch operations, concurrent captioning, folder import and export to dataset tab"`

---

## 上线后

合并后自动上线,后端重启时 `create_all` 建新表、`migrate_legacy_samples` 搬数据。上线后先看 `journalctl -u nous-engine-backend` 里搬运条数的日志,再在生产 `/training` 确认:一期已有数据集的素材数量与顺序不变;挑一个已完成的旧任务点「使用原快照重试」能正常入队(随后可取消)。
