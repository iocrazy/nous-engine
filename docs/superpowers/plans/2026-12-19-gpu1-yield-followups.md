# GPU 1 让位:已知限制修补 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 修掉 #871 上线后列出的已知限制,让「在跑的绝不打断」在所有 GPU 1 住户上都成立,并补齐状态显示。

**Architecture:** 不改双向让位的总体结构(`services/gpu_yield.py` + `ModelManager` 的闲着判断)。补三类东西:更准的「在忙」信号(适配器自报)、`room_for_load` 的并发与卡死兜底、状态与文字。

**Tech Stack:** Python 3.13 / FastAPI / asyncio / pytest(PostgreSQL 临时库);React + vitest。

**Spec:** `docs/superpowers/specs/2026-12-18-gpu1-yield-design.md`(本计划在它之上补漏,不改规则)。

## Global Constraints

- 规则不变:在跑的绝不打断,闲着的按最久未用依次让位;让位 = 卸载。
- 只管 `NOUS_COMFY_GPU` 那张卡、只在主进程(`coordinate_with_comfy=True`)。
- 锁顺序:模型锁 → **卡锁(新增)** → 渲染锁 `comfy_bridge._SEM` → `_global_load_lock`。渲染路径不拿卡锁;让位时模型锁只试一次。
- 测试绝不起真推理、不碰 GPU;conftest 已把 `NOUS_COMFY_GPU` 设为空,相关测试自己 monkeypatch。
- 数据面五个路由模块不改(`tests/test_data_plane_readonly.py`)。
- 新环境变量只加一个:`NOUS_GPU_YIELD_HOLD_SECONDS`(默认 300)。

## Review Focus

1. 两个 GPU 1 加载同时开始 → 第二个必须等第一个加载完再量显存,不能两个都走快路径。
2. 加载卡死 → 渲染锁在 `NOUS_GPU_YIELD_HOLD_SECONDS` 后被释放,出图恢复;加载结束时不重复释放。
3. 画布任务等超时失败后,下一次画布任务会重新尝试,不会一直报同一个错。
4. 卸载不掉显存的适配器(只断连接的)不会被当成让位对象。
5. 适配器自报在忙(Fish 计数、Strata `/slots`)时,不论最后一次使用多久以前,都不让位。

---

### Task 1: 更准的「在忙」信号与模型管理

**Files:**
- Modify: `backend/src/services/inference/tts_fish.py`、`backend/src/services/inference/local_chat.py`、`backend/src/services/inference/llm_strata.py`、`backend/src/services/inference/llm_vllm.py`、`backend/src/services/inference/base.py`
- Modify: `backend/src/services/model_manager.py`
- Modify: `backend/src/services/nodes/audio.py`、`backend/src/services/nodes/llm.py`
- Test: `backend/tests/test_model_manager_yield.py`、对应适配器测试文件

**Interfaces:**
- Produces:
  - `InferenceAdapter.unload_frees_gpu: bool`(类属性,默认 True)。只断连接、不停进程的适配器为 False:`LocalChatAdapter` / `StrataAdapter` 为 False,`ManagedStrataAdapter` 为 True;vLLM 适配器在**没有自己起子进程**(外部实例)时为 False(用实例属性/property 判断)。`_is_idle` 对 False 的模型返回 False(永不让位)。
  - `FishSpeechAdapter.active_requests()`:适配器内的在途计数,`speak()` 与 `infer()` 进入 +1、`finally` −1,返回当前值(int,不再是 None)。
  - Strata(`StrataAdapter`,ManagedStrataAdapter 继承):GET `{base_url}/slots`(超时 2s),返回 JSON 列表里 `is_processing` 为真的个数;非 200、不是列表、元素没有 `is_processing` 键、任何异常 → None。
  - `class GpuBusyError(ModelLoadError)`(放 `model_manager.py` 或 `ModelLoadError` 所在模块):「等 ComfyUI / 等别的加载超时」「腾完仍不够」都抛它。`get_loaded_adapter` 与 `get_or_load` **不把 GpuBusyError 记进 `_load_failures`**(照样抛给调用方),这样下次调用会重新尝试。
  - 画布节点:`nodes/audio.py` 与 `nodes/llm.py` 在拿到适配器后调用 `mark_adapter_in_use`,推理结束(含异常、流式结束)`release_adapter`。
  - `_unload_holding_lock`:`adapter.unload` 在线程里跑时任务被取消,`_models` 里的条目也必须移除(用 shield + finally 或等价做法),不留指向已卸载适配器的条目。
  - `_is_idle` 并发探测各模型的 `active_requests()`(`asyncio.gather`),每个仍是 2s 超时。
  - 小修:`yield_model` 读 `_waiters` 处加注释说明依赖 CPython 3.13 `asyncio.Lock` 内部且有测试兜底;`held_gb` 在线程里读 `_models` 处加注释(list 快照);vLLM 测试替换 `adapter._client` 时关闭旧/新 client;`yield_note` 的「今天」测试用固定时间,不受本地跨零点影响。

- [ ] **Step 1: 写失败测试**:
  - `test_adapters_that_only_disconnect_are_never_idle`(`unload_frees_gpu=False` 的模型闲了一小时也不在名单)。
  - `test_fish_counts_requests_in_flight`(`speak` 进行中 `active_requests()==1`,结束后 0,异常后也回到 0)。
  - `test_strata_reads_slots`(两个 slot、一个 `is_processing: true` → 1;404 → None;返回 dict → None;缺键 → None)。
  - `test_busy_errors_are_not_remembered`(`load_model` 抛 GpuBusyError → `get_loaded_adapter` 抛出,但 `_load_failures` 没记;下一次调用再走 `load_model`)。
  - `test_canvas_nodes_mark_the_model_in_use`(audio 与 llm 节点推理期间 `is_in_use(model)` 为真,结束/异常后为假)。
  - `test_cancelled_unload_does_not_leave_a_stale_entry`。
  - `test_idle_probes_run_concurrently`(两个各睡 0.5s 的 `active_requests`,`idle_models_on` 总耗时 < 0.9s)。
- [ ] **Step 2:** `cd backend && uv run pytest tests/test_model_manager_yield.py <适配器测试> -q` → 失败。
- [ ] **Step 3:** 实现。
- [ ] **Step 4:** 新测试通过;`uv run pytest tests -q -n 8` 全量;`uv run ruff check src tests`。
- [ ] **Step 5:** 提交 `Report activity from more adapters and keep busy-card failures retryable`。

### Task 2: room_for_load 的并发、卡死兜底与渲染方向

**Files:**
- Modify: `backend/src/services/gpu_yield.py`、`backend/src/services/model_manager.py`(`_load_phase`)、`backend/src/services/nodes/comfy_bridge.py`、`backend/src/api/routes/engines.py`
- Test: `backend/tests/test_gpu_yield_load.py`、`backend/tests/test_gpu_yield_render.py`

**Interfaces:**
- Consumes: Task 1 的 `GpuBusyError`。
- Produces:
  - **卡锁**:`gpu_yield` 模块级 `dict[int, asyncio.Lock]`,按卡懒创建。`room_for_load` 只要模型落在这张卡上(不论显存够不够)就先拿卡锁,持有到加载结束;等卡锁与等渲染锁共用同一截止时间。量显存在拿到卡锁之后。
  - **加载阶段**:`ModelManager._load_phase: dict[str, str]` + `load_phase(model_id) -> str | None`,取值 `"waiting_load"`(等卡锁)、`"waiting_render"`(等渲染锁或 ComfyUI 队列)、`"making_room"`(释放 / 让位)、`"loading"`(加载本身),`room_for_load` 退出时清掉。取代 `_load_waits` 的用途:`load_wait_seconds` 改为「进入当前等待阶段至今的秒数」,只在两个等待阶段有值。
  - `engines.py`:有 `load_phase` 时状态为 `loading`,`status_detail` 分别为 `等待 GPU 1 上另一个模型加载完(已等 N 秒)`、`等待 ComfyUI 渲染结束(已等 N 秒)`、`正在为它腾出 GPU 1 的显存`、`加载中`(卡号用实际值)。
  - **卡死兜底**:拿到渲染锁后起一个计时任务,`NOUS_GPU_YIELD_HOLD_SECONDS`(默认 300,≤0 表示不兜底)到点仍在加载就释放渲染锁并 `logger.warning`;`finally` 里取消计时任务,只在锁仍归自己时释放(不重复释放)。卡锁照旧持有到加载结束。
  - **等释放落定**:`free_and_settle` 之后轮询空闲显存(间隔 1s、最多 10s),直到 ≥ 需要量,或连续两次读数相差 < 0.5 GiB,再决定是否让位。
  - **WAIT ≤ 0**:表示不等。渲染锁被占或 ComfyUI 队列非空 → 立即 `GpuBusyError`;否则照常继续(不要因为 `wait_for(…, 0)` 在锁空闲时也失败)。
  - **报错措辞**:腾完仍不够、卡上没有别的引擎模型时,说「显存被 ComfyUI 或其它进程占着,引擎这边没有可让的模型」;有就照旧列出忙着的模型。都抛 GpuBusyError。
  - **渲染方向的进度**:`render_serialized` 在调用 `make_room_for_render` 前 `track({"phase": "making_room"})`;`frontend/src/utils/comfyProgress.ts` 增加该阶段的中文标签「为出图腾显存」(这一行前端改动属于本任务)。
  - `test_errors_never_fail_the_render` 的断言只按消息匹配(去掉 `or r.exc_info`)。

- [ ] **Step 1: 写失败测试**:
  - `test_two_loads_on_the_card_run_one_after_another`(两个 `room_for_load` 同时进,空闲显存只够一个:第二个在第一个退出后才量显存、并看到更少的显存;等待期间第二个的 `load_phase` 为 `waiting_load`)。
  - `test_a_hung_load_gives_the_render_lock_back`(`NOUS_GPU_YIELD_HOLD_SECONDS=0.2`,块内睡 0.5s → 0.3s 时 `_SEM.locked()` 为 False,有 warning;退出后不报错、不重复释放)。
  - `test_free_waits_for_the_reading_to_settle`(释放后读数 30→50→60 GiB,需要 55 → 不让位)。
  - `test_zero_wait_fails_only_when_busy`(WAIT=0:锁空闲 → 正常;锁被占 → GpuBusyError)。
  - `test_shortfall_without_engine_models_blames_comfyui`。
  - `test_engine_list_shows_each_phase`(四个阶段的 `status_detail`)。
  - `test_render_reports_making_room_before_yielding`。
- [ ] **Step 2:** 跑这两个测试文件 → 失败。
- [ ] **Step 3:** 实现。
- [ ] **Step 4:** 新测试 + `uv run pytest tests -q -n 8 -k "comfy or bridge or tts or yield"`,前端 `npx vitest run src/utils`;ruff。
- [ ] **Step 5:** 提交 `Serialize loads on the ComfyUI card, give the render lock back from a hung load, and show each load phase`。

### Task 3: 界面文字、文档、仪表盘测试

**Files:**
- Modify: `frontend/src/components/playground/TtsPlayground.tsx` + `.test.tsx`
- Modify: `CLAUDE.md`、`docs/comfy-bridge-notes.md`、`docs/tts-all-in-one.md`、`docs/wemm-video.md`、`docs/strata.md`
- Modify: `backend/tests/test_api_dashboard.py`(或它测的端点,见 Step 3)

- [ ] **Step 1: 写失败测试**(Playground):`status_detail` 为 `Starting...` / `Loading model...` / `Applying launch parameters...` 时显示 `启动中…` / `加载中…` / `正在应用启动参数…`;加载在等待阶段(detail 以「等待」开头)时只显示这条 detail,不再同时显示「ComfyUI 正在出图,现在加载会等它渲染完再开始。」。
- [ ] **Step 2:** `cd frontend && npx vitest run src/components/playground` → 失败;实现;通过;`npx tsc -b`、`npx eslint src`。
- [ ] **Step 3: 仪表盘**:`test_api_dashboard.py` 在 UTC 零点到本地零点之间失败(种子按 UTC「今天」,端点的「今天」与之不一致)。读端点实现,确认它的「今天」口径;**让测试用与端点同一口径**造数据(端点的口径是产品行为,不改)。在 master 上复现的现象写进提交说明。
- [ ] **Step 4: 文档**:`CLAUDE.md` 的 GPU 1 双向让位条目补上:卡锁(同卡加载排队)、`NOUS_GPU_YIELD_HOLD_SECONDS`、Fish 与 Strata 自报在忙、只断连接的适配器不让位、画布节点标记使用中、等超时不粘住;删掉不再成立的「报告不了的要静默 10 分钟」中关于 Fish / Strata 的说法(其它报告不了的仍适用)。`docs/strata.md` 补一句 `/slots` 用来判忙。其余文档只改与此矛盾的句子。
- [ ] **Step 5:** 全量前端 + 后端测试一次;提交 `Show load phases in Chinese, document the follow-ups, and make the dashboard test timezone-proof`。

### 上线后真机验证(执行者做)

先确认 `running_render` 为空。① 同时触发 WeMM-Video 唤醒与引擎 Drama 3 加载 → 两个都成功,Drama 3 的 `status_detail` 出现「等待 GPU 1 上另一个模型加载完」;② 两者都在、Drama 3 刚经 `nous-tts-all-in-one` 用过 → 出图时 WeMM-Video(闲 1 分钟)让位而 Drama 3 不让(Fish 自报 0 在途但最近使用不足 60 秒);③ 出图期间任务进度出现「为出图腾显存」;④ 收尾:卸载验证时加载的模型。
