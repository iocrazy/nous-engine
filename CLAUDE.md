# nous-engine — Claude / AI agent notes

Single-admin inference infra (推理算力层). Repo/product renamed **nous-center →
nous-engine** (裸 `nous-` 前缀在**仓库/单元命名**上让给上层平台;对外**服务名**反而强制
`nous-` 开头,见「API endpoint vs UI route」下的服务名规则;systemd 单元全套 `nous-engine-*`,CLI
`enginectl`). Production deploy = `backend serve frontend/dist` on `:8000`, reachable on
this host / LAN / Tailscale (tailnet 名 `heygo-ubuntu`;地址见 `infra/network.env`), **and
since 2026-12-16 from the internet at `https://engine.iocrazy.com` (the user's decision)**.
That entrance is the Caddy that already serves nous-app on the same host (L2TP 专线 → MikroTik
443 → Caddy → `127.0.0.1:8000`); its config lives outside this repo and is described in
nous-app `docs/runbook/network-topology.md`. It replaces the 2026-09-06 rule "不要再给
nous-engine 加任何对外暴露的入口". What follows from it:
- **Everything not behind a credential is public.** `/api/*` needs the admin session
  (password + TOTP), `/v1/*` an API key, `/health` shows only `status` to anonymous callers.
  A new route outside those prefixes is readable by anyone: gate it or keep it free of detail.
- **Caddy is a loopback peer.** Code that treats "peer is 127.0.0.1" as "local and trusted"
  is wrong for requests that carry a forwarding header; use
  `admin_session.request_is_local_direct`. Caddy strips client-sent `CF-Connecting-IP`
  (the login throttle reads it) and hides `/docs`, `/redoc`, `/openapi.json`.
- The Cloudflare tunnel (`api.iocrazy.com`, `nous-engine-cloudflared`) stays retired; do not
  add a second entrance (tunnel / port mapping) next to Caddy. nous-app still calls the
  engine over the internal network only.

vite dev (`:9999`) is **local-only** for frontend hot reload.

## API endpoint vs UI route — DON'T MIX

| Need to hit | Use |
|---|---|
| Backend API | `/api/v1/keys`, `/api/v1/engines`, `/api/v1/services`, `/api/v1/workflows`... |
| UI route (browser address bar) | `/api-keys`, `/services`, `/gallery`, `/models`... |

The UI route `/api-keys` is the React Router path users see; the backend endpoint is
`/api/v1/keys` with no `api-` prefix. Calling `/api/v1/api-keys` returns 404.

**服务名(= 对外 model 路由键)必须以 `nous-` 开头**(2026-09-27 用户决定,让调用方精确定位本引擎的模型;
真改名、不兼容旧名)。唯一实现:后端 `services/workflow_snapshot.py` 的 `NAME_RE`、前端
`api/services.ts` 的 `NAME_RE`(两处逐字一致),只校验写路径(新建/发布/导入/改名)。服务名不写死在代码里,
但 ComfyUI Prompt-Assistant 配置与工作流里烤了模型名,改名要同步那边。

## Operational

- **自动上线(2026-09-27 起主路径)**:PR 合进 master → CI(`ci.yml`)在 master 上跑绿 →
  `.github/workflows/deploy.yml` 在**生产机本机的 self-hosted runner**(label `nous-engine-prod`,
  服务 `actions.runner.iocrazy-nous-engine.*`,目录 `/media/heygo/program/apps/nous-engine/runner`)
  上跑闸门 `infra/autodeploy-guard.sh`(开关关着 / ComfyUI 渲染进行中 → job 标红、不上线)→
  `deploy.sh` → 校验生产 HEAD 含该提交。被闸门拒过之后 `gh workflow run deploy.yml` 重试;
  `enginectl autodeploy off|on` 是开关。仓库是 **public**:安全靠两道闸 —— GitHub fork PR 审批
  `all_external_contributors`(软)+ runner 本机 job-started hook `infra/runner/job-started-guard.sh`
  (硬,装在仓库之外,只放行 `deploy.yml@refs/heads/master` + `workflow_run`/`workflow_dispatch`)。
  **绝不给本仓库加任何 `runs-on: [self-hosted, …]` 且吃 `pull_request` 的 workflow**;要加别的
  self-hosted workflow,先把它写进 runner `.env` 的 `RUNNER_GUARD_ALLOWED_WORKFLOWS`,否则 hook 会拒。
  重启用的 sudo 只放行一条命令(`/etc/sudoers.d/nous-engine-deploy`)。装机/重装:
  `infra/runner/install-prod-runner.sh`。
- **手动兜底**:Mac 上 `./infra/ship.sh <PR号>`(经 Tailscale ssh 到生产机跑同一套闸门 + deploy.sh),
  或生产机上直接 `./infra/deploy.sh`。
- **Python 3.13.14**(`.python-version`,2026-09-09 起;CI/生产/开发机统一)。生产 `.venv` 只装
  `--extra inference`(出图走 ComfyUI 桥,仓库已无 diffusers 依赖)。
  vLLM 和 Basalt 的版本环境位于 `NOUS_RUNTIME_ROOT`。部署脚本在重启前校验 vLLM 当前版本。
  **uv 的 venv 目录绝不能 `mv` 改名**:`bin/*` 入口脚本是绝对路径 shebang,改名后 `bin/uvicorn`
  ENOENT、unit 起不来(2026-09-09 生产停 4.5 分钟)。要换 venv 就在最终路径 `rm -rf .venv &&
  uv sync --extra inference`(轮子全在缓存,秒级);deploy.sh 重启前会跑 `uv run uvicorn
  --version` 兜住这类坏入口。旧 3.12 环境留在 `backend/.venv-312`,只有换回 `.venv` 名才能用。
- Backend: systemd services. `sudo ./infra/systemd/install.sh`,
  then `journalctl -u nous-engine-backend -f` for logs. Don't `nohup ... & disown`.
  一键管控 `enginectl status|up|down|restart|logs`(装到 `/usr/local/bin/enginectl`)。
- Admin secrets: `./infra/security/gen-admin-secrets.sh > /tmp/secrets && cat /tmp/secrets`
  then paste into `backend/.env`. Three values: `ADMIN_PASSWORD` (browser cookie login),
  `ADMIN_SESSION_SECRET` (HMAC key), `ADMIN_TOKEN` (CLI bearer).
- Production frontend changes need `cd frontend && npm run build` after merge —
  backend serves `frontend/dist/`, not the source.
  `npm run build` 实际是 `prebuild`(跑 `wasm:build`,需要 `wasm-pack`)+
  `tsc -b && vite build` —— worktree 里没装 `wasm-pack` 会卡在 prebuild;
  `tsc -b`(project references 构建)不能拿裸 `npx tsc` 替代,后者不认 composite
  引用会报一堆假错误。
- Dev backend (manual, not systemd): `backend/scripts/dev-serve.sh` — sources `.env`
  (uv won't), runs uvicorn, tees stdout to `backend/logs/backend-dev.log` (50MB rotate).
  Structured request/audit/app/frontend logs go to the **main PostgreSQL DB**
  (4 tables via `src/models/log_entry.py`, written through `log_store.py`'s async
  queue + single batch consumer; view via `/api/v1/logs/*` or the frontend
  LogsOverlay) regardless of stdout. There is no longer a separate SQLite
  `log_db` — one DB (spec `docs/superpowers/specs/2026-06-10-log-db-merge-into-postgres-design.md`).
  Production stays on journald for raw stdout.
- 启动时 `main.py::_connect_and_init_db` 的 `_MICRO_MIGRATIONS` **每条各包一个 SAVEPOINT**
  (`_run_micro_migrations`):单条 DDL 失败只 warn 并回滚它自己,不会把外层事务连同 `create_all` 打成 aborted。
- 启动时还会跑 `training_datasets.migrate_legacy_samples`(训练素材从数据集行的旧 JSON 列搬进
  `training_samples`):**逐数据集一个事务**,单个失败只记日志、回滚、旧 JSON 保留、下次启动重试,
  不阻断启动;搬完 JSON 被清空,回退旧代码会看不到素材。

## Testing

- Backend tests run with `ADMIN_PASSWORD=""` forced in `tests/conftest.py` so the
  admin gate is off during the suite. Don't unset that.
- SPA catch-all is disabled in tests via `NOUS_DISABLE_FRONTEND_MOUNT=1`
  (also set in conftest). If you add a new test that registers routes after
  `create_app()`, this matters — otherwise the catch-all swallows them.
- **测试只跑 PostgreSQL,没有 sqlite**(2026-09-02 起,全局只有一种数据库)。conftest
  按 `DATABASE_URL`(`.env` 或环境变量,角色需 `CREATEDB`)建一个
  `nous_test_<worker>_<hex>` 临时库,建表一次、每个用例后 `TRUNCATE … RESTART IDENTITY
  CASCADE`、进程退出时 DROP。**新加 `src/models/xxx.py` 必须同步加进 conftest 顶部的
  `import src.models.xxx` 列表**,否则建表时不存在、用到它的用例报 UndefinedTable。
  被 SIGKILL 的跑批不走 atexit,残留库手动
  `DROP DATABASE "nous_test_…"`。别用 `NOUS_TEST_USE_REAL_DB=1`(直连真库的逃生口,会污染生产数据)。
- conftest 直接赋值 `NOUS_COMFY_GPU=""`(不是 setdefault)(GPU 1 让位关闭,建 app 的用例不经让位代码跑 nvidia-smi);让位测试自己 monkeypatch 卡号。
- **并行**:`uv run pytest tests -n 8`(pytest-xdist,每 worker 各自临时库)本地约 65s,
  串行约 6 分钟;`-n 16` 不会更快。CI 用 `-n auto`。PG `max_connections=100` 是 worker
  数上限的天花板,别在 48 核机器上 `-n auto`。
- **测试绝不能真起推理服务碰 GPU**(2026-09-02 事故:本地生产 venv 装着 vllm,
  `test_vllm_adapter` 真起 `python -m vllm.entrypoints…`、`CUDA_VISIBLE_DEVICES` 被 adapter
  覆盖成 "0",多 worker 并发初始化 CUDA 把 RTX 3090 驱动跑挂,nvidia-smi 全 D 态,后端 API
  与桌面一起冻死,只能重启)。conftest 有 Popen 护栏:argv 含 `vllm.entrypoints` /
  `sglang.launch_server` / `sgl-omni` 直接 AssertionError,只有 `NOUS_RUN_GPU_TESTS=1`
  放行。写涉及 adapter.load() 的测试一律 mock `subprocess.Popen`。派 subagent 跑测试时,
  两个人**别同时**跑全量(runner 子进程用例会互相拖挂),且先 `nvidia-smi` 确认驱动活着。

## Performance

- `/api/v1/engines`, `/api/v1/services`, `/api/v1/workflows` are wrapped with
  `@cached("prefix", ttl=30)` from `src/api/response_cache.py`. Any new write
  path that mutates these lists must call `invalidate("prefix")` (cross-resource
  writes pass multiple prefixes — see `workflow_publish.py`).
- ETag is computed on the serialized body bytes, not the dict — keeps it stable
  across non-deterministic dict/set iteration order.

## GPU 放置 / 张量并行 (GPU groups)

- 两张卡(PCI 序,`src/api/main.py` setdefault 了 `CUDA_DEVICE_ORDER=PCI_BUS_ID`):
  `cuda:0` = RTX PRO 5000 Blackwell 71.7GiB(`GPU-f4334111-b8d2-4df3-ea0f-6177698f8ce9`)
  承**全部推理服务**(LLM/ASR/embedding/OCR);`cuda:1` = RTX PRO 6000 Blackwell 95.6GiB
  (`GPU-d24ed424-5712-55e9-9b95-77d997ac80dc`)**ComfyUI 主用**(三个按需例外,都是 `gpu: 1`、非常驻,与 ComfyUI 互让显存(见下方「GPU 1 双向让位」):2026-09-27 的
  Qwen3-VL-Reranker-8B(ttl 1h),2026-12-17 的 WeMM-Video 35B NVFP4(~38 GiB,ttl 10 分钟,调用方可用 API key 唤醒,
  见 `docs/wemm-video.md`)和 Fish Audio Drama 3(~43 GiB,ttl 1h,见「Fish Audio Drama 3」节)。
  **后两个装不下同一张卡**:ComfyUI 空闲 47 + 38 + 43 > 95.6 GiB,后加载的一方会先让闲着的一方让位,对方在忙(腾完仍差超过 1 GiB)或等 ComfyUI 渲染超过 `NOUS_GPU_YIELD_WAIT_SECONDS`(600 秒)都报 `GpuBusyError`(503 `gpu_busy`,下次调用重试)),systemd 单元用 UUID 钉卡
  (索引随插拔漂移,UUID 不会;MOSS ASR 子进程同理用 UUID)。2026-09-20 原先两张 RTX 3090
  (旧索引 0/2,NVLink 互联)已物理拔除,`hardware.yaml` 的跨卡组 `llm-tp` 随之删除,现在
  只有 `llm`/`tts` 两个**单卡组**(`image` 组已随图像引擎删除,见「图像引擎」节),**没有
  任何多卡 group**;显示输出走主板
  ASPEED BMC,不占 N 卡(旧的「GPU 0 驱动显示器,腾空前别用于 TP」约束已作废)。
  **异构卡拼不成 TP 组**(Pro 5000 ≠ Pro 6000,见下方同型号校验),本机 tp 恒为 1 ——
  以下 TP 相关代码路径原样保留,只是现在走不到,除非将来买入同型号第二张卡。
- **GPU 1 双向让位**(2026-12-18,spec `docs/superpowers/specs/2026-12-18-gpu1-yield-design.md`,
  唯一实现 `services/gpu_yield.py`):要显存的一方让**闲着**的一方卸载,在跑的绝不打断。
  加载方向(`load_model` → `room_for_load`,只管显式钉到这张卡的模型;自动选卡**不选**这张卡(主进程与 TTS runner 子进程都是;runner 组内放不下也不溢出过来),别的卡放不下就报错让人显式写 `gpu`):
  先拿**卡锁**(同卡加载一个接一个,量显存在拿到之后)→ 不够时拿渲染锁 → 等 ComfyUI 队列空(等卡锁与等渲染
  共用 `NOUS_GPU_YIELD_WAIT_SECONDS` 一个截止,默认 600,≤0 = 不等、忙就立刻失败)→ 重量,仍不够时先算「总量 −
  让不了的引擎模型(不闲着的,含 `unload_frees_gpu=False`)」,这都放不下就直接失败、不请 ComfyUI 释放(只会冷掉它的
  缓存)→ 否则请 ComfyUI 释放并等整卡读数涨到它说放掉的量(≤10 秒;它的 torch 读数先降、nvidia-smi 晚一两秒才涨)→ 再不够按最久未用卸闲着的引擎模型 → 还差超过 1 GiB 就失败,
  点名正忙的引擎模型、另列「不由引擎释放显存的模型」(卡上都没有就说是 ComfyUI/其它进程占着),不去起必然 OOM 的
  服务(量不到显存则照旧加载)。等超时与腾不够都是 `GpuBusyError`(`gpu_busy`,503):**不粘住** —— 不记进
  `_load_failures`,画布下次运行重试;warmup 唤醒失败一次返回 503 `gpu_busy`,再次唤醒会重新尝试(不要 `retry=true`;
  真的加载失败照旧粘住到 `retry=true`)。API key 调用方只看到「被占满 / 等超时」哪一类,不含别的模型名和显存数字;
  完整原因只给管理员会话、日志和引擎列表。加载本身超过 `NOUS_GPU_YIELD_HOLD_SECONDS`(默认 300,≤0 关;从加载开始计,
  不含排队)就把渲染锁还给出图,卡锁仍拿到加载结束。
  渲染方向(`render_serialized` 提交前 → `make_room_for_render`;真要让位时前端进度才显示「为出图腾显存」):引擎模型在这张卡上
  占得超过「总量 − `NOUS_COMFY_MIN_GB`(默认 48)」(95.6 − 48 = 47.6 GiB)时卸闲着的 —— **单独一个 Drama 3(43)或
  WeMM-Video(38)不超线,渲染不会让它让位**,要两个同时在卡上才会;只试锁不等锁,出错只 warning,**绝不让渲染失败**。
  让位卸完后提交前再查一次任务是否已取消。
  **训练工坊也在这张卡上**(`NOUS_TRAINING_GPU_UUID` = GPU 1):轮到训练任务而卡被占时,ComfyUI 在线且队列空就请它释放
  (`services/training_gpu.py`,一分钟最多一次),渲染中不打断、任务继续排队;训练不拿渲染锁(用户 2026-12-19 决定),
  训练期间的渲染与训练共用整卡;不让引擎模型为训练让位。
  闲着 = 非常驻、无引用、不在 `_in_use`(画布 llm/audio 节点运行期间会标记)、锁空着、加载满 60 秒、卸载真能还显存
  (`unload_frees_gpu`;只断连接的 —— 普通 LocalChat/Strata、连上别人起的 vLLM —— 永不让位),且引擎自报在处理
  请求数为 0 **并且** `last_used` 早于 60 秒(`IDLE_GRACE_SECONDS`)。自报:vLLM `/metrics` running + waiting,
  Fish 数在处理的请求,Strata 读 llama.cpp `/slots` 的 `is_processing`;报不了的就只看 `last_used` 早于 600 秒
  (`UNKNOWN_ACTIVITY_GRACE_SECONDS`)。让位 = 非 force 卸载,不 stash;被取消的卸载会等卸载线程结束再放模型锁。
  例外:`params.sleep_on_yield: true` 的模型(yaml 或模型页「启动参数…」里开;现在只有 WeMM-Video)让位时 vLLM 休眠(level 1)而不杀进程 —— 挪进
  `ModelManager._parked`、不算已加载(数据面照旧 503),下次 `load_model` 约 2 秒唤醒,第一次休眠起这个进程一直占内存约 27 GiB(唤醒后也不还,再睡复用,故只有第一次休眠查 28 + 16 GiB 可用内存,之后只查 16 的底线;进程被杀才还)、GPU 1
  约 3.3 GiB;唤醒沿用进程启动时的参数(所以三个配置 PATCH 会杀掉它);启动后第一次休眠约 13 秒、之后约 2 秒,
  渲染方向是拿着渲染锁等它睡完;何时真杀(到期 / 内存低 / 手动卸载 / 关闭 / 三个配置 PATCH / 加载仍不够 / 显存守卫
  驱逐前先杀它)见 spec `docs/superpowers/specs/2026-12-19-wemm-video-sleep-on-yield-design.md`。
  引擎列表 `status_detail`:让位原因(「为 ComfyUI 渲染让出 GPU 1 · HH:MM」,不是今天的写 `MM-DD HH:MM`/「为了加载 X
  让出 GPU 1 · …」)与加载阶段(「等待 GPU 1 上另一个模型加载完(已等 N 秒)」「等待 ComfyUI 渲染结束(已等 N 秒)」
  「正在为它腾出 GPU 1 的显存」「加载中」)。卡号 `NOUS_COMFY_GPU`(默认 "1",空 = 关);只在后端主进程
  (`coordinate_with_comfy=True`)生效,nvidia-smi 量不到就完全不介入。
- **放置决策只在 `ModelManager._resolve_placement` 一处**。适配器(vLLM/SGLang)只执行
  传下来的 `device`/`gpus`,**绝不自己换卡** —— 适配器自作主张换卡会造成「预算按 A 卡算、
  `CUDA_VISIBLE_DEVICES` 钉 B 卡」的启动期 OOM,manager 记的落卡也和真实占用对不上。
- **显式 `gpu`/`gpus` 是硬约束**:装不下就 `ModelLoadError`(信息里给可用组的建议),
  不自动搬。只有没有任何显式放置的模型才走自动选卡/选组。
- **模型级 `gpus: [...]`**(与单卡 `gpu` 并存,给了就以它为准)= 张量并行跨这组卡,
  `tp = len(gpus)`(显式 `tensor_parallel_size` 只能**收窄**)。落点:models.yaml 的
  `gpus:`、`model_runtime_overrides.gpus`(JSONB **三态**:NULL=未覆盖 / `[]`=显式清空组 /
  非空列表=组;没有 `[]` 这个哨兵,YAML 配了组的模型永远退不出组)、
  `PATCH /api/v1/engines/{name}/gpu` 的 body `{"gpus":[...]}`(单卡仍是 `?gpu=N`)。
  本机现在没有同型号第二张卡可组,这条路径当前打不着,字段/语义原样保留。
- **候选组的权威来源是 `configs/hardware.yaml`**(经 `GPUAllocator._build_groups` 解析),
  **不是**代码枚举卡的组合。`nvidia-smi topo -m` 只用于 nvlink 的**校验/补缺**。yaml
  没声明多卡 group(本机现状)→ `GET /api/v1/gpu/groups` 返回空 + hint,菜单里没有
  「组合」项。要跨卡先去 yaml 加同型号组。
- 组的硬性校验(`topology.validate_gpu_group`,HTTP 与 YAML 路径共用):≥2 张、去重、
  卡存在、**同型号**、大小是 **2 的幂**(tp 要整除注意力头数)。显示卡只 warning
  (与单卡路径一致)。YAML 里写了非法组 → log error 并忽略该字段,不阻塞启动。
- **绝不存在「不钉卡」的启动分支**(`inference/_placement.py` 的三条不变式)。要 tp>1
  却没有组 → 退单卡 + `logger.error`,不拿"全部可见卡"顶上(那正是 2026-09-02 事故的
  形状)。没有落卡结论时钉 `CUDA_VISIBLE_DEVICES=""`。
- 只有 `supports_gpu_group = True` 的适配器(vLLM / SGLang)能吃组;别的引擎配组会被
  API 400 拒,manager 也只对它们做组预留(否则是幻影预留 + `loaded_gpus` 撒谎)。
- 显存预算(`topology.group_budget_gb`,**唯一实现**)按组内**最小** total/free 算,
  不是求和 —— `gpu_memory_utilization` 是每卡比例。预算端点与适配器同源(nvidia-smi 的
  MB),别一边用 torch 的 `gpu_summary()` 一边用 nvidia-smi。
- `gpu`/`gpus` 优先级的唯一实现是 `topology.resolve_gpus(cfg_or_spec)`;
  API 响应里 **`gpu` 永远是主卡 int、`gpus` 是唯一的列表字段**(单卡为 None)。
- **模型放置只能由控制面改变;数据面对放置只读**(spec 2026-09-05 engine-app-boundary)。
  这里的「数据面」是**五个 LLM 兼容路由模块**:`openai_compat` / `anthropic_compat` /
  `ollama_compat` / `responses` / `context_cache`,外加 `/v1/skill-runs/*` 与 `/v1/rerank`(经共用的
  `src/api/chat_invoke.py` 调上游,同一测试文件静态锁住)。未加载的模型一律即刻 503
  `model_not_ready`,不在请求路径上加载;`/v1/models` 与 Ollama 的 `/api/tags` 只列
  已加载的 model 类服务(共用 `routes/_readiness.py`,发现到的 == 现在就能调的);
  `resident: true` 是**唯一**的常驻手段,已发布工作流不再钉住模型。
  `tests/test_data_plane_readonly.py` 静态锁住这五个路由模块;常驻集合按落卡汇总必须
  放得进 `configs/hardware.yaml` 的容量减 `DEFAULT_RESERVED_GB`,由
  `tests/test_resident_capacity.py` 在 CI 兜住(常驻不自洽合 PR 前就红,不等上线)。
  **例外(不在本不变式内)**:画布工作流的 `predictions` 经 `nodes/llm.py` / `nodes/audio.py`
  (两者共用 `ModelManager.get_loaded_adapter` 的按需加载路径),仍会在执行期按需加载模型
  (待单开 spec)。
- **GPU 0(Pro 5000)常驻名单**(2026-09-20 迁移后实测,`vram_mb` 见各模型 yaml 注释):
  MOSS ASR 9000 + qwen3.8-27B-AWQ 25500 + WeMM-Embedding-4B 24800 + Qwen3-VL-Reranker-2B 8060
  = 67360 MiB ≈ 65.8 GiB,上限 72 − 4 = 68 GiB(见上条容量测)—— **GPU 0 已无常驻余量**,再加
  常驻得先腾。**Unlimited-OCR 不设 resident**(四样全
  常驻要 72.08 GiB 超卡),走 `ttl_seconds: 3600` 按需加载 —— 数据面不懒加载(见上条),
  闲置卸载后调用方会先吃一个 503 `model_not_ready`,得从控制面手动重新加载,不会自动补起。
- **各模型 `gpu_memory_utilization` 实测地板**(Pro 5000 71.12 GiB 开机可见口径,换卡/
  改 `max_model_len`/`max_num_seqs` 必须重新标定,别照抄旧卡数字):qwen3.8 = 0.35
  (0.34 实测 KV 差 0.44 GiB 起不来,真地板)、WeMM-Embedding-4B = 0.34、Unlimited-OCR =
  0.20、Qwen3-VL-Reranker-2B = 0.11(估算地板 ≈ 0.09)。**用户硬决定:qwen3.8-27B-AWQ 永不搬到 Pro 6000**(哪怕以后 Pro 6000 有空余量),
  别再建议换卡。
- **Pascal 卡在本机不可用**(2026-09-20 排查结论,别再重查):驱动 595 是开源内核模块,
  要求 GPU 自带 GSP(Turing 及以后才有),Pascal(GTX 1060 等)probe 直接失败;而
  Blackwell 必须 ≥595、Pascal 只支持 ≤580,一台机器只能装一个驱动版本,互斥无解。
- **`model_runtime_overrides` 有个孤儿陷阱**:`qwen3_asr` 那行 `gpu=1` 残留至今(该
  模型 2026-07-21 被 MOSS ASR 取代后 yaml 已移除,engine 不在 registry 里,API 会返回
  `Unknown engine`,当前不生效,已裁定不动)。**将来若重新加回 `qwen3_asr` 的 yaml,这行
  会立刻把它钉到 ComfyUI 独占的 GPU 1 上** —— 加回前必须先改掉或删掉这条 override。

## vLLM 参数透传 (`params.vllm_args`)

- 模型 yaml 的 `params.vllm_args` 是一个 dict,把**任意** vLLM 长参数透传到子进程命令行
  (适配器只自己拼固定的那几个:tp/max_model_len/quantization/dtype/max_num_seqs/
  prefix-caching/runner)。键名不带 `--`,下划线连字符都认(统一归一成连字符)。
  渲染规则(`llm_vllm.render_vllm_args`,**唯一实现**):bool True → 只加 `--flag`;
  bool False / None → 不加;dict/list → `json.dumps` 成**一个**参数值
  (`--speculative-config` 就吃 JSON 串);其余 → `--flag value`。
- **同名以 vllm_args 为准**:`merge_vllm_args` 把适配器自己拼的那份(flag + 它的值)
  从 argv 里摘掉再追加 + `logger.warning`。同一个 flag 出现两次 vLLM 行为不确定。
- **安全边界,写了直接 ValueError(构造期,不是 load 期)**:`--model`(路径由 manager
  按 `LOCAL_MODELS_PATH` 解析)、`--port`(manager 分配)、`--device` 与
  `--tensor-parallel-size`(落卡与 tp 只由 `_placement` 决定,见上一节三条不变式 ——
  **tp 是放置结论的一部分,不是调优旋钮**;要收窄用 `params.tensor_parallel_size`,
  要换组改 `gpus`)。`vllm_args` 影响不到 `CUDA_VISIBLE_DEVICES`,也改不了 tp。
- 落地示例:`configs/models.d/qwen3_8_27b_abliterated_awq.yaml`
  (MTP 投机解码 `speculative-config` 实测 83 → 111 tok/s;`reasoning-parser: qwen3`
  把思考分离到 `reasoning_content`,**不是关思考**)。

## 启动参数的运行时覆盖 (launch-params)

- `PATCH /api/v1/engines/{name}/launch-params` 把启动参数写进 DB 的
  `model_runtime_overrides.params`(JSONB,只存被覆盖的键),**不写 yaml** ——
  写 git 跟踪的文件会被 `git checkout/pull` 冲掉(同 `resident` 端点的理由)。
  值为 `null` = 清除该覆盖回退 yaml。改动**下次 load 才生效**(`applied` 恒 false)。
  配套 `GET .../launch-params` 回 `{effective, overridden}`:前者是「下次 load 会用的值」
  (已过 `_apply_runtime_overrides` 深合并),后者标出其中哪几个键来自 DB 覆盖。
  UI 入口在**模型页右键菜单**「启动参数…」(`ModelsOverlay.tsx`,紧挨「显存预算…」)。
- 白名单是 `src/config.py` 的 `LAUNCH_PARAM_WHITELIST`(**一个对象,两处消费**:写端点
  与 `ModelManager._instantiate_adapter`;放在配置层是为了不让服务层反向 import API 层):
  `max_model_len` / `max_num_seqs` / `max_num_batched_tokens` /
  `enable_prefix_caching` / `dtype` / `quantization` / `sleep_on_yield` / `sleep_ram_gb`(后两个是 GPU 1 让位时休眠,
  只有 vLLM 适配器接;开休眠时生效值里必须有 `sleep_ram_gb`,否则 400)。键名之外**还校验值域**
  (三个数字键必须是 >0 的 int 且排除 bool;`enable_prefix_caching` 必须 bool;
  两个字符串键必须非空 str)—— 否则前端一个空输入框就能把 `0` 写进 DB 且退不出来。
- ⚠️ **白名单之外还有第二道闸:该引擎的适配器接不接受这个键**
  (`_editable_launch_params`,按 `inspect.signature(cls.__init__).parameters` 判,
  **`**kwargs` 不算接受**)。吃不下就 400,不静静存起来 —— 存了也到不了引擎。
  与旁边「只有 `supports_gpu_group = True` 的适配器能吃组」是同一条原则:
  **按能力判,不按 type 猜**。MOSS ASR(`SGLangOmniAdapter`)与 TTS 那几个都是
  `**kwargs` 收尾,`editable` 为空,UI 上显示「没有可调项」。GET 响应里的
  `editable` 就是给前端用来隐藏控件的。
  **例外**:值为 `null`(清除覆盖)**任何键都放行** —— 否则收窄之前存下的死数据
  永远清不掉(面板不渲染、PATCH 又拒),只剩手改 DB。
- **`gpu_memory_utilization` 与 `tensor_parallel_size` 刻意不可覆盖**,PATCH 到会 400:
  util 是「占该卡总量」的比例、换卡必须重算(2026-09-11 事故:改落卡忘改 util,
  模型在 Pro 6000 上抓 53.3GiB 把 ComfyUI 挤到 19GiB),显存一律走
  `PATCH /engines/{name}/vram-budget`(存**绝对 GiB**,加载时按实际那张卡换算);
  tp 是放置结论,由 `_resolve_placement` 定。
- ⚠️ **合并点有两个,少一个就是 no-op**:
  1. `config.py::_apply_runtime_overrides` —— 喂 `load_model_configs()`,也就是 GET 端点
     报给 UI 的 `effective`。**只管显示。**
  2. `ModelManager._instantiate_adapter` —— 每次 load 时合并进适配器构造参数。**只管行为。**

  为什么不能只在 registry 的 `_load` 里合并:那里只在**启动时**跑一次、`ModelSpec` 是
  frozen 快照,PATCH 之后就算 unload + load 用的还是旧值,非重启后端不可 —— 与端点
  「unload + load 生效」的承诺对不上。2026-09-22 这支的 Critical 正是漏了第 2 点:
  端点写了库、GET 照报「已生效」,适配器收到的还是 yaml 原值,整个特性对 `models.d/`
  定义的模型全程是 no-op,**而且 UI 是绿的**(比旧的 404 更难发现)。
  加新的覆盖键时,**两处都要过一遍**。
- ⚠️ `_apply_runtime_overrides` 的 `copy_before_write=True` 时必须**连 `params` 一起
  新建 dict** —— 只浅拷外层的话,`params` 子 dict 与 `model_scanner` 的 TTL 缓存共享
  同一对象,原地改会写穿(症状:改了 30 秒看不到,或改一次污染此后所有读)。
  `vllm_args` 子 dict 同理,深一层(见下条)。
- ⚠️ **prefix caching 有两条配法**:`params.enable_prefix_caching`(适配器 kwarg)与
  `params.vllm_args["enable-prefix-caching"]`(透传,`merge_vllm_args` 同名时**以
  vllm_args 为准**)。本机 qwen3.8 两个变体走的是后者,于是:
  - 读端点**两处都读**,否则 UI 复选框显示「没开」而实际开着,用户一点就反转真实状态;
  - 显式覆盖 `enable_prefix_caching` 时,`config.drop_prefix_caching_vllm_alias()`
    会把 `vllm_args` 里的两个别名**摘掉**(返回新 dict,不原地 pop —— 同上条写穿),
    读写两条路径共用这一个实现。不摘的话这个开关是**单向的**:开得了、关不掉、不报错。

  加白名单键时先查有没有同类的双写路径(另外 5 个键今天没有 yaml 用到,是潜伏项)。
- `kv_cache_dtype` **不在白名单**:本机没有 nvcc,fp8 KV 会在 FlashInfer JIT 处起不来
  (2026-09-21 两次实测),加进去等于给一个「点了会起不来」的按钮。

## Embedding 模型

- 模型都在 **`embedding/<MODEL>`**(LOCAL_MODELS_PATH 下的顶层桶,depth-2)。
  2026-09-11 从 `text/embedding/` 提上来:`text/` 下只有 embedding 一个 bucket,那层
  纯属多余,`model_scanner` 与 `model_metadata_service` 里各一段 depth-3 的 `text`
  特例一并删掉了。多模态 embedding 也放这里(`Qwen3-VL-Embedding-2B` 从 `vl/` 搬入),
  判据是**任务是 embedding**,不是模态。
- **WeMM-Embedding-4B / 9B**(tencent,Qwen3.5 base,文本+图像+视频 → 4B 2560 维 /
  9B 4096 维,MRL)。架构 `Qwen3_5ForConditionalGeneration` 本机 vLLM 0.28 原生支持,
  **不走 trust_remote_code**(仓库里的 `modeling_wemm_embedding.py` 是 transformers /
  sentence-transformers 路径用的,vLLM 用不到)。
- **调用方必须走 `messages`,别传 `input` 字符串**:WeMM 的
  `embedding_chat_template.jinja` 在末尾追加 `<embedding>` token,而 vLLM 的
  `/v1/embeddings` **只有带 `messages` 时才套 chat template**;传 `input` 是裸
  tokenize。2026-09-11 真机实测(`tests/manual/verify_wemm_embedding.py`):同一句话
  两条路算出的向量余弦只有 **0.909(4B)/ 0.945(9B)**,且 messages 路的同义/无关
  区分度更好(4B 0.837 vs 0.231,input 路 0.785 vs 0.194)。**两条路混用会污染同一个
  向量库** —— 建库和检索必须固定同一条。Qwen3-Embedding 系列没有这个 token,不受影响。
- **`gpu_memory_utilization` 别按权重大小猜**(2026-09-11 踩过):WeMM-4B 权重才
  8.6GiB,但 vLLM 启动要按 `max_num_seqs × max_model_len` 带**多模态 dummy 输入**跑
  profiling,视觉塔激活峰值把自身消耗顶到 ~21GiB。util 给 0.15 直接
  `No available memory for the cache blocks`(Available KV cache memory: **-6.78GiB**)。
  标定值写在两份 yaml 的注释里,改之前先读。调 `max_num_seqs` 要同步抬 util。
- 改这两个模型的 yaml 或升 vLLM 后,跑
  `uv run python tests/manual/verify_wemm_embedding.py {4b|9b}`(真模型/GPU,非 CI)——
  CI 有 Popen 护栏起不了真 vLLM,配置能不能起、向量对不对只靠这个 standalone 脚本。

## 重排 (rerank)

- `POST /v1/rerank`(Cohere/Jina 兼容形,= vLLM 原生 `/v1/rerank`),接入说明 `docs/rerank.md`。
  模型 yaml `type: rerank` → 服务 category `rerank`;路由只接 rerank 类 model 服务(否则 400
  `not_a_rerank_model`)。content part 白名单与 skill-runs preview 共用 `skill_run.validate_content_parts`。
- Qwen3-VL-Reranker 在 vLLM 0.28 靠 `vllm_runner: pooling` + `hf-overrides`
  (`Qwen3VLForSequenceClassification` / `classifier_from_token: [no, yes]` /
  `is_original_qwen3_reranker`)+ `chat-template {configs_dir}/chat_templates/qwen3_vl_reranker.jinja`
  起,**三样缺一不可**(缺模板分数无意义、缺 overrides 按生成模型起 /v1/rerank 404)。
  ⚠️ 模板**必须是仓库里那份**(vLLM 上游 examples 副本),**不是**模型自带的
  `additional_chat_templates/reranker.jinja`:后者不读 `instruction`、score 路径下不输出
  `<|im_start|>assistant`,返回 200 但分数被压缩且指令无效(2026-09-27 nous-app 557 对实测踩到,
  `tests/test_rerank_template.py` 锁住)。`{configs_dir}` 是 vllm_args 的第二个占位符(同 `{model_dir}`)。
- 网关的 `instruction` / `chat_template_kwargs.instruction` 统一折成 `chat_template_kwargs:
  {"instruction": ...}` 转给 vLLM;`chat_template_kwargs` 只放行这一个键(其余会进 jinja 渲染)。
- 2B 与 8B 分数尺度不同(8B 整体偏低),调用方别拿一个阈值套两档。
- 改这两份 yaml 或升 vLLM 后跑 `uv run python tests/manual/verify_rerank.py`(真模型,非 CI)。

## Fish Audio Drama 3 (TTS)

- 模型 `speech/fishaudio-drama-3`(39 GB,35B MoE / 每 token 激活 3B),引擎 id `fishaudio_drama3`,
  `type: tts`。多角色靠文本里的 `<|speaker:0|>` … `<|speaker:15|>`,情绪/演绎靠方括号标签(`[sighs]`
  之类,自由文本,放句中比句首稳),**没有单独的指令参数**。输出 44.1 kHz 单声道。
- **服务端是 Fish 官方的 fish-speech `tools/api_server.py`,不是 SGLang-Omni**(2026-12-17 真机对比):
  SGLang-Omni main 对 Drama 3 只支持单角色(`only speaker 0 is supported`)且占 46 GiB;官方服务端
  支持多角色、占 42–43 GiB。两者都**不支持改词重录**(`previous_takes`:SGLang 文档写了但代码没有,
  官方服务端静默忽略该字段)—— 别照文档给它做入口。等 SGLang-Omni 支持多角色再考虑迁回统一运行时。
- 运行时 `fish-speech` 是「已准备」型(同 Strata/ComfyUI):`infra/prepare-fish-speech-runtime.sh`
  把**钉死的提交**装到 `$NOUS_RUNTIME_ROOT/fish-speech/v3.0.0`。换提交要重跑
  `uv run python tests/manual/verify_fish_drama3.py`(真模型,非 CI)并重量显存。装的时候跳过
  `pyaudio`(只给客户端播放用,要系统 portaudio 头,生产机没有)。
- `FishSpeechAdapter`(`inference/tts_fish.py`)两个入口:`infer(AudioRequest)` 是通用单参考音契约
  (画布 `tts_engine` 节点直接可用);`speak(payload)` 原样转给服务端 `/v1/tts`(多角色、多段参考、
  采样参数)。`params.gpu_uuid` 必填、无缺省;`gpu` 索引与 `gpu_uuid` 必须是同一张卡
  (`tests/test_fish_drama3_model_config.py`)。conftest 的 Popen 护栏已认 `tools/api_server.py`,
  适配器测试一律 mock `subprocess.Popen`。
- **放在 GPU 1(Pro 6000)且绝不设常驻**(用户 2026-12-17 决定):ComfyUI 空闲时自己占 ~47 GiB,
  本模型在载时整卡只剩 2–6 GiB,两边基本不能同时干活 —— 单独在卡上时(43 < 95.6 − 48)ComfyUI 渲染**不会**让它让位,
  只有和 WeMM-Video 一起在卡上(合计超过 47.6 GiB)时渲染前才卸闲着的那个(见「GPU 1 双向让位」)。显存是纯 PyTorch 按需分配,没有比例旋钮。
  同卡的 WeMM-Video(38 GiB)也和它互斥:后加载的一方先让闲着的那个让位,对方正在处理请求(或等渲染超过 600 秒)时加载失败(唤醒 WeMM-Video 拿到 503)。

- **第二条加载路径:ComfyUI 托管**(2026-12-18,节点 `comfy_nodes/nous_drama3/`,说明 `docs/drama3-in-comfyui.md`)。
  ComfyUI 的显存管理替它让位,但 ComfyUI 必须带 `--disable-cuda-malloc`(否则预热时整个进程 abort),节点的依赖只能
  `--no-deps` 补装(`infra/install-drama3-comfy-node.sh`),绝不照 fish-speech 的 pyproject 装 —— 那会换掉 ComfyUI 的
  torch / transformers。两条路径不能同时加载(引擎加载那一份时会先请 ComfyUI 释放显存,不用手动)。

## 语音多合一 (`nous-tts-all-in-one`) 与音色库

- 接入说明 `docs/tts-all-in-one.md`。服务是 `source_type: builtin`:契约(快照 / 入参 / 出参)写在
  `services/tts_suite.py`,库里那行是副本 —— `PUT /api/v1/tts-all-in-one/service` 创建(幂等),启动时
  `tts_suite_service.sync_if_present` 把已存在的行刷成当前代码。**改入参只改代码,别去改库**;启动不会替人创建服务。
- 走 `/v1/services/{name}/predictions`(`prediction_submit._SUBMITTABLE_SOURCE_TYPES` 含 `builtin`),快照只有
  一个 `tts_suite` 节点(`nodes/tts_suite.py`,主进程内 inline 执行,不经 TTS runner)。产物经
  `image_output_storage.write_image` 落盘,返回里必须带 `items[].url`(产物回收靠它认引用)。
- **节点不加载引擎里的模型**(用 `get_adapter`,不是 `get_loaded_adapter`):引擎里已加载 → 直接用;否则 ComfyUI
  里有 `NousDrama3Speak` 节点 → 交给 ComfyUI(`services/tts_comfy.py`,经桥的 `render_serialized`,和出图同一条队);
  两边都没有 → 任务失败,错误以 `model_not_ready` 开头。引擎那一份独占 GPU 1,加载时机是人的决定。
  `tests/test_tts_all_in_one_api.py` 锁住这三条。
- `tts_suite.MODELS` 是「模型 → 支持的模式」清单,**只登记真机验证过的**。2026-12-17 只有 `fishaudio_drama3`
  (`read` / `clone` / `dialog`);其余 TTS 模型的 Python 包在生产环境没装(cosyvoice / indextts / qwen_tts /
  voxcpm),MOSS-TTS 没验证。加模型后跑 `uv run python tests/manual/verify_tts_all_in_one.py`。
- 音色库 = `library_voices` + `library_voice_clips`(参考音字节存库,列表查询不捞),管理面
  `/api/v1/voice-library/*`,数据面 `GET /v1/voices` 只给名字。与旧的 `voice_presets`(`/api/v1/voices`,
  绑定单个引擎的参数预设)无关。音色名不能含逗号(`voices` 入参用逗号分隔各角色)。
- 专用 Playground:`frontend/src/components/playground/TtsPlayground.tsx`(服务页按
  `source_type === 'builtin' && name === 'nous-tts-all-in-one'` 挂载)。表单校验在 `ttsRequest.ts`,与后端
  `tts_suite.parse_request` 是同一套规则的两份 —— 改一边要改另一边。服务的 category 是 `app` 不是 `tts`:
  前端和 key 页把 `tts` 当「走 `/v1/audio/speech` 的模型服务」。
- 引擎直连时请求在节点里用一把进程内锁排队,一次只放一条进模型(加载后 GPU 1 只剩 2–6 GiB,不叠加显存)。前提同 ComfyUI 桥:后端单进程。

## 镜头边界 (shot boundary)

- `POST /v1/shot-boundaries?model=&frames=`,请求体是 48×27 RGB24 原始帧,返回每帧切点概率;
  接入说明 `docs/shot-boundary.md`。模型 yaml `type: shot_boundary` → 服务 category 同名;
  路由只接这一类(否则 400 `not_a_shot_boundary_model`)。调用方是 nous-app 的切镜。
- **不是 vLLM 模型**:`ShotBoundaryAdapter` 起本仓库自己的子进程
  (`python -m src.services.shot_boundary.server`,backend 的 venv,要 inference extra 里的 torch)。
  `params.gpu_uuid` / `params.sha256` 必填、适配器不给缺省值 —— 漏写在构造时就报错。
  `gpu` 索引与 `gpu_uuid` 必须是同一张卡(`tests/test_shot_boundary_model_config.py` 拿 MOSS 的 yaml 对)。
- `src/services/shot_boundary/` 里只有 `transnetv2.py` 与 `server.main()` 碰 torch;`windows.py` 和
  `build_app` 必须保持不 import torch(CI 不装 inference extra)。conftest 的 Popen 护栏已认
  `shot_boundary.server`,适配器测试一律 mock `subprocess.Popen`。
- 网络定义是上游原文(MIT,只删不改)。动它之后跑 `tests/manual/verify_shot_boundary_vendor.py`
  与上游包逐帧比对;改 yaml 或换卡后跑 `tests/manual/verify_shot_boundary.py`(真模型,非 CI)。

## 图像引擎 —— 已删除(2026-09-27)

自建原生图像引擎(Modular Diffusers / SeedVR2 超分 / Anima DiT / LCS 锐化)及其组件库、LoRA 库、
RAM pinned stash、latent 接力、`image` runner 组、创作台页面已于 2026-09-27 **整体删除**
(spec `docs/superpowers/specs/2026-09-21-image-engine-to-node-packages-design.md`)。出图**只走
ComfyUI 桥**。代码存档在 tag **`image-engine-native-final`**(删除 PR 的 base commit):
`git show image-engine-native-final:backend/src/services/inference/image_modular.py` 或
`git checkout image-engine-native-final -- <路径>`。`models/nous/media/` 的权重没删(ComfyUI 共用)。

## skill-runs(Skill 驱动工作流编排)

- `POST /v1/skill-runs/preview`(Chat 模型执行调用方**内联**的 SKILL.md → 最终文本)+
  `POST /v1/skill-runs/generate`(文本写进 `prompt_field` → 提交任意已发布工作流)。
  接入说明 `docs/skill-runs.md`,spec `docs/superpowers/specs/2026-09-26-skill-runs-orchestration-design.md`。
- **编排代码不认识任何具体服务/节点**:`services/skill_run.py` 与 `routes/skill_runs.py` 不得出现
  qwen / comfy / node_id(`tests/test_skill_runs_generic.py` 锁住)。某个模板的节点映射有问题,
  改模板数据(`/api/v1/comfy-templates/{id}/mapping`),别往编排里加特例。
- chat 非流式核心(readiness / 引擎引用 / 用量 / 配额)与 prediction 提交核心各**只有一份**:
  `src/api/chat_invoke.py`、`src/api/prediction_submit.py`;`/v1/chat/completions`、
  `/v1/services/{name}/predictions` 与 skill-runs 共用。改其中行为时三条路由一起受影响。
- 真机验证 `uv run python tests/manual/verify_skill_runs.py`(Qwen Image 2.1 t2i + edit,非 CI)。

## ComfyUI 桥 (comfy bridge)

sidecar 是独立 systemd 单元 `nous-engine-comfyui`,后端经 `NOUS_COMFY_URL`
(默认 `http://127.0.0.1:8188`)调它;「模板即服务」= `comfy_templates` 行 +
`ServiceInstance`,长任务走 `POST /v1/services/{name}/predictions` + `Prefer:
respond-async`。

**动 `comfy_bridge.py`、`comfy/style_options.py` 或 comfy 相关 systemd 单元前,
先读完 [`docs/comfy-bridge-notes.md`](docs/comfy-bridge-notes.md)** —— 那里有
渲染串行化(`_SEM` 单进程前提)、可中断等待(2026-09-03 堵死事故)、动态选项三条闸门、
style-image 代理为什么只收文件路径(2026-09-03 审查)等一整套不变式,每一条都是
真机踩出来的,凭直觉重写必然重蹈。

## Memory

User's persistent memory lives in `~/.claude/projects/.../memory/MEMORY.md`. Index
of feedback/preferences/project context. Auto-loaded into context. Read it before
making framing decisions.
