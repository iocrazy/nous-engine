# WeMM-Video 让位时休眠,不杀进程

日期 2026-12-19。延续 `2026-12-18-gpu1-yield-design.md`。

## 为什么

GPU 1 上引擎模型让位 = 杀进程,回来要冷启动(WeMM-Video 约 70 秒)。ComfyUI 让位是把权重挪到内存,回来几秒。
vLLM 有休眠模式(level 1:权重备份到 CPU 内存、KV cache 丢弃),可以做到同样的事。

## 真机实测(2026-12-18 22:21,生产机,vLLM 0.31 WeMM 专用运行时,与引擎同一套启动参数 + `--enable-sleep-mode`)

| 项 | 结果 |
|---|---|
| 冷启动 | 69 秒,GPU 1 占 39.5 GiB(加 `--enable-sleep-mode` 后与平时一致) |
| 休眠 level 1 | 第一次 13.3 秒(首次分配 pinned 内存),之后 1.9 秒;GPU 1 剩 3.3 GiB(CUDA 上下文等) |
| 内存 | 24.4 GiB 权重备份到 CPU;进程 RSS 31.6 GiB;整机可用从 52 GiB 降到 25 GiB —— 休眠时占内存约 27 GiB(实测可用内存降 27 GiB) |
| 唤醒 | 2.0 秒,显存回到 39.0 GiB;同一请求(temperature 0)两轮输出与休眠前逐字一致 |
| level 2 | 唤醒后输出全是 `!`(权重被丢弃且没重新加载)—— **不能用** |

接口:`POST /sleep?level=1`、`POST /wake_up`、`GET /is_sleeping`,需要 `VLLM_SERVER_DEV_MODE=1`
(只监听 127.0.0.1,`host` 已在 vllm_args 里钉死)。

## 方案(已选)

**休眠的模型不在「已加载」里**:从 `_models` 挪到单独的 `_parked`。对数据面、`/v1/models`、TTL、
活跃探测、`held_gb` 来说它就是没加载 —— 数据面照旧 503 `model_not_ready`,不在请求路径上唤醒
(唤醒会占 GPU 1 显存,属于放置变化,只走控制面:管理面加载、`/warmup`、画布按需加载,都经 `load_model`)。

否决的两条:
- 复用已有的 stash(`LoadedModel.stashed`,条目留在 `_models`):数据面与 `/v1/models` 按 `_models` 判
  就绪,会把请求发给在睡的 vLLM;stash 的 restore 入口随图像引擎删除已无人调用。
- 渲染结束自动唤醒:连续出图会来回折腾,且与「加载时机是人的决定」冲突。唤醒只要 2 秒,没必要。

生产上线后实测(2026-12-18 23:22,#883):唤醒后可用内存没有回升(21 GiB),锁页备份内存归进程所有、再睡复用
(独立测试里第二次休眠可用内存不再下降、1.9 秒)。所以内存检查只对每个进程的第一次休眠要 `sleep_ram_gb`,之后只要底线。

## 规则

- 只对 yaml `params.sleep_on_yield: true` 的模型(本次只有 WeMM-Video)启用,同时写
  `params.sleep_ram_gb`(休眠时占内存的量,WeMM-Video 实测可用内存降 27 GiB,写 28)。启用时适配器加 `--enable-sleep-mode`、
  子进程环境加 `VLLM_SERVER_DEV_MODE=1`。
- **只有让位(`yield_model`)才休眠**;TTL 到期、手动卸载、强制卸载照旧杀进程。
- 休眠前查内存:`psutil` 可用内存 ≥ `sleep_ram_gb` + `NOUS_GPU_PARK_MIN_FREE_RAM_GB`(默认 16)才休眠,
  否则照旧杀进程。休眠失败(接口报错、超时 120 秒、`is_sleeping` 不为 true)→ 照旧杀进程。
- 唤醒:`load_model` 发现在 `_parked` 里 → 照旧走 `room_for_load`(排队、等渲染、请 ComfyUI 释放、让闲着的)
  → 进程还活着就 `wake_up`(超时 60 秒,之后 `is_sleeping` 必须为 false)→ 挪回 `_models`。进程已死或唤醒失败
  → 杀掉、记 warning,在同一个 `room_for_load` 里照旧冷启动。
- 休眠的进程什么时候真的杀掉(`check_idle_models` 每轮检查):休眠超过 `NOUS_GPU_PARK_SECONDS`(默认 1800,
  ≤0 = 不休眠、全部照旧杀进程);进程已死;整机可用内存低于 `NOUS_GPU_PARK_MIN_FREE_RAM_GB` 时从最早休眠的开始杀。
  另外:手动卸载(`unload_model`)、后端关闭、改该模型的启动参数 / 显存预算 / 落卡(三个 PATCH)都立即杀掉它
  —— 否则唤醒后用的还是旧参数。
- `room_for_load` 让完闲着的模型仍不够时,再杀这张卡上休眠的进程(各占约 3.3 GiB)后重量一次。
- GPU 显存守卫(`gpu_monitor.check_and_evict`)驱逐已加载的模型之前,先杀这张卡上休眠的进程,重量够了就不驱逐。
- 休眠从开始睡就摘出 `_models`(睡下去的那几秒数据面也看不到它);休眠失败照旧杀,不放回。
- 后端重启扫到 `GET /is_sleeping` 为 true 的 vLLM 孤儿不接管,收掉。
- 引擎列表:休眠中的模型 `status` 仍是 `unloaded`,`status_detail` 为
  「已休眠:<让位原因> · HH:MM,再次加载约几秒」;被杀后回到原来的「<让位原因> · HH:MM」。

## 不做

- Drama 3(Fish 官方服务端没有休眠接口)。
- 数据面自动唤醒、渲染后自动唤醒。
- 休眠进程占的 3.3 GiB 不计入 `held_gb`(渲染阈值照旧只看已加载的)。
