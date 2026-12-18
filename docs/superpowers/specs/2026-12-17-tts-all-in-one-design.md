# nous-tts-all-in-one 设计(Fish Audio Drama 3 + 多模型 TTS 服务)

日期:2026-12-17。用户决定:Drama 3 落 GPU 1;服务做成 `nous-qwen21-all-in-one` 那样的多合一
(一个服务、模式单选、可选模型);带音色库;UI 草图已过目
(https://claude.ai/artifact/SJhXuXaNNUCZwGPi3HvTh2);真机测过后直接实施,不再逐步审。

## 目的

把新下的 `speech/fishaudio-drama-3`(39 GB,35B MoE,FP8 experts)纳入引擎统一管理,并把本机
全部 TTS 模型收进一个对外服务 `nous-tts-all-in-one`,调用方与 Playground 用同一份输入契约。

## 真机实测(2026-12-17,Pro 6000,ComfyUI 空闲占 47.0 GiB)

| 服务端 | 进程实占 | 多角色 | 改词重录(previous_takes) |
| --- | --- | --- | --- |
| SGLang-Omni main `24c37bf`(0.3.0) | 46.0 GiB(engine 0.40 + vocoder 0.06 + 预处理 3 GiB,单段上限 1024 帧) | **不支持**(`only speaker 0 is supported`) | **不支持**(`unknown speech request field`;文档写了,代码只在未合并的旧分支) |
| Fish 官方 `fish-speech` `0f8a12e`(3.0.0)`tools/api_server.py` | 42.2 GiB(torch 峰值 42.9 GiB) | 支持(两角色 15 s 音频 5.5 s;12 句 123 s 音频 46.7 s) | 不支持(字段被静默忽略) |

两者输出都是 44.1 kHz 单声道。SGLang-Omni 另踩到:默认装出的 nvcc 13.5 与 runtime 13.0 头不一致,
JIT 编不过,要像 `infra/moss-asr/setup.sh` 那样把工具链钉到 13.3。

## 方案取舍

1. **Fish 官方服务端(采用)**。唯一能跑多角色的;显存少 4 GiB;请求契约就是官方 webui 用的那份。
   代价:又多一个运行时(`fish-speech`),与用户「SGLang-Omni 统一」的期望不符——原因是 SGLang-Omni
   今天做不了多角色,而多角色是这个模型的主用途。
2. SGLang-Omni。与 MOSS ASR 同一运行时,吞吐高,但只有单角色,且占 46 GiB。等它支持多角色后再迁,
   适配器对上层的契约(见下)不变。
3. vLLM-Omni。文档称支持说话人标签但未实测,要求 ≥48 GB 卡,不支持 previous_takes。未选。

**改词重录这一模式不做**:没有任何可用服务端支持。UI 草图里的该模式删除。

## 放置

- GPU 1(Pro 6000,`GPU-d24ed424-5712-55e9-9b95-77d997ac80dc`),`resident: false`,`ttl_seconds: 3600`,
  `vram_mb: 44000`。这是「GPU 1 = ComfyUI 主用」的第二个按需例外(第一个是 Reranker-8B)。
- 加载后 GPU 1 只剩约 2–6 GiB:**Drama 3 在载时 ComfyUI 基本不能出图,反之亦然**。显式 `gpu` 是硬约束,
  装不下由 `_resolve_placement` 报 `ModelLoadError`,不自动搬卡。
- 子进程用 UUID 钉卡(同 MOSS ASR / TransNetV2),`gpu: 1` 与 `gpu_uuid` 必须是同一张,测试锁住。

## 组件

1. **运行时 `fish-speech`**:`infra/prepare-fish-speech-runtime.sh` 把钉死的提交装到
   `$NOUS_RUNTIME_ROOT/fish-speech/v3.0.0`(`uv sync --python 3.12 --extra cu129 --no-install-package pyaudio`),
   `PreparedRuntimeInstaller("fish-speech", "Fish Speech", "tools/api_server.py")`。
2. **`FishSpeechAdapter`**(`src/services/inference/tts_fish.py`):起
   `<runtime>/.venv/bin/python tools/api_server.py --listen 127.0.0.1:<port> --llama-checkpoint-path <模型目录> --device cuda:0`,
   探活 `GET /v1/health`。对上层两个入口:
   - `infer(AudioRequest)`:单参考音的通用 TTS 契约(画布 `tts_engine` 节点等现有调用方直接可用);
   - `speak(payload: dict) -> bytes`:原样转给 `/v1/tts` 的富请求(多角色、多段参考、采样参数),给多合一服务用。
3. **模型配置** `configs/models.d/fishaudio_drama3.yaml`,`type: tts`。
4. **第二阶段(已实现,与最初设想的出入写在这里)**:
   - **音色库用两张新表** `library_voices` / `library_voice_clips`(一个音色 = 名字 + 1–4 段参考音 + 逐字稿,
     字节存库),没有扩 `voice_presets`:那张表是「绑定单个引擎的参数预设」,语义不同,且生产上只有一行旧数据。
     管理面 `/api/v1/voice-library/*`,数据面 `GET /v1/voices` 只列名字。
   - **`nous-tts-all-in-one` 是 `source_type: builtin` 的服务**:快照只有一个 `tts_suite` 节点,入参契约写在
     `services/tts_suite.py`,复用 `/v1/services/{name}/predictions`、schema、任务面板、通用 Playground。
     `PUT /api/v1/tts-all-in-one/service` 创建(幂等),启动时把已存在的那行同步到当前代码。
   - **模式只有 `read` / `clone` / `dialog`,模型只有 Drama 3**。`design`(按描述造音色)是 Qwen3-TTS VoiceDesign
     的能力,Drama 3 没有;其余七个 TTS 模型 2026-12-17 在生产环境不可用(依赖包没装),没验证过的不进清单。
   - **服务不按需加载模型**:没加载 → 任务失败并以 `model_not_ready` 开头。GPU 1 上它和 ComfyUI 二选一,
     加载时机必须是人定的(放弃了画布节点路径既有的按需加载例外)。
   - 文档 `docs/tts-all-in-one.md`,真机脚本 `tests/manual/verify_tts_all_in_one.py`。
5. **第三阶段**:Playground(草图那套三栏:模型与音色 / 文本与结果 / 参数)。

## 非目标

- 改词重录;流式输出;Drama 3 的 int4 版本;把现有五个进程内 TTS 引擎迁到别的运行时。
- 按需加载:未加载的模型不在请求路径上加载(多合一服务同样如此,见组件 4)。

## 反目标

- 适配器自己换卡或不钉卡起进程;把 Drama 3 设成常驻;在 CI 里真起 `api_server.py`。
