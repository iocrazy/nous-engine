# Fish Audio Drama 3 引擎 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Drama 3 成为引擎里一个可从控制面加载到 GPU 1、可被现有 TTS 调用方使用的模型。

**Architecture:** 新运行时 `fish-speech`(Fish 官方 `tools/api_server.py`,钉提交)由部署脚本准备;`FishSpeechAdapter` 起它的子进程并用 UUID 钉卡,纳入 ModelManager 生命周期;模型 yaml 声明放置。多合一服务、音色库、Playground 是后续两份计划。

**Tech Stack:** Python 3.13(backend)/ 3.12(运行时 venv),httpx,pytest(PostgreSQL,xdist),bash。

**Spec:** `docs/superpowers/specs/2026-12-17-tts-all-in-one-design.md`

## Global Constraints

- 运行时提交:`0f8a12e8a651062fdee9c33a894bdccd3a8513f1`,版本目录 `v3.0.0`。
- 卡:`gpu: 1`,`gpu_uuid: GPU-d24ed424-5712-55e9-9b95-77d997ac80dc`;`resident: false`;`ttl_seconds: 3600`;`vram_mb: 44000`。
- 测试绝不真起推理进程:适配器测试一律 mock `subprocess.Popen`;conftest Popen 护栏要认 `tools/api_server.py`。
- 适配器不自己换卡,没有不钉卡的启动分支;`gpu_uuid` 必填、无缺省。
- 子进程只听 `127.0.0.1`;连它的 httpx 客户端 `trust_env=False`。

## Review Focus

- 参考音频路径不存在或不可读 → `infer` 报清楚的错,不把路径字符串当音频发出去。
- 子进程答非 200(文本过长、参考音太长)→ 错误信息带上游状态码与正文前 300 字,不返回空音频。
- 运行时未准备(`current` 不存在)→ 构造/加载时报「Fish Speech 运行时未准备」,不是 ENOENT 栈。
- 起到一半被取消或超时 → 进程组被杀,不留占着 44 GiB 的孤儿。
- 返回体不是 WAV(上游改了格式)→ 报错而不是给出 0 秒时长。

---

### Task 1: `fish-speech` 运行时

**Files:**
- Create: `infra/prepare-fish-speech-runtime.sh`
- Modify: `backend/src/services/inference/runtime_install.py`(加 `FISH_SPEECH_RUNTIME`,进 `INSTALLERS`)
- Test: `backend/tests/test_fish_speech_runtime.py`

**Interfaces:**
- Produces: `runtime_install.FISH_SPEECH_RUNTIME: PreparedRuntimeInstaller`(`id="fish-speech"`,`name="Fish Speech"`,`required_file="tools/api_server.py"`,`executable=".venv/bin/python"`)。

- [ ] 测试:`INSTALLERS["fish-speech"] is FISH_SPEECH_RUNTIME`;在 tmp 运行时根下造 `v3.0.0/{.nous-prepared,.venv/bin/python,tools/api_server.py}` 后 `release().version == "v3.0.0"`,缺 `tools/api_server.py` 时 `release()` 抛 `RuntimeError`;脚本文本含提交号 `0f8a12e8a651062fdee9c33a894bdccd3a8513f1`、`--no-install-package pyaudio`、`--extra cu129`,且以 `mv .nous-preparing .nous-prepared` 收尾。
- [ ] 跑测试确认失败。
- [ ] 实现。脚本:无参数;目标 `${NOUS_RUNTIME_ROOT:-/media/heygo/program/apps/nous-engine/runtimes}/fish-speech/v3.0.0`;已存在且无 `.nous-preparing` 则报错退出;`git clone` → `git checkout <提交>` → `uv sync` → 用 `CUDA_VISIBLE_DEVICES=""` 导入 `fish_speech` 与 `torch` 自检 → 改名标记;最后若 `current` 不存在则建指向 `v3.0.0` 的相对软链。PATH 里补 `/home/linuxbrew/.linuxbrew/bin`(uv 的位置,同 `deploy.sh`)。
- [ ] 跑测试确认通过;提交。

### Task 2: `FishSpeechAdapter`

**Files:**
- Create: `backend/src/services/inference/tts_fish.py`
- Modify: `backend/tests/conftest.py`(Popen 护栏列表加 `"tools/api_server.py"`)
- Test: `backend/tests/test_fish_speech_adapter.py`

**Interfaces:**
- Consumes: `FISH_SPEECH_RUNTIME.selected_directory()`。
- Produces:
  - `class FishSpeechAdapter(InferenceAdapter)`,`runtime_id = "fish-speech"`,`runtime_name = "Fish Speech"`,`modality = MediaModality.AUDIO`,`estimated_vram_mb = 44000`。
  - `__init__(self, paths, device="cuda", *, gpu_uuid: str | None = None, startup_timeout: int = 600, kill_timeout: int = 30, request_timeout: int = 600, **kwargs)`;`gpu_uuid` 缺失抛 `ValueError`。
  - `_build_argv(port) -> list[str]`、`_build_env() -> dict[str, str]`、`base_url`、`pid`、`load`、`unload`(形同 `ShotBoundaryAdapter`)。
  - `async speak(self, payload: dict) -> bytes`:POST `{base_url}/v1/tts`,返回音频字节;未加载抛 `RuntimeError("…not loaded")`;非 200 抛 `FishSpeechError(status: int, detail: str)`。
  - `async infer(self, req: AudioRequest) -> InferenceResult`:`payload = {"text", "format": "wav"}`,有 `reference_audio` 时读该文件并加 `references: [{"audio": <base64>, "text": reference_text or ""}]`;结果 `media_type="audio/wav"`,metadata `sample_rate` / `duration_seconds`(从 WAV 头解析)/ `format`。

- [ ] 测试(mock Popen 与 httpx):
  - 构造:是 `InferenceAdapter`、`AUDIO`、未加载;`gpu_uuid=None` 抛 `ValueError`。
  - argv:`[<runtime>/.venv/bin/python, "tools/api_server.py", "--listen", "127.0.0.1:18094", "--llama-checkpoint-path", <模型目录>, "--device", "cuda:0"]`;相对 `paths["main"]` 按 `LOCAL_MODELS_PATH` 解析。
  - env:`CUDA_VISIBLE_DEVICES == gpu_uuid`,`CUDA_DEVICE_ORDER == "PCI_BUS_ID"`,`HF_HUB_OFFLINE == "1"`,`NO_PROXY` 含 `127.0.0.1`。
  - load:Popen 的 `cwd` 是运行时目录、`start_new_session=True`;健康后 `is_loaded`;子进程提前退出 → `RuntimeError` 含输出尾部且进程组被杀;超时同理;运行时目录不存在 → `RuntimeError` 含「未准备」且不调 Popen。
  - unload:`safe_killpg(pid, SIGTERM)`,之后 `base_url is None`。
  - speak:200 返回字节;413 抛 `FishSpeechError`,`status == 413`,`detail` 含上游正文;未加载抛 `RuntimeError`。
  - infer:无参考音时 payload 无 `references`;有参考音时 base64 等于文件内容;参考音路径不存在抛 `FileNotFoundError`;返回 1 秒 44.1 kHz WAV 时 `duration_seconds == 1.0`、`sample_rate == 44100`;返回非 WAV 抛 `FishSpeechError`。
- [ ] 跑测试确认失败;实现;跑测试确认通过;提交。

### Task 3: 模型配置与文档

**Files:**
- Create: `backend/configs/models.d/fishaudio_drama3.yaml`
- Create: `backend/tests/test_fish_drama3_model_config.py`
- Create: `backend/tests/manual/verify_fish_drama3.py`
- Modify: `CLAUDE.md`(GPU 放置节 + 新增「Fish Audio Drama 3」节)、`backend/configs/hardware.yaml` 注释(若提到 GPU 1 的例外名单)

**Interfaces:**
- Consumes: Task 2 的 `FishSpeechAdapter`。
- Produces: 引擎 id `fishaudio_drama3`。

- [ ] 测试:`load_model_configs(apply_overrides=False)["fishaudio_drama3"]` 的 `type == "tts"`、`adapter` 是 Task 2 的类、`resident` 为假、`ttl_seconds == 3600`、`gpu == 1`;`gpu_uuid` 等于 `qwen3_vl_reranker_8b.yaml` 所在卡的 UUID 常量 `GPU-d24ed424-5712-55e9-9b95-77d997ac80dc` 且**不等于** MOSS ASR yaml 的 UUID;`vram_mb == FishSpeechAdapter.estimated_vram_mb`;`FishSpeechAdapter(paths=…, **params)` 能构造且 env 里是该 UUID。
- [ ] 跑测试确认失败;写 yaml(注释里记实测数字与「加载前确认 ComfyUI 没在渲染」);跑相关既有测试(`test_resident_capacity`、`test_data_plane_readonly`、`test_startup_model_load_policy`)确认仍绿。
- [ ] `verify_fish_drama3.py`:真机脚本(非 CI),对已加载的适配器或给定 `--base-url` 跑四个请求(默认音色、单参考克隆、两角色、12 句长对白),打印时长与墙钟,任何一个不是 44.1 kHz WAV 就非零退出。
- [ ] 更新 CLAUDE.md;全量 `uv run pytest tests -n 8`;提交。
