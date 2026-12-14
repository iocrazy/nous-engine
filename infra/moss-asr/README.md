# nous-moss-asr — MOSS-Transcribe-Diarize ASR 微服务(SGLang Omni)

转写 + 说话人分离 + 段级时间戳的独立微服务,取代 Qwen3-ASR + ForcedAligner 两件套
(MOSS 内建时间戳/分离,不再需要对齐器)。设计
`docs/superpowers/specs/2026-07-20-moss-asr-sglang-serving-design.md`,PR-0 spike 结论
`infra/moss-asr/SPIKE.md`(必读)。

后端通过 `SGLangOmniAdapter` 管理常驻 ASR 子进程。
`MOSS-Transcribe-Diarize` 通过它提供转写、说话人分离和时间戳。
运行程序位于 `/media/heygo/program/apps/nous-engine/runtimes/sglang-omni/current`，
模型权重位于 `storage/models/nous/speech`。引擎库与生产依赖准备使用同一固定版本。

模型自定义架构 `MossTranscribeDiarizeForConditionalGeneration`(trust_remote_code),
prod vLLM registry 不认 → 不能走既有 vLLM 直引擎路径,故走 SGLang Omni 独立服务。

## 接口

```
GET  /health                                   → 200(存活探针)
POST /v1/audio/transcriptions                  → OpenAI 兼容转写
```

`POST /v1/audio/transcriptions`(multipart form):

| 字段 | 说明 |
|---|---|
| `file` | **16k mono WAV**(见下方硬约束) |
| `model` | 模型路径或名,取 `moss-transcribe-diarize` |
| `response_format` | `verbose_json`(要分段)/ `json`(只回 text) |
| `max_new_tokens` | 长音频要调大(90min 播客量级要几万;spike 用 16384~65536) |

`response_format=verbose_json` 响应结构(PR-2 后端按此解析):

```json
{"task":"transcribe","duration":3.48,
 "text":"[0.26][S01]希望你以后能够做得比我还好哟。[3.24]",
 "segments":[{"id":0,"start":0.26,"end":3.24,"text":"[S01]希望你以后能够做得比我还好哟。"}],
 "usage":{"type":"duration","seconds":4}}
```

**说话人无独立字段**:`[Sxx]` 是 `segments[].text` 的前缀(也在顶层 `text` 里),后端要
正则抠出说话人。`json` 格式则只回顶层 `text`。7.7min 双人播客 → 53 段、S01/S02 全程归属
正确(spike 实测)。

## 硬约束:只吃 16k mono WAV

微服务用 torchcodec 解码,本机缺 libav 共享库,**mp3 / 非 16k WAV 直传会 500**。
生产无影响:backend 的 `_ffmpeg_to_wav16k` 在调本服务前已把上传音频归一化成 16k/mono WAV,
微服务只见规范 WAV。手工 curl 测试也必须先转好 16k WAV(仓库 `assets/voices/*.wav` 是现成的)。

## 准备运行环境

在引擎库选择 SGLang Omni 并安装生产固定版本，或执行
`./infra/bootstrap.sh --stage deps`。后端部署会先验证 CLI 和模块导入。
生产配置见 `moss_config.yaml`，模型由 Nous Engine 加载。

GPU 钉 index0 的 **Pro 5000**(UUID `GPU-f4334111-…`,硬编码在**四处**,
改一处要四处同步:
`backend/configs/models.d/moss_transcribe_diarize.yaml` 的 `params.gpu_uuid` ← **生产真相源**、
`start_serve.sh`、退役 unit `infra/systemd/nous-engine-moss-asr.service`、
`backend/src/services/inference/asr_sglang.py` 的 `_gpu_uuid` **缺省值**(旧文档漏列了这处,
2026-09-20 迁移时四处里有三处没跟着改,ASR 差点被起到 ComfyUI 的卡上))。
历史:2026-09-05 #709 从 3090 搬到 Pro 6000(两张 3090 让给 Qwen3.8 做 tp=2);
老文档的「绝不 Pro 6000」(GSP 固件崩卡)已失效,该问题 2026-08-11 确认解决。
2026-09-20 两张 3090 拔除、换上 Pro 5000,**Pro 6000 改为 ComfyUI 独占,ASR 落 Pro 5000**。
端口 8003(env `NOUS_MOSS_ASR_PORT` 可改)。日志走 journald:`journalctl -u nous-engine-backend -f`
(Arc 2 后 MOSS 是 backend 的子进程,不再有自己的 unit)。

`start_spike_serve.sh` / `moss_spike_config.yaml` / `SPIKE.md` 是 PR-0 spike 遗留,保留在 git
作参考。生产由后端加载 `moss_config.yaml`。
