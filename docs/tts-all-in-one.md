# 语音多合一 `nous-tts-all-in-one`

一个服务、按模式出语音,形态对应图像侧的 `nous-qwen21-all-in-one`:走
`POST /v1/services/nous-tts-all-in-one/predictions`,每次一种模式、返回一段音频。
契约(入参、出参)写在后端代码里(`backend/src/services/tts_suite.py`),不是画布工作流,也不是 ComfyUI 模板。

目前只有一个模型:**Fish Audio Drama 3**(`fishaudio_drama3`,GPU 1,输出 44.1 kHz 单声道 WAV)。
`model` 入参已经留好,往里加模型要先真机验证(见文末)。

## 上线后要做的两件事

```bash
BASE=http://127.0.0.1:8000; auth=(-H "Authorization: Bearer $ADMIN_TOKEN")
# 1. 创建服务(幂等;以后升级后端,服务的表单会在启动时自动同步,不用重跑)
curl --noproxy '*' -sS "${auth[@]}" -X PUT "$BASE/api/v1/tts-all-in-one/service"
# 2. 在模型页加载 fishaudio_drama3(或下面这条)。它占 GPU 1 的 43 GiB;ComfyUI 在渲染时会等它渲染完再腾地方
curl --noproxy '*' -sS "${auth[@]}" -X POST "$BASE/api/v1/engines/fishaudio_drama3/load"
```

然后给要调用它的 API key 授权这个服务(和其他服务一样)。

加载要 GPU 1 有约 44 GiB 空闲。同卡的加载一个接一个排队;不够时引擎先等 ComfyUI 渲染结束(排队加等渲染合计最多
10 分钟),请 ComfyUI 释放显存,再卸掉同卡闲着的引擎模型(如 WeMM-Video);对方正在处理请求、卡上让不了的模型
已经占得放不下(这时不去动 ComfyUI)、或等超过 10 分钟时加载失败(`gpu_busy`,稍后再点加载即可,不用 `retry=true`)。反过来,Drama 3 闲着时,
WeMM-Video 被唤醒会让它让位卸载;ComfyUI 渲染只在 GPU 1 上的引擎模型合计超过 47.6 GiB(总量 − `NOUS_COMFY_MIN_GB` 48,
即 Drama 3 和 WeMM-Video 同时在卡上)时才让闲着的让位,单独一个 Drama 3 不会被渲染卸掉 —— 之后要再用引擎那一份,得在模型页重新加载(模型页和 Playground 会写明让位原因)。

**两条加载路径,服务按现状选:**

1. 引擎里已经加载了 Drama 3 → 直接用它(独占 43 GiB,期间 ComfyUI 基本不能出图;闲置 1 小时自动卸载)。
2. 引擎里没加载、ComfyUI 里装了它的节点 → 请求交给 ComfyUI(见 `docs/drama3-in-comfyui.md`)。第一次约 30 秒,
   之后和出图排同一条队;出图要显存时 ComfyUI 让它让位,下一条语音再把它加载回来。
3. 两边都没有 → 任务立刻失败,错误以 `model_not_ready` 开头。

**服务不会替人加载引擎里那一份** —— 那是独占一张卡的决定,只能由人在模型页上做。返回里的 `backend`
(`engine` / `comfyui`)说明这一条走的是哪条路。两条路出的音频不一样:同一个种子在两边得到不同的结果,各自可复现。
经 ComfyUI 时不给种子就随机抽一个。

## 调用

```bash
curl "$BASE/v1/services/nous-tts-all-in-one/predictions" -H "Authorization: Bearer sk-..." \
  -H "Content-Type: application/json" -H "Prefer: respond-async" \
  -d '{"input": {"mode": "dialog", "voices": "主播,旁白",
       "text": "<|speaker:0|>你怎么才来。<|speaker:1|>路上堵车，[sighs] 我也没办法。"}}'
# → 202 {"id": "...", "status": "starting"};再 GET /v1/predictions/{id}
```

成功后音频在 `output.outputs.tts.audio_url`(带签名的相对地址,24 小时有效),同一层还有
`duration_seconds`、`sample_rate`、`chars`。不带 `Prefer` 头则同步等结果(最多 600 秒)。

| 入参 | 说明 |
|---|---|
| `mode` | 必填。`read` 朗读(模型默认音色)/ `clone` 音色克隆 / `dialog` 多角色对白 |
| `text` | 必填,最多 8000 字符。情绪与演绎写方括号标签(`[sighs]`、`[laughs]`、`[whisper]` …,自由文本,放句中比句首稳) |
| `model` | 可选,默认且目前只有 `fishaudio_drama3` |
| `voice` | `clone`:音色库里的名字 |
| `reference_audio` + `reference_text` | `clone`:不用音色库时随请求带一段参考音(`data:audio/wav;base64,…`,最大 10 MB)和它的逐字稿。与 `voice` 二选一 |
| `voices` | `dialog`:各角色的音色名,按角色 0、1、2… 的顺序用逗号分隔;某个位置留空 = 该角色用模型自己的声音。可整个不给 |
| `temperature` / `top_p` | 可选,0.1–1.0,默认都是 0.7 |
| `seed` | 可选,非负整数。同一个 seed + 同样的入参出同样的音频(2026-12-17 实测逐字节一致) |
| `single_chunk` | 可选,`true` = 整段一次生成。默认把长文本切成约 300 字节的小块分别生成;打开后语气和音色更连贯,文本长时更占显存 |
| `top_k` | 可选,1–200 的整数,默认 30 |
| `max_new_tokens` | 可选,64–2048 的整数,每块最多生成的帧数。太小会把音频截断 |

对白文本必须用 `<|speaker:N|>`(N 为 0–15)标出每一句是谁说的;`read` / `clone` 里出现两个以上角色会被拒。
入参不合法(模式写错、缺文本)在排队前就返回 422;音色不存在、模型没加载、模型报错则任务落 `failed`,
原因在 `error` 里。

同时来的多个请求排队,一次生成一条(实测约 2.7 倍实时:16 秒对白用 5.7 秒)。

没有的东西:改词重录(没有任何可用的服务端支持)、流式输出、WAV 以外的格式。

## 音色库

一个音色 = 一个名字 + 1–4 段参考音,每段都要有逐字稿。所有模式、(以后)所有能克隆的模型共用。
参考音存在数据库里,不出数据面。

```bash
# 管理面(管理员会话或 ADMIN_TOKEN)
curl "${auth[@]}" -X POST "$BASE/api/v1/voice-library" -H 'Content-Type: application/json' \
  -d '{"name": "主播", "description": "女声,平稳"}'                       # → {"id": "…", …}
curl "${auth[@]}" -X POST "$BASE/api/v1/voice-library/<id>/clips" \
  -F file=@clip.wav -F text='这段参考音里说的每一个字。'
# 另有 GET(列表)、PATCH /<id>、DELETE /<id>、DELETE /<id>/clips/<clip_id>、
# GET /<id>/clips/<clip_id>/audio(试听)

# 数据面(API key):有哪些音色可填
curl "$BASE/v1/voices" -H "Authorization: Bearer sk-..."
```

片段限制:WAV / MP3 / FLAC / OGG,每段最大 10 MB、最长 60 秒(时长只对 WAV 检查),名字不能含逗号。
旧的 `/api/v1/voices`(绑定单个引擎的参数预设)是另一回事,没有动。

服务端还接受 `chunk_length` 和 `normalize`,但 2026-12-18 真机对比它们对 Drama 3 的输出逐字节没有影响,所以不开放。

## Playground

服务详情页的 Playground 是专用界面(`frontend/src/components/playground/TtsPlayground.tsx`):
左栏是模型(加载 / 卸载;ComfyUI 在出图时也能点加载,引擎等它渲染完再开始;让位、等待的原因写在下面)、当前模式的声音设置和音色库(试听、删除、存入新片段);
中间是文本(对白模式逐句选角色,也可以粘贴带 `<|speaker:N|>` 的整段剧本)、结果和请求预览;右栏是温度、Top P、种子。
表单里拦的规则与后端一致(`ttsRequest.ts` 对应 `tts_suite.parse_request`),改一边要改另一边。

## 加一个模型

1. 让它在生产环境真的能加载、能出声(2026-12-17 时,CosyVoice 2 / IndexTTS-2 / Qwen3-TTS / VoxCPM 2
   的 Python 包在生产环境里都没装,MOSS-TTS 没验证过)。
2. 在 `tts_suite.MODELS` 里登记它支持哪些模式,在 `nodes/tts_suite.py` 里接上它的调用。
3. 跑 `uv run python tests/manual/verify_tts_all_in_one.py`(真模型,非 CI)。

清单里的每一项都必须是「现在点了就能出声」的,没验证过的模型不进清单。
