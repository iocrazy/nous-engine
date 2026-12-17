# 镜头边界 `/v1/shot-boundaries`

2026-12-17 接入 TransNetV2。给一段视频的每一帧(缩成 48×27),返回每帧「这里是一次转场」的概率。
调用方是 nous-app 的切镜(镜头索引);把概率变成切点(阈值、最短镜头等)是调用方的事。

为什么放在引擎里:同一个模型在 nous-app 后端容器的 CPU 上 4 线程是 214 帧/秒,切 40 支线上视频
(5851 秒)要 1147 秒,是旧切镜的 9.3 倍;在 Pro 5000 上是 12,676 帧/秒(2026-12-17 实测,
一次一个窗口、fp32、含结果拷回 CPU)。后端容器没有 GPU。

## 调用

```bash
ffmpeg -v error -i video.mp4 -vf scale=48:27 -pix_fmt rgb24 -f rawvideo frames.rgb
curl "http://<engine>:8000/v1/shot-boundaries?model=nous-transnetv2&frames=$(( $(stat -c %s frames.rgb) / 3888 ))" \
  -H "Authorization: Bearer sk-..." -H "Content-Type: application/octet-stream" \
  --data-binary @frames.rgb
```

```json
{"model": "nous-transnetv2", "frames": 9000, "probabilities": [0.0003, 0.0002, ...]}
```

- 请求体:帧首尾相接,每帧 48×27 RGB24 = 3888 字节,按原生帧率、不抽帧。`frames` 必须等于
  字节数 / 3888。
- `probabilities[i]`:第 i 帧是转场最后一帧的概率,0..1,保留 4 位小数。硬切是单帧尖峰,
  叠化是连续几帧偏高。
- 一次请求一支视频;上限 200,000 帧(约 111 分钟的 30 fps,请求体约 780 MB)。
- 模型名在查询参数里,不在 body 里(body 是二进制)。

## 错误

标准错误外壳 `{"error": {"message", "type", "code"}}`:

| 状态 | code | 情况 |
|---|---|---|
| 400 | `bad_frame_count` | `frames` 不是 ≥ 1 的整数 |
| 400 | `bad_body_length` | 请求体字节数 ≠ frames × 3888 |
| 400 | `not_a_shot_boundary_model` | 该服务不是这一类 |
| 413 | `too_many_frames` | 超过 200,000 帧 |
| 402 | — | 配额用尽 |
| 503 | `model_not_ready` | 模型未加载(数据面不懒加载) |
| 503 | `shot_boundary_unavailable` | 子进程连不上或超时 |
| 502 | `shot_boundary_failed` | 子进程答了非 200,message 带它的状态码与错误码 |
| 502 | `bad_upstream_response` | 答案个数与帧数对不上、含非数或越界 |

没有任何一种失败会回「200 + 空数组」或半截结果。

## 实现

- `configs/models.d/transnetv2.yaml`:`type: shot_boundary`,常驻 GPU 0,`vram_mb: 800`
  (实测进程占用 674 MiB)。权重在 `<LOCAL_MODELS_PATH>/vision/TransNetV2/transnetv2-pytorch-weights.pth`,
  sha256 写在 yaml 里,子进程启动时校验。
- `src/services/inference/shot_boundary.py`:`ShotBoundaryAdapter`,起子进程、等健康、杀进程组。
  `gpu_uuid` 与 `sha256` 必填。
- `src/services/shot_boundary/server.py`:子进程,只听回环。`/health` 与 `/v1/probabilities`。
  一次只跑一个推理(显存固定),并发请求排队。
- `src/services/shot_boundary/windows.py`:滑窗规则 —— 窗口 100 帧、步长 50,每个窗口只取中间
  50 帧(下标 25..74)的输出,头部补 25 份首帧、尾部补末帧。纯 numpy。
- `src/services/shot_boundary/transnetv2.py`:网络定义,取自 transnetv2-pytorch 1.0.5(MIT),
  只删不改;与上游包逐帧比对最大差 0.0(`tests/manual/verify_shot_boundary_vendor.py`)。
- `src/api/routes/shot_boundaries.py`:对外路由,公共层同 `/v1/rerank`。

## 部署与验证

1. 权重放到模型根目录(一次性):从 PyPI 镜像下 `transnetv2-pytorch==1.0.5` 的 wheel,
   取出 `transnetv2_pytorch/transnetv2-pytorch-weights.pth`,`sha256sum` 对上 yaml 里的值。
2. 后端重启后常驻预加载会起子进程;`enginectl logs` 里应有 `shot-boundary server ready`。
3. 发布服务 `nous-transnetv2`(模型页「发布为 API 接入点」),授权给调用方的 key。
4. 真机验证:`uv run python tests/manual/verify_shot_boundary.py --base-url http://127.0.0.1:8000 --key sk-...`
   —— 60 帧红 + 60 帧蓝只有第 59 帧 > 0.5,并报一段随机帧的耗时。

## 已知限制

- 高于 30 fps 的视频按原生帧率喂模型的效果没有单独验证(模型按 25 fps 素材训练)。
- 只用 fp32。半精度约快一倍(28,000 帧/秒),但没验证过输出是否一致,没开。
- 不写用量表(没有 token);计量只有「成功调用次数」。
