# WeMM-Video 35B-A3B NVFP4

服务名为 `nous-wemm-video-35b-a3b-nvfp4`。后台使用 GPU 1，最多同时处理 4 路请求，默认不常驻，空闲 600 秒后由空闲检查回收。模型使用已安装的 Tencent 补丁版 vLLM 0.31.0，环境位于 `$NOUS_RUNTIME_ROOT/wemm-video/v031`，权重位于 `$LOCAL_MODELS_PATH/vl/WeMM-Video-35BA3B-NVFP4`。部署前核对本地权重和模型代码来源，启动需要信任该目录中的自定义代码。

## Nous 调用顺序

1. 用有该服务授权的密钥向 `POST /v1/services/nous-wemm-video-35b-a3b-nvfp4/warmup` 发送空请求。HTTP 202 表示加载中，等待 Retry-After 指定的秒数再发相同请求。HTTP 200 表示可用。并发唤醒共享同一次加载。
2. 收到 200 后，调用 `POST /v1/chat/completions`。冷模型在列表中不可见，直接聊天会得到 503 model_not_ready。此时可以重新唤醒再提交。
3. GPU 1 与 ComfyUI 和 Drama 3 共用、互相让位：唤醒时卡上不够，引擎会先等 ComfyUI 当前渲染结束（这期间唤醒仍返回 202），请 ComfyUI 释放显存，再卸掉同卡闲着的模型；反过来，和 Drama 3 同时在卡上（合计超过 47.6 GiB，即总量 − `NOUS_COMFY_MIN_GB` 48）时，闲着的那个会为 ComfyUI 渲染让位卸载（单独一个 WeMM-Video 不会），之后聊天得到 503 model_not_ready，重新唤醒即可。唤醒失败一次返回 503 `gpu_busy`，再次唤醒会重新尝试：说明这次没加载 —— 对方正在干活、卡上让不了的模型已经占得放不下，或排队等 GPU 1 上别的加载和 ComfyUI 渲染合计超过 10 分钟（`error.message` 只说是哪一类：「GPU 1 被其他任务占满，稍后重新唤醒」或「等 GPU 1 上的加载或渲染超时，稍后重新唤醒」，不含其他模型名和显存数字），稍后直接重新唤醒即可，不需要 `?retry=true`。其他 503 另有问题，检查 GPU 1 空闲显存和模型日志，排除问题后用 `?retry=true` 重试一次。服务密钥无权更换 GPU 或卸载其他模型。

## 让位与休眠（运维）

WeMM-Video 在 GPU 1 上让位时不杀进程，而是让 vLLM 休眠（level 1）：权重备份到内存，第一次休眠起这个进程一直占内存约 27 GiB（唤醒后也不还，再睡复用同一块；进程被杀——闲置 10 分钟、手动卸载等——才还），GPU 1 上只剩约 3.3 GiB 的 CUDA 上下文。休眠中的模型对调用方仍算未加载，聊天照旧 503 model_not_ready；重新唤醒（`warmup` 或管理面加载）约 2 秒就绪，不用再冷启动 70 秒。唤醒同样要经过上面的排队和让位；进程已退出或唤醒失败时，同一次加载里自动冷启动。

引擎列表里，休眠中的状态仍是「未加载」，说明为「已休眠：<让位原因> · HH:MM，再次加载约几秒」；进程被杀后回到「<让位原因> · HH:MM」。

休眠的进程在这些时候被杀掉：休眠超过 `NOUS_GPU_PARK_SECONDS`（默认 1800 秒；≤0 = 不休眠，让位照旧杀进程）；整机可用内存低于 `NOUS_GPU_PARK_MIN_FREE_RAM_GB`（默认 16 GiB，从最早休眠的开始杀；休眠前可用内存不足「备份量 + 该值」也不休眠）；进程自己退出；手动卸载；后端关闭；改它的启动参数、显存预算或落卡（唤醒沿用进程启动时的参数，不杀就会用旧参数）；另一个模型加载时让完闲着的模型仍不够；GPU 显存守卫发现卡上低于 4 GiB（驱逐已加载的模型之前先杀休眠的）。后端重启后扫到仍在休眠的 vLLM 不接管，直接收掉。两个变量改后重启后端生效。

进程启动后的第一次休眠约 13 秒（首次分配 pinned 内存），之后约 2 秒；为 ComfyUI 渲染让位时，渲染会拿着渲染锁等它睡完。

开关在模型页右键「启动参数…」里（「GPU 1 让位时休眠」和「休眠占内存」两项，只有 vLLM 模型显示），改完下次加载生效，不用改 yaml。别的 vLLM 模型也能这样打开：放在 GPU 1、不常驻，先填内存（不知道就填权重大小）再勾选。打开前先真机试一次让位、唤醒并核对回答——不是每种量化都能正确醒来（level 2 就会坏）。

以下示例需要设置 NOUS_ENGINE_URL（不含 /v1）、NOUS_ENGINE_KEY 和 VIDEO_FILE。适用于短 MP4。长视频按镜头分段，保留素材 ID 和原始时间偏移。

```python
import base64
import os
import time
from pathlib import Path

import httpx

model = "nous-wemm-video-35b-a3b-nvfp4"
headers = {"Authorization": "Bearer " + os.environ["NOUS_ENGINE_KEY"]}
with httpx.Client(base_url=os.environ["NOUS_ENGINE_URL"], headers=headers, timeout=300) as client:
    deadline = time.monotonic() + 660
    while time.monotonic() < deadline:
        response = client.post(f"/v1/services/{model}/warmup")
        if response.status_code == 503 and response.json()["error"].get("code") == "gpu_busy":
            time.sleep(30)  # GPU 1 忙，这次没加载；再次唤醒会重新尝试
            continue
        response.raise_for_status()
        if response.status_code == 200:
            break
        time.sleep(int(response.headers.get("Retry-After", "5")))
    else:
        raise TimeoutError("WeMM-Video 未就绪")

    data = base64.b64encode(Path(os.environ["VIDEO_FILE"]).read_bytes()).decode()
    content = [
        {"type": "video_url", "video_url": {
            "url": "data:video/mp4;base64," + data, "fps": 2, "max_frames": 128, "use_audio": False,
        }},
        {"type": "text", "text": "按时间顺序描述画面和动作，标注相对片段起点的时间范围。"},
    ]
    result = client.post("/v1/chat/completions", json={
        "model": model, "messages": [{"role": "user", "content": content}],
        "max_tokens": 2048, "chat_template_kwargs": {"enable_thinking": False},
    }).raise_for_status().json()
    print(result["choices"][0]["message"]["content"])
```
