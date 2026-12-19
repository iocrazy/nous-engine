# Drama 3 放进 ComfyUI 托管

Fish Audio Drama 3 有两条加载路径,同一时刻只用一条(一份 43 GiB,两份装不下同一张卡):

| | 引擎直连(`fishaudio_drama3`) | ComfyUI 托管(本文) |
|---|---|---|
| 谁管显存 | 人在模型页手动加载 / 卸载,闲置 1 小时自动卸;和 WeMM-Video 同时在卡上(合计超过 47.6 GiB)时,闲着的那个会为 ComfyUI 渲染卸载;单独在卡上不会 | ComfyUI 的显存管理:别的任务要显存时自动让位,语音再来时自动回来 |
| 让位代价 | 直接卸载,要用得人在模型页重新加载(约 40 秒) | 挪去内存约 17 秒、挪回约 5 秒;内存不够时直接释放,下次从硬盘加载约 15–40 秒 |
| 排队 | 自己一条队 | 和出图、出视频同一条队 |
| 流式输出 | 服务端支持 | 不支持 |

节点在 `comfy_nodes/nous_drama3/`,ComfyUI 里叫 **Drama 3 Speak (nous)**(`NousDrama3Speak`)。

## 安装

1. `./infra/install-drama3-comfy-node.sh`(用 ComfyUI 的服务用户跑)。它只补装 ComfyUI 环境里没有的 21 个包
   (`--no-deps`,装完核对 torch / transformers / numpy / pydantic / tokenizers 的版本没变),再把节点拷进
   `custom_nodes/`。
2. `sudo ./infra/systemd/install.sh` 让单元带上 `--disable-cuda-malloc` 和两个环境变量
   (`NOUS_FISH_SPEECH_DIR`、`NOUS_DRAMA3_MODEL_DIR`)。
3. `enginectl restart comfyui`(先确认没有渲染在跑)。

换 ComfyUI 运行版本(`prepare-comfyui-runtime.sh <源目录>`)时,节点跟着 `custom_nodes/` 一起拷过去,依赖由
`rebuild-runtime-venv.sh` 按源环境的 `pip freeze` 原样重装,不用重跑第 1 步。只有新运行目录不是从装过节点的目录
拷出来的(比如全新装一份 ComfyUI)才要重跑。

## 三条必须知道的事

- **ComfyUI 必须带 `--disable-cuda-malloc`**。Drama 3 的 FP8 Triton 内核读不了默认分配器(cudaMallocAsync)
  分出来的显存指针,预热时**整个 ComfyUI 进程 abort**(不是节点报错)。2026-12-18 实测换掉后 Qwen Image 2.1
  文生图热态仍是 11.0 秒、显存峰值不变。
  节点自己会检查:分配器不对就直接报错、不加载,ComfyUI 进程不受影响。
- **让位时放内存还是直接释放,看当时的可用内存**。放内存要占约 40 GiB;放了之后可用内存会低于
  `NOUS_DRAMA3_RAM_HEADROOM_GB`(默认 24)就改成直接释放。这台机器平时可用 55–60 GiB,所以多数时候是直接释放 ——
  2026-12-18 强行放内存时可用内存一度掉到 15 GiB,GPU 0 上的常驻模型和它共用这些内存。
- **挪去内存再挪回之后,同一个种子出的音频和之前不同**(之后每次又稳定一致)。原因没查清;直接释放再从硬盘加载
  没有这个现象。

## 节点里绕开的三处不兼容

都是「同一份 Drama 3 代码,在 ComfyUI 的环境里跑」才有的,升级 ComfyUI 或 fish-speech 后先看这三处:

- 模型把一步解码录成固定显存地址的 CUDA graph;搬动权重之前必须丢掉(`decode_graphs = None`),否则回放时
  非法访问显存(Xid 31)。
- 读参考音不能用 fish-speech 自己的 `torchaudio.load`(torchaudio 2.9+ 要 torchcodec,ComfyUI 没装),也不能用
  soundfile 的内存读取(cffi 回调在 ComfyUI 进程里因 libffi 版本不一致而失败)。节点按文件路径读,把解码好的
  波形直接交给模型。
- OmegaConf 的 `eval` 解析器名被别的自定义节点先注册了,加载前先清掉。

## 从 `nous-tts-all-in-one` 走这条路

不用配置:引擎里没有加载 Drama 3、而 ComfyUI 里有这个节点时,服务自动把请求交给 ComfyUI(`services/tts_comfy.py`)。
参考音按内容取名上传到 ComfyUI 的输入目录(同一段只留一份),图里只有这一个节点,经桥的 `render_serialized`
提交 —— 和出图同一把渲染信号量、同样可取消、同样算进「ComfyUI 正在渲染」。想回到引擎独占,在模型页加载它即可 —— 引擎会先等渲染结束、请 ComfyUI 释放显存(连同这份 Drama 3),不用手动腾。

## 参考音

- 界面里用:接一个 AUDIO 输入 + `reference_text`(逐字稿)。
- API 用:`references` 填 JSON,`[{"file": "<输入目录里的文件名>", "text": "逐字稿", "speaker": 1}]`,`speaker` 可省
  (多角色时指明这段参考音属于哪个角色)。文件名只能是输入目录里的裸文件名。

## 验证

2026-12-18 线上切换后在生产 ComfyUI 上验证过:朗读、克隆、整段对白,以及和 `nous-qwen21-all-in-one` 交替运行
(出图 26–29 秒不变;出图后的下一条语音在显存够时 3.6 秒,被让位后 16–27 秒)。

此前的验证都在一份独立的 ComfyUI 副本上做(单独端口),非 CI:朗读、参考音克隆、整段生成的多角色对白、
非法参考文件被拒、与 Qwen 文生图交替运行、两种让位方式。不依赖 ComfyUI 的决定(内存水位、参考音解析)由
`backend/tests/test_drama3_comfy_node.py` 覆盖。
