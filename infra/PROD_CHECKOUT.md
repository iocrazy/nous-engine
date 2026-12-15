# 开发、生产程序与数据目录

| 内容 | 位置 |
|---|---|
| 开发源码、独立工作树 | `/media/heygo/program/projects-code/` |
| Nous Engine 生产检出、后端 Python 环境、前端产物 | `/media/heygo/program/apps/nous-engine/server/` |
| vLLM、Basalt、SGLang、SGLang Omni、Strata、ComfyUI 和 TTS 程序 | `/media/heygo/program/apps/nous-engine/runtimes/<engine>/` |
| Engine 自托管部署 runner、hook 和工作区 | `/media/heygo/program/apps/nous-engine/runner/` |
| 模型权重 | `/media/heygo/storage/models/nous/` |
| ComfyUI 用户配置和输入 | `/media/heygo/storage/nous/comfyui/` |
| ComfyUI 输出 | `/media/heygo/storage/output/comfyui/` |

生产后端持有独立的 Git 克隆和 `backend/.env`。开发分支和工作树从开发克隆创建。
独立推理引擎的 `current` 链接指向所选版本。TTS Runner 使用后端 Python 环境，
CosyVoice 和 IndexTTS 的生产源码位于 `runtimes/tts`。

| 运行时 | 用途 | 版本管理 |
|---|---|---|
| vLLM | 对话、Embedding、Rerank、OCR | 引擎库安装正式版 |
| Basalt | Shockem Qwen4 | 引擎库安装官方发行包 |
| SGLang | 可注册的 LLM 适配器 | 引擎库按需安装，当前无独立生产模型登记 |
| SGLang Omni | 常驻 MOSS 转写与说话人分离 | 引擎库和启动准备共用固定版本配方 |
| Strata | Qwen3.8-Flash-Next 按需实例 | 准备已验证版本后，在引擎库启用 |
| ComfyUI | 图像等工作流 | 准备已验证版本后，在引擎库启用 |
| TTS Runner | CosyVoice、IndexTTS、Qwen3-TTS、MOSS-TTS、VoxCPM2 | 随后端依赖部署，模型依赖单独管理 |

## 预备新目录

使用当前已验证的生产配置准备新目录。此阶段的命令只准备文件和依赖。

1. 用 `infra/bootstrap.sh --stage checkout` 建立独立生产克隆。
   从**当前运行的生产后端**复制 `backend/.env` 到新克隆，使用 `install -m 0600`。
   将新环境的 `REPOS_ROOT` 设为 `/media/heygo/program/apps/nous-engine/runtimes/tts`，
   核对已有的 CosyVoice 和 IndexTTS 自定义路径覆盖，再执行 `infra/bootstrap.sh --stage deps`
   和 `infra/bootstrap.sh --stage build`。依赖阶段会验证 vLLM 与 SGLang Omni。
2. 从当前已验证的 ComfyUI 程序目录快照准备新运行环境。

   ```bash
   NOUS_RUNTIME_WHEEL_DIR=/path/to/saved/wheels \
     ./infra/prepare-comfyui-runtime.sh /media/heygo/program/projects-code/github-repos/ComfyUI
   ```

   脚本复制源码和自定义节点，在目标目录重建虚拟环境。对本地 wheel 会复制已验证的安装包。
   临时 wheel 已丢失时，从可信备份或缓存恢复相同版本和 ABI 的文件，并放到
   `NOUS_RUNTIME_WHEEL_DIR`。模型和素材保存在各自的 `storage` 目录。
3. 准备 Strata 与 TTS 源码，再从新生产后端目录选择首个已准备的版本。

   ```bash
   ./infra/prepare-strata-runtime.sh /media/heygo/program/projects-code/github-repos/Strata
   ./infra/prepare-tts-sources.sh /media/heygo/program/projects-code/github-repos
   cd backend
   uv run --no-sync python -m src.services.runtime_setup select-prepared strata
   uv run --no-sync python -m src.services.runtime_setup select-prepared comfyui
   ```

   后续可在引擎库检查并启用已准备的版本。需要区分同一上游版本的两次构建时，预备脚本支持
   `NOUS_RUNTIME_VERSION=vX.Y.Z.postN`。正在运行的 sidecar 持有锁，启用需安排维护窗口。
4. 在当前 ComfyUI 写入暂停后，比较并同步准备期间新增的输入和用户配置。
   核对生产 `extra_model_paths.yaml`、自定义节点依赖、GPU UUID、监听地址及端口。
   ComfyUI 实例继续使用 8888，后端继续使用 8000。

## 维护窗口切换

先暂停自动部署，确认渲染和推理队列空闲，再保存当前单元和配置的备份。经批准后，从新生产克隆安装
systemd 单元，再按部署流程切换后端，并由 Nous Engine 的 ComfyUI 管理入口重启 sidecar。
核实两项服务的进程工作目录、后端健康检查、ComfyUI 内网访问和已有模型加载后再结束窗口。

部署脚本和自动部署会核对后端单元的工作目录。单元仍指向旧位置时，自动部署会在同步代码前停止。
回退时从备份恢复原单元，重新按原目录启动服务。保留旧目录直到切换验收完成。


## Engine 部署 runner

Runner 单独迁移到 `/media/heygo/program/apps/nous-engine/runner`。新安装从该目录的
`runner.tgz` 解包，也可通过 `TGZ_SOURCE` 指定 Engine 自己保管的归档。
现有服务的路径与目标不一致时，安装脚本会在修改登记和 hook 之前停止。

在维护窗口确认 runner 空闲，使用当前目录的 `svc.sh` 停止并卸下旧服务单元。
复制已注册 runner 的程序和注册状态到新目录，保留凭据文件的权限。先确认旧单元已卸下，
再从新目录按安装脚本重建单元和绝对路径 hook，沿用同一个 GitHub runner 注册和专用标签。
核对服务工作目录、GitHub Online 状态以及现有 job-started 闸门后，重新允许部署。
旧目录和兼容软链接保留到回退窗口结束。

### Basalt 启动参数

首次部署支持上下文和显存预留的版本前，在已审核的检出目录中由管理员更新控制脚本一次。

```bash
sudo install -m 0755 -o root -g root infra/systemd/basalt-control /usr/local/lib/nous-engine/basalt-control
```

脚本兼容两参数启动命令，无需修改 sudoers。之后在模型库右键模型，打开启动参数即可调整。保存并应用会重新加载已加载的空闲模型，未加载的模型在下次启动时读取参数。
