# 开发、生产程序与数据目录

| 内容 | 位置 |
|---|---|
| 开发源码、独立工作树 | `/media/heygo/program/projects-code/` |
| Nous Engine 生产检出、后端 Python 环境、前端产物 | `/media/heygo/program/apps/nous-engine/server/` |
| vLLM、Basalt、ComfyUI 运行环境 | `/media/heygo/program/apps/nous-engine/runtimes/<engine>/` |
| 模型权重 | `/media/heygo/storage/models/nous/` |
| ComfyUI 用户配置和输入 | `/media/heygo/storage/nous/comfyui/` |
| ComfyUI 输出 | `/media/heygo/storage/output/comfyui/` |

生产后端持有独立的 Git 克隆和 `backend/.env`。开发分支和工作树从开发克隆创建。
vLLM 和 Basalt 的已选版本通过各自的 `current` 链接指向相应的版本目录。
ComfyUI 有独立的 systemd 单元、Python 环境和自定义节点目录。

## 预备新目录

使用当前已验证的生产配置准备新目录。此阶段的命令只准备文件和依赖。

1. 用 `infra/bootstrap.sh --stage checkout` 建立独立生产克隆。
   从**当前运行的生产后端**复制 `backend/.env` 到新克隆，使用 `install -m 0600`。
   从新生产克隆执行 `infra/bootstrap.sh --stage deps` 和 `infra/bootstrap.sh --stage build`。
2. 从当前已验证的 ComfyUI 程序目录快照准备新运行环境。

   ```bash
   NOUS_COMFY_WHEEL_DIR=/path/to/saved/wheels \
     ./infra/prepare-comfyui-runtime.sh /media/heygo/program/projects-code/github-repos/ComfyUI
   ```

   脚本复制源码和自定义节点，在目标目录重建虚拟环境。对本地 wheel 会复制已验证的安装包。
   临时 wheel 已丢失时，从可信备份或缓存恢复相同版本和 ABI 的文件，并放到
   `NOUS_COMFY_WHEEL_DIR`。模型和素材保存在各自的 `storage` 目录。
3. 在当前 ComfyUI 写入暂停后，比较并同步准备期间新增的输入和用户配置。
   核对生产 `extra_model_paths.yaml`、自定义节点依赖、GPU UUID、监听地址及端口。
   ComfyUI 实例继续使用 8888，后端继续使用 8000。

## 维护窗口切换

先暂停自动部署，确认渲染和推理队列空闲，再保存当前单元和配置的备份。经批准后，从新生产克隆安装
systemd 单元，再按部署流程切换后端，并由 Nous Engine 的 ComfyUI 管理入口重启 sidecar。
核实两项服务的进程工作目录、后端健康检查、ComfyUI 内网访问和已有模型加载后再结束窗口。

部署脚本和自动部署会核对后端单元的工作目录。单元仍指向旧位置时，自动部署会在同步代码前停止。
回退时从备份恢复原单元，重新按原目录启动服务。保留旧目录直到切换验收完成。
