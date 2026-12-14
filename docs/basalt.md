# Basalt 托管

在引擎库打开 **运行时管理**，检查 Basalt 的最新正式版本，再点击安装或升级。安装包来自
Basalt 的官方 GitHub Releases。Nous Engine 校验 SHA-256、在独立目录安装 Python 和 CUDA 运行库，
并在成功后切换当前版本。模型运行时持有共享锁，升级前需卸载所有 Basalt 模型。模型卡显示
运行时名称以及已加载实例报告的版本。

## 程序和权重目录

Basalt 和 vLLM 的版本化程序分别放在 `/media/heygo/program/apps/nous-engine/runtimes/basalt`
和 `/media/heygo/program/apps/nous-engine/runtimes/vllm`。运行时的安装目录由
`NOUS_RUNTIME_ROOT` 指定。模型权重位于独立模型库 `/media/heygo/storage/models/nous/llm`。

部署时会为缺少独立 vLLM 环境的主机准备 v0.28.0，并且在重启后端前校验该环境。
引擎库可以从 PyPI 安装后续 vLLM 正式版本。新进程使用所选版本目录，模型卡展示运行版本。

ComfyUI 生产程序及自定义节点可纳入同一目录树的 `runtimes/comfyui`。现有 sidecar
从 `projects-code/github-repos/ComfyUI` 启动，输出写入 `/media/heygo/storage/output/comfyui`。
迁移需要在目标目录重建 Python 环境，保留模型搜索路径和自定义节点，核对 GPU UUID、8888
端口及内网访问。切换由独立的维护窗口完成。

## 首次部署

使用仓库的 systemd 安装流程安装 Basalt 模板单元、受限控制 helper 和首个模型的配置。
已有部署只需由运维安装对应的新文件并执行 daemon-reload。模板单元由引擎库按需启动，
无需开机启用。修改运行时根目录时同步调整 Basalt systemd 模板和控制 helper。修改模型根目录时同步调整实例配置。

首个模型为 Shockem Qwen4-35B-A3B Uncensored NVFP4。实例配置位于
`infra/basalt/qwen4-35b-a3b.json`，对应 `models.d/qwen4_35b_a3b_uncensored_basalt.yaml`。
单卡 GPU 0、8K 上下文、int8 KV，HTTP 仅监听 `127.0.0.1:18081`。
保留显存和模型预算是首次验证的配置值，需在维护窗口测量后调整。
Basalt 需要 Blackwell、适用的 NVIDIA 驱动。参见
[上游平台要求](https://github.com/jesdga95/basalt/tree/v0.7.3#requirements)。

安装运行时后，在模型卡点击加载并发布 API 接入点。手动卸载或空闲到达 TTL 时，Nous Engine
停止该模型的 systemd 实例。查看启动日志可运行
`journalctl -u nous-engine-basalt@qwen4-35b-a3b.service`。

增加模型时，为每份权重配置一个实例 JSON 和一份模型 YAML，使模型别名、端口和 GPU 对应。
实例共享版本化的 Basalt 安装目录。
