# MOSS Image、Qwen Image 2.1 与 OLDX

来源为 ComfyUI 画布 `nous-MossImage_QwenImage2.1_含OLDX.json`，现名 `nous-MossImage_QwenImage2.1_all_in_one.json`。在原服务 `nous-qwen21-all-in-one` 上更新模板和映射，原有服务 ID、API 路径和授权继续使用。Playground 默认选择 MOSS Image。API 默认功能是 `text`，默认模型是 `qwen-image-2.1-turbo`。

| `input_mode` | 模型 | 行为 |
| --- | --- | --- |
| `text` + `model: "moss-image"` | MOSS Image | 可调画幅、像素、采样和风格 LoRA，默认依次为观澜 1.0、FeverDream 0.5、TJFilmMossV2 0.7（关闭） |
| `text` + `model: "qwen-image-2.1-turbo"` | Qwen Image 2.1 Turbo | 文生图 |
| `reference` | Qwen Image 2.1 Turbo 或 MOSS Image | 根据参考图反推。用 `model: "qwen-image-2.1-turbo"`（默认）或 `"moss-image"` 选择再生图模型 |
| `edit` | Qwen Image 2.1 Turbo | 最多上传六张参考图 |
| `oldx` | Qwen Image 2.1 | 人物源图提供身份，姿势与场景参考提供构图、姿势和光线 |
| `character_card` | Qwen Image 2.1 | 上传人物源图，使用 ComfyUI 中固定的资产卡作为版式参考 |
| `outpaint` | Qwen Image 2.1 Turbo | 按四边扩展原图，可选提示词 |
| `remove` | Qwen Image 2.1 Turbo | 白色遮罩标记要移除的区域，可附加提示词 |
| `upscale` | SeedVR2 | 直接放大原图 |

文生图和图片反推共用 `model`。其余功能由 `input_mode` 决定运行模型。最终输出字段为 `image_url`。处理模式可选用 SeedVR2 放大结果。额外参考图留空时由桥剪掉各自的预处理支路。

## MOSS 画幅

`moss_aspect_ratio` 默认为 `原始比例`。图片反推使用主图宽高比，文字生图回落到 16:9。
`moss_megapixels` 控制面积，默认 2 MP。宽高分别就近取整到 16 的倍数，画幅可能有轻微误差。
仍支持原有八种固定画幅。选择 `自定义宽高` 时使用 `moss_width` 和 `moss_height`，按 32 的倍数取整。

对现有模板执行 `./upgrade.sh --preview-ratio` 可预览画幅迁移。预览按旧映射检查，
只应提示 `moss_aspect_ratio` 和 `moss_megapixels` 需要重新绑定。
`./upgrade.sh --apply-ratio` 同时更新工作流和字段映射，保留其他节点、模型连接器和 LoRA。
已迁移的模板无需重复应用。运行环境需要 GoohaiRatioAndResolution 和 CR String To Combo 节点。

## 原位更新

对已注册的 MOSS/Qwen/OLDX 模板，可用 `./upgrade.sh --preview-model` 检查模型路由更新，再用 `./upgrade.sh --apply-model` 应用。操作使用模板版本号并保留当前模板和映射的快照。

已有服务可用 `./upgrade.sh --preview-loras` 预览迁移，再用
`./upgrade.sh --apply-loras` 更新当前工作流和映射。迁移沿用当前连线和默认值，将
各分支串联的固定槽合并成一个 Power LoRA Loader。应用前会备份当前模板。

API 使用 `qwen_loras`、`moss_loras`、`edit_loras`、`oldx_loras` 四个列表。
每项包含 `lora`（本机文件名）、`on`（启用开关）、`strength`（强度）。
省略列表会使用默认配置，传空列表会清空该分支的 LoRA。固定槽位请求会返回 422。
Qwen 生图、Qwen 编辑和 OLDX 只加载 `qwen2.1/` 下的 LoRA，MOSS 只加载 `moss/` 下的 LoRA。

依照仓库流程部署新版 Playground 后，在现有 ComfyUI sidecar 保留人物资产卡。通过 `CHARACTER_ASSET` 指定相对于 sidecar `input/` 的文件名。模板附件中的默认文件仅用于构建和验证。

```bash
export CHARACTER_ASSET=use-case-design.webp
./upgrade.sh --preview
./upgrade.sh --apply
```

脚本从环境读取 `ADMIN_TOKEN`，确认本机 sidecar 可访问人物资产卡，并在应用前备份当前模板和映射。工作流、画布布局和字段映射在一次请求里更新。

## 重新转换

准备原画布 JSON 及其所有分支启用后的 API 格式导出。可复制原画布文件，把节点的 `mode` 都设为 `0` 后使用 `../upscale/convert.cjs` 转换该副本。生成运行工作流、字段契约和画布坐标时，把原始画布作为第二个参数。

```bash
python3 build_template.py all-enabled.api.json original-canvas.json
```
