# 编辑数据集与编辑 LoRA · 真机验收(非 CI)

前提:含编辑数据集的版本已上线生产机;「模型与目录」里模型、存储、训练环境和独立训练卡
(`NOUS_TRAINING_GPU_UUID`)全部就绪;`NOUS_TRAINING_LORA_ROOT` 指向 ComfyUI 的 LoRA 根目录。
下文 `$DATA` = 生产 `backend/.env` 里的 `NOUS_TRAINING_DATA_DIR`(未设时 `~/.local/share/nous-engine/training`),
`$TOKEN` = 同一文件的 `ADMIN_TOKEN`,`$NOUS_TRAINING_GPU_UUID`、`$NOUS_TRAINING_LORA_ROOT` 同样从该文件取值后 export。本机跑着 mihomo,curl 回环地址一律带 `--noproxy '*'`。

**第 1 项不通过时不要在代码里绕**:回到 spec
`docs/superpowers/specs/2026-12-17-training-studio-dataset-and-training-design.md`「二 · 训练」改 metadata 写法,
再改计划 `2026-12-17-training-2-edit-dataset` 的 Task 3。

验收人: 　　　　 日期: 　　　　 部署提交(`git -C <生产检出> rev-parse --short HEAD`): 　　　　

---

## 0. 每项开始前:ComfyUI 没在渲染、推理服务正常(对应清单第 4 项,每次开训/预览前都看一次)

```bash
curl -s --noproxy '*' -H "Authorization: Bearer $TOKEN" http://127.0.0.1:8000/api/v1/comfy/health \
  | python3 -c 'import json,sys; print(json.load(sys.stdin).get("running_render"))'   # 期望 None
enginectl status                                                                      # 各单元 active
nvidia-smi --query-gpu=index,uuid,name,memory.used,memory.total --format=csv          # 训练卡外的卡占用不变
```

## 1. 2 路编辑数据集,6 组,跑 1 轮

步骤:

1. 「数据集」→ 新建,模式选「编辑」;添加 2 个输入分类。
2. 准备 6 组:`1_end.png` / `1_start_1.jpg` / `1_start_2.png` … `6_*`;用「导入文件夹」(子目录
   `output/`、`input_1/`、`input_2/`)或各列头上传;输出图都写上编辑指令(可用「AI 反推」)。
3. 确认 6 组都没有红色标记,全选 →「训练数据集 →」→「发起训练」,在「高级参数」里把训练轮数改 1(重复保持 1)。
4. 确认表单标题为「Qwen-Image-2.1 · 编辑 LoRA」,6 行「输入 1 输入 2 → 目标」,「预计 6 步」;开始训练。另开终端记显存峰值:

   ```bash
   nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$NOUS_TRAINING_GPU_UUID" -lms 1000 \
     | awk '{ if ($1 > m) m = $1; print m " MiB (peak)" }'
   ```
5. 训练记录:状态、日志、Loss;metadata 与训练器是否接受列表:

   ```bash
   python3 -m json.tool "$DATA/runs/<run_id>/metadata.json" | head -20   # 每行 edit_image 是 2 项的列表
   grep -iE "error|traceback|edit_image" "$DATA/runs/<run_id>/train.log" | head
   ```

| 记录项 | 结果 |
| --- | --- |
| 训练器接受列表形式的 `edit_image`(无报错、`$DATA/runs/<run_id>/` 下产出 `epoch-*.safetensors`) | |
| 训练器把列表里的各个 `edit_image` 路径按数据集目录(`--dataset_base_path`)解析(日志里没有找不到文件的报错;如能看到实际打开的路径,记下来) | |
| 显存峰值(MiB) | |
| 耗时(开始于 → 完成,训练记录里看) | |
| 训练记录任务行的徽标显示「编辑」 | |
| 备注 | |

## 2. 用快照里的一组做预览

步骤:「效果预览」→ 选第 1 项的任务 → 选 checkpoint →「输入图」下拉选一组(例如 `组 1`)→ 填对比提示词
(用该组输出图的编辑指令)→「生成底模与 LoRA 对比」。未选输入图时按钮应禁用并写明「先选择样本组或上传输入图」。

| 记录项 | 结果 |
| --- | --- |
| 底模图生成(`/preview/base` 可打开) | |
| LoRA 图生成(`/preview/lora` 可打开) | |
| 两图都基于所选组的输入(肉眼对照) | |
| LoRA 相对底模有可见的编辑效果 | |
| 耗时 | |

## 3. 发布到 `qwen2.1/`,在目标 ComfyUI 编辑工作流里加载

步骤:在第 2 项的预览上「发布 LoRA」(文件名占位建议以 `-edit` 结尾,如 `verify-edit`)→ 确认提示
「ComfyUI 已列出该 LoRA」→ 在目标 ComfyUI 的 Qwen-Image-2.1 编辑工作流里加载 `qwen2.1/<名字>.safetensors`,
用第 2 项同一组输入、同一提示词和种子出图。

```bash
ls -l "$NOUS_TRAINING_LORA_ROOT/qwen2.1/<名字>.safetensors"
```

| 记录项 | 结果 |
| --- | --- |
| 发布成功、ComfyUI 列出该 LoRA | |
| 工作流加载无报错 | |
| 加载后编辑效果生效(与第 2 项 LoRA 图一致方向) | |
| 所用工作流 / 服务名 | |

## 4. 验收期间 ComfyUI 没在渲染、推理服务正常

每次开训、预览前按第 0 节检查;验收结束后再查一次。

| 记录项 | 结果 |
| --- | --- |
| 第 1 项开训前 `running_render` 为空 | |
| 第 2 项预览前 `running_render` 为空 | |
| 验收期间推理服务调用正常(例如 `/v1/models` 列出常驻模型、一次 chat 调用成功) | |
| 验收结束后 `enginectl status` 全部 active,非训练卡显存占用与开始时一致 | |

## 5. 上传透明(RGBA)PNG 作为预览输入

步骤:准备一张带透明通道的 PNG(`python3 -c "from PIL import Image; Image.new('RGBA',(768,768),(255,0,0,0)).save('/tmp/rgba.png')"`
或任意抠图结果)→「效果预览」选第 1 项任务 →「上传输入图」选它(该任务是 2 路输入:RGBA PNG 作输入 1,再配一张普通图作输入 2,一次选 2 张)→
界面列出已上传文件名 →「生成底模与 LoRA 对比」。

| 记录项 | 结果 |
| --- | --- |
| 上传成功(得到 token,界面列出文件名) | |
| 预览任务完成、两图生成(失败则贴 `$DATA/runs/<预览 run_id>/train.log` 里的错误) | |
| 透明区域在输出里的表现(黑底 / 白底 / 异常) | |
| 备注 | |

## 6. 重试失败的预览

步骤:找一个失败(或已取消)的预览任务 —— 第 5 项失败的那条,或在第 2 项的任务上发起一次预览、排队时「取消训练」。
在「训练记录」选中它 →「使用原快照重试」→ 等新任务结束。

```bash
curl -s --noproxy '*' -H "Authorization: Bearer $TOKEN" http://127.0.0.1:8000/api/v1/training/runs/<新预览 run_id> \
  | python3 -c 'import json,sys; r=json.load(sys.stdin); print(r["status"], r["source_run"], r.get("error"))'
```

| 记录项 | 结果 |
| --- | --- |
| 重试得到的新预览任务跑完(状态 completed,底模与 LoRA 两图可打开;失败则贴错误) | |
| 新任务的 `source_run` 是原训练任务的 id(不是被重试的那条预览) | |
| 编辑预览重试后用的仍是原来的输入图(肉眼对照) | |
| 备注 | |
