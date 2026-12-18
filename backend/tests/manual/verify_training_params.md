# 训练参数与自动样图 · 真机验收(非 CI)

前提:含「高级参数」与「自动样图」的版本已上线生产机;「模型与目录」里模型、存储、训练环境和独立训练卡
(`NOUS_TRAINING_GPU_UUID`)全部就绪;`NOUS_TRAINING_LORA_ROOT` 指向 ComfyUI 的 LoRA 根目录。
下文 `$DATA` = 生产 `backend/.env` 里的 `NOUS_TRAINING_DATA_DIR`(未设时 `~/.local/share/nous-engine/training`),
`$TOKEN` = 同一文件的 `ADMIN_TOKEN`,`$NOUS_TRAINING_GPU_UUID`、`$NOUS_TRAINING_DIFFSYNTH_DIR` 同样从该文件取值后 export。本机跑着 mihomo,curl 回环地址一律带 `--noproxy '*'`。

**第 2 项里起不来的参数**:开一个后续小 PR 从 `RunInput` 与 `AdvancedParams` 里删掉它(spec 反目标:界面上不留点了起不来的参数)。
**第 3 项不一致**:改 `total_steps` 与 `estimateSteps` 两处公式及其测试。
**第 6 项 LoRA 图对不上**:样图脚本的 LoRA 融合或权重恢复有问题,修 `training_sample_sheet.py`,别靠降低检查标准过关。

验收人: 　　　　 日期: 　　　　 部署提交(`git -C <生产检出> rev-parse --short HEAD`): 　　　　

---

## 0. 每项开始前:ComfyUI 没在渲染、推理服务正常(对应第 4 项,每次开训/预览前都看一次)

```bash
curl -s --noproxy '*' -H "Authorization: Bearer $TOKEN" http://127.0.0.1:8000/api/v1/comfy/health \
  | python3 -c 'import json,sys; print(json.load(sys.stdin).get("running_render"))'   # 期望 None
enginectl status                                                                      # 各单元 active
nvidia-smi --query-gpu=index,uuid,name,memory.used,memory.total --format=csv          # 训练卡外的卡占用不变
```

显存峰值与主机内存峰值的采集(开训后另开终端):

```bash
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$NOUS_TRAINING_GPU_UUID" -lms 1000 \
  | awk '{ if ($1 > m) m = $1; print m " MiB (peak)" }'
free -m -s 2 | awk '/^Mem:/ { if ($3 > m) m = $3; print m " MiB host used (peak)" }'
```

## 1. 基线:默认参数、少量素材、1 轮

步骤:选一个少量素材(约 6–10 张)的普通数据集 →「发起训练」→ 高级参数全部保持默认,轮数改 1,不勾自动样图 → 开始。

| 记录项 | 结果 |
| --- | --- |
| 任务完成,产出 `epoch-0.safetensors`(训练器的轮次从 0 起) | |
| 界面「预计步数」 | |
| 显存峰值(MiB) | |
| 耗时(开始于 → 完成) | |
| 命令行与旧任务一致(`ps` 或 `train.log` 开头里没有任何高级参数 flag) | |
| 备注 | |

## 2. 逐个只改一项,各跑一个最小任务(同第 1 项的数据与 1 轮)

每行只改表里那一项,其余保持默认。记录成功与否;失败则贴 `$DATA/runs/<run_id>/train.log` 末尾的报错。

| 改动 | 成功? | 显存峰值(MiB) | 耗时 | 备注 |
| --- | --- | --- | --- | --- |
| 梯度累积 4 | | | | |
| 固定分辨率 768×768 | | | | |
| 最小像素(取一个小于最大像素的值) | | | | |
| 预热步数 0 | | | | |
| 权重衰减 0 | | | | |
| 梯度检查点卸载 | | | | |
| 从第 1 项任务的 checkpoint 续训(同 Rank、同模式) | | | | |

「模型 CPU 卸载」已从界面去掉(生产实测更慢、显存更高,见 `docs/training-studio.md`「高级参数」),本项不再验。

续训另需确认:日志里 `--lora_checkpoint` 指向第 1 项任务的 checkpoint;训练开始时的 loss 明显低于第 1 项开头的 loss。

## 3. 步数口径:梯度累积 4 时 `loss.csv` 的最大 `step` 等于界面的预计步数

训练器每个 dataloader 迭代记一步,梯度累积**不**把步数除以 4。取第 2 项「梯度累积 4」那个任务:

```bash
python3 - <<PY
import csv
rows = list(csv.DictReader(open("$DATA/runs/<run_id>/loss.csv")))
print(max(int(float(r["step"])) for r in rows))
PY
```

| 记录项 | 结果 |
| --- | --- |
| 界面「预计步数」 | |
| `loss.csv` 最大 `step` | |
| 两者相等(不是预计步数的 1/4) | |
| 备注 | |

## 4. 自动样图:3 个 checkpoint × 2 条提示词

步骤:同一数据集,轮数 3(不设每 N 步保存,得到 `epoch-0..2`),勾选「自动生成样图」、出图时机选「训练完成后」,填 2 条提示词(默认种子 42、768、25 步)→ 开始。
训练完成后在「训练记录」选该任务,看「自动样图」区块;期间用 `0.` 的命令确认生产推理与 ComfyUI 正常。

| 记录项 | 结果 |
| --- | --- |
| 训练完成后自动出现样图任务(任务行徽标「样图」),训练任务仍是「已完成」 | |
| 生成中显示「生成中 a/b」,图片逐张出现,格子不闪烁 | |
| 网格完整:2 行 ×(底模 + 3 个 checkpoint)共 8 张,列头为 `epoch-0`…`epoch-2` | |
| 点一个 LoRA 格子 → 切到「效果预览」,滑动对比的两张图是该提示词的底模与该 checkpoint,checkpoint 下拉已预选 | |
| 样图期间 `enginectl status` 各单元 active,ComfyUI 渲染不受影响 | |
| 备注 | |

## 5. 编辑任务的自动样图(输入图取自快照组)

步骤:用 2 路编辑数据集(见 `verify_training_edit.md` 第 1 项的 6 组),轮数 1,勾选「自动生成样图」、出图时机选「训练完成后」,选快照里的一组作输入,填 1–2 条编辑指令 → 开始。

| 记录项 | 结果 |
| --- | --- |
| 样图任务完成,网格完整 | |
| 底模图与 LoRA 图都基于所选组的输入(肉眼对照) | |
| 备注 | |

## 6. 多个 checkpoint 之间权重已恢复,并记录内存峰值

样图脚本逐个 checkpoint 把 LoRA 融合进权重、出完图再还原底模权重。若还原有误,后面的 checkpoint 会叠在前一个之上,
所以拿**最后一个** checkpoint 的样图(前面已经融合、还原过两次)与单独加载它的手动预览比:两者应逐像素一致。

步骤:取第 4 项的训练任务 →「效果预览」→ 选最后一个 checkpoint `epoch-2.safetensors`,提示词、种子、尺寸、步数与自动样图完全相同
(提示词取第 1 条,种子 42、768、25 步,LoRA 强度 1)→「生成底模与 LoRA 对比」。比较手动预览的 `lora.png` 与样图任务的 `epoch-2-p0.png`:

```bash
sha256sum "$DATA/runs/<手动预览 run_id>/lora.png" "$DATA/runs/<样图 run_id>/epoch-2-p0.png"
# 哈希不同时逐像素比(PNG 编码参数不同也会让哈希不同):
"$NOUS_TRAINING_DIFFSYNTH_DIR/.venv/bin/python" - "$DATA/runs/<手动预览 run_id>/lora.png" "$DATA/runs/<样图 run_id>/epoch-2-p0.png" <<'PY'
import sys
import numpy as np
from PIL import Image
a, b = (np.asarray(Image.open(path).convert("RGB"), dtype=np.int16) for path in sys.argv[1:3])
print("shape", a.shape, b.shape, "max abs diff", int(np.abs(a - b).max()) if a.shape == b.shape else "n/a")
PY
```

并在第 4 项样图任务运行期间记录主机内存峰值(`0.` 里的 `free` 命令)。

| 记录项 | 结果 |
| --- | --- |
| `lora.png` 与 `epoch-2-p0.png` 逐像素一致(哈希相同,或 max abs diff = 0;不一致则肉眼对照并说明差异) | |
| 样图任务期间主机内存峰值(MiB) | |
| 备注 | |
