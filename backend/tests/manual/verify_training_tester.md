# LoRA 测试器、训练中样图与训练观测 · 真机验收(非 CI)

前提:含「LoRA 测试」页签、「出图时机」与硬件面板的版本已上线生产机;「模型与目录」里模型、存储、训练环境和独立训练卡
(`NOUS_TRAINING_GPU_UUID`)全部就绪;`NOUS_TRAINING_LORA_ROOT` 指向 ComfyUI 的 LoRA 根目录,其下 `qwen2.1/` 至少有两个
Qwen-Image-2.1 的 LoRA 文件(常规文件,不是符号链接)。
下文 `$DATA` = 生产 `backend/.env` 里的 `NOUS_TRAINING_DATA_DIR`(未设时 `~/.local/share/nous-engine/training`),
`$TOKEN` = 同一文件的 `ADMIN_TOKEN`,`$NOUS_TRAINING_GPU_UUID`、`$NOUS_TRAINING_LORA_ROOT`、`$NOUS_TRAINING_DIFFSYNTH_DIR`
同样从该文件取值后 export。本机跑着 mihomo,curl 回环地址一律带 `--noproxy '*'`。

**起不来的参数**(第 6、7 项):开一个后续小 PR 从 `RunInput` 与界面里删掉它(spec 反目标:界面上不留点了起不来的参数)。
**第 1 项强度 0 的图与底模不一致**:`training_preview.py` 的融合把强度 0 也算进去了,修脚本,别放宽检查标准。
**第 5 项训练因出图失败或中断**:违反反目标「训练中出图失败不得让训练失败」,先关掉该模式(界面只留「训练完成后」)再修 `training_entry.py`。

验收人: 　　　　 日期: 　　　　 部署提交(`git -C <生产检出> rev-parse --short HEAD`): 　　　　

---

## 0. 每项开始前:ComfyUI 没在渲染、推理服务正常(每次开训/测试前都看一次)

```bash
curl -s --noproxy '*' -H "Authorization: Bearer $TOKEN" http://127.0.0.1:8000/api/v1/comfy/health \
  | python3 -c 'import json,sys; print(json.load(sys.stdin).get("running_render"))'   # 期望 None
enginectl status                                                                      # 各单元 active
nvidia-smi --query-gpu=index,uuid,name,memory.used,memory.total --format=csv          # 训练卡外的卡占用不变
```

显存峰值的采集(开训后另开终端):

```bash
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$NOUS_TRAINING_GPU_UUID" -lms 1000 \
  | awk '{ if ($1 > m) m = $1; print m " MiB (peak)" }'
```

两张图逐像素比较(第 1、2 项用):

```bash
cmp_png() {
  "$NOUS_TRAINING_DIFFSYNTH_DIR/.venv/bin/python" - "$1" "$2" <<'PY'
import sys
import numpy as np
from PIL import Image
a, b = (np.asarray(Image.open(path).convert("RGB"), dtype=np.int16) for path in sys.argv[1:3])
print("shape", a.shape, b.shape, "max abs diff", int(np.abs(a - b).max()) if a.shape == b.shape else "n/a")
PY
}
```

## 1. 测试器:训练 checkpoint,强度 0 / 0.5 / 1

步骤:准备一个已完成的普通训练任务(可用 `verify_training_params.md` 第 1 项的任务)。「LoRA 测试」→ LoRA 1 来源选「训练任务」,
选该任务与它的最后一个 checkpoint → 同一提示词、种子 42、768、25 步,强度分别设 0、0.5、1,各点一次「生成对比」(三个测试任务)。

```bash
for id in <强度0 run_id> <强度0.5 run_id> <强度1 run_id>; do cmp_png "$DATA/runs/$id/base.png" "$DATA/runs/$id/lora.png"; done
```

| 记录项 | 结果 |
| --- | --- |
| 三个测试任务都完成,任务行徽标「LoRA 测试」,「最近的测试」里列出所用 LoRA 与强度 | |
| 强度 0:`lora.png` 与 `base.png` 逐像素一致(max abs diff = 0) | |
| 强度 0.5 的 LoRA 效果介于底模与强度 1 之间(肉眼) | |
| 强度 1 的 `lora.png` 与「效果预览」同参数(强度 1)手动对比的 `lora.png` 一致 | |
| 测试期间 ComfyUI 与推理服务不受影响(`0.`) | |
| 备注 | |

## 2. 测试器:LoRA 库文件

步骤:「LoRA 测试」→ LoRA 1 来源选「LoRA 库」,下拉里应列出 `qwen2.1/` 下的文件 → 选一个,强度 1 → 生成对比。
另在 `qwen2.1/` 里建一个符号链接(测完删掉),确认它不出现在下拉里:

```bash
ln -s "$NOUS_TRAINING_LORA_ROOT/qwen2.1/<某文件>.safetensors" "$NOUS_TRAINING_LORA_ROOT/qwen2.1/zz-link.safetensors"
curl -s --noproxy '*' -H "Authorization: Bearer $TOKEN" http://127.0.0.1:8000/api/v1/training/loras | python3 -m json.tool
rm "$NOUS_TRAINING_LORA_ROOT/qwen2.1/zz-link.safetensors"
```

| 记录项 | 结果 |
| --- | --- |
| 下拉列出 `qwen2.1/` 下的常规 `.safetensors` 文件,不含符号链接 `zz-link` | |
| 测试任务完成,LoRA 效果可见 | |
| 备注 | |

## 3. 测试器:两个 LoRA 叠加

步骤:LoRA 1 = 第 1 项的训练 checkpoint(强度 1),「添加 LoRA」,LoRA 2 = 一个库文件(强度 1)→ 生成对比。
再分别只用其中一个各跑一次(同提示词、种子)作对照。

| 记录项 | 结果 |
| --- | --- |
| 叠加任务完成,「最近的测试」列出两个 LoRA 与各自强度 | |
| 叠加图同时带两者的特征,与只用任一个的图都不同(肉眼) | |
| 显存峰值(MiB) | |
| 备注 | |

## 4. 测试器:编辑输入图

步骤:准备一个已完成的编辑训练任务(`verify_training_edit.md` 第 1 项)。「LoRA 测试」→ LoRA 选该任务的 checkpoint →
展开「上传输入图(编辑 LoRA)」,归属选该编辑训练任务,上传与数据集同路数的输入图 → 填一条编辑指令 → 生成对比。

| 记录项 | 结果 |
| --- | --- |
| 上传后列出的文件顺序即输入 1…n | |
| 测试任务完成,底模图与 LoRA 图都基于上传的输入图(肉眼) | |
| 备注 | |

## 5. 训练中样图

### 5a. 普通数据集,每 N 步保存

步骤:同 `verify_training_params.md` 第 1 项的数据集,轮数 2,「每几步保存」设为约总步数的 1/4(得到 4 个左右 `step-N`),
勾选「自动生成样图」、出图时机选「训练中(每次保存 checkpoint 后)」,填 2 条提示词(种子 42、768、25 步)→ 开始。
在「训练记录」里盯着该任务的「训练中样图」网格,另开终端记录显存峰值。完成后再用**同参数但不勾自动样图**跑一个对照任务。

```bash
grep '\[samples\]' "$DATA/runs/<run_id>/train.log"     # 每列一行:底模与每个 checkpoint 的出图耗时
```

| 记录项 | 结果 |
| --- | --- |
| 训练开始前先出现底模列;此后每保存一个 checkpoint,该列两张图随即出现,列头与产物文件名一致 | |
| 进度「已生成 a / b 张」随之增加,未到的格子是占位,不闪烁 | |
| 训练不中断,任务「已完成」,没有另排样图任务 | |
| 每张图耗时(`[samples]` 行里的秒数 ÷ 张数;参考值 768 像素 25 步约 4 s) | |
| 显存峰值(MiB),与对照任务的峰值相比 | |
| 最终 loss 与对照任务量级一致(看两边损失曲线末端) | |
| 点一个 LoRA 格子 → 切到「效果预览」,滑动对比是该提示词的底模图与该 checkpoint 的图 | |
| 备注 | |

### 5b. 编辑数据集

步骤:2 路编辑数据集,轮数 1,勾选「自动生成样图」、出图时机「训练中」,「输入图取自」选快照里的一组,填 1 条编辑指令 → 开始。

| 记录项 | 结果 |
| --- | --- |
| 训练完成,网格完整(底模 + 每个 checkpoint) | |
| 底模图与 LoRA 图都基于所选组的输入(肉眼对照) | |
| 备注 | |

### 5c. 续训任务与 checkpoint 上限

步骤:从 5a 任务的某个 checkpoint 续训(同 Rank),轮数 1,出图时机「训练中」→ 开始。另发起一个会保存 30 个以上 checkpoint 的
训练中样图任务(例如「每几步保存」= 1、素材 × 重复 × 轮数 > 30)。

| 记录项 | 结果 |
| --- | --- |
| 续训任务的网格没有「底模」列,写明「续训任务没有底模样图」,格子点不进对比 | |
| 超过 30 个 checkpoint 的任务发起即被拒,界面顶部显示后端的原因 | |
| 备注 | |

## 6. 优化器 Adam / SGD

步骤:同 `verify_training_params.md` 第 1 项的数据与 1 轮,高级参数里优化器分别选 Adam、SGD,各跑一个最小任务。

```bash
grep -o -- '--customized_optimizer [^ ]*' "$DATA/runs/<run_id>/train.log" || ps -o args= -C python | grep customized_optimizer
```

| 优化器 | 命令行里的类路径 | 成功? | 显存峰值(MiB) | 最终 loss | 备注 |
| --- | --- | --- | --- | --- | --- |
| Adam | `torch.optim.Adam` | | | | |
| SGD | `torch.optim.SGD` | | | | |

## 7. 数据加载线程数

步骤:同上数据与 1 轮,「数据加载线程数」设 4 → 开始。

| 记录项 | 结果 |
| --- | --- |
| 命令行含 `--dataset_num_workers 4`,任务成功 | |
| 耗时,与 `verify_training_params.md` 第 1 项基线相比 | |
| 备注 | |

## 8. 触发词

步骤:数据集里准备四条描述:`a dog`(不含)、`ohwx style`(已含)、`Ohwx style`(大小写不同)、`ohwxian art`
(触发词是更长单词的一部分)。触发词填 `ohwx` → 开始(1 轮即可)。

```bash
python3 -m json.tool "$DATA/runs/<run_id>/metadata.json"
```

| 记录项 | 结果 |
| --- | --- |
| `a dog` 变成 `ohwx, a dog`;`ohwx style` 不重复添加 | |
| `Ohwx style` 变成 `ohwx, Ohwx style`(区分大小写) | |
| `ohwxian art` 不添加(按子串判断,已含) | |
| 数据集页里存的描述没有变 | |
| 触发词填带换行的文本(粘贴)→ 发起被拒,提示不能包含换行或控制字符 | |
| 备注 | |

## 9. 只保留最近 2 个 checkpoint

步骤:轮数 4(不设每 N 步保存,得到 `epoch-0..3`),「只保留最近 N 个 checkpoint」= 2 → 开始。

```bash
ls "$DATA/runs/<run_id>/"*.safetensors
```

| 记录项 | 结果 |
| --- | --- |
| 训练完成后只剩 `epoch-2`、`epoch-3`(含最终权重) | |
| 训练日志 / 后端日志里有被删 checkpoint 的记录 | |
| 「效果预览」的 checkpoint 列表只有留下的两个 | |
| 以被删的 `epoch-0` 为续训起点(构造请求)→ 可读的「不存在」原因,不是 500 | |
| 同时勾选训练中样图时:被删 checkpoint 的样图列仍可看 | |
| 备注 | |

## 10. 硬件面板

步骤:训练进行中打开「训练记录」,对照右侧「硬件」面板与同一时刻的命令行读数:

```bash
nvidia-smi --query-gpu=name,temperature.gpu,utilization.gpu,power.draw,power.limit,memory.used,memory.total \
  --format=csv -i "$NOUS_TRAINING_GPU_UUID"
uptime; nproc; free -m
```

| 记录项 | 结果 |
| --- | --- |
| 卡名、温度、负载、功耗 / 功耗上限、显存与 `nvidia-smi` 一致(允许几秒的采样差) | |
| CPU 负载与 `uptime` 的 1 分钟值一致,核数与 `nproc` 一致 | |
| 内存与 `free -m` 一致 | |
| 有任务在跑时约 2 s 刷新一次,空闲时约 10 s;切到别的浏览器标签后停止请求 | |
| 备注 | |

## 11. 备注与配置视图

步骤:任选一个任务,在「训练记录」的备注框里写多行文字(含引号 `"`、反斜杠 `\`、前后空格),点到框外保存 → 刷新页面。
再展开配置视图。

| 记录项 | 结果 |
| --- | --- |
| 刷新后备注原样显示(换行、引号、反斜杠、前后空格都在) | |
| 超过 4000 字时不保存并提示 | |
| 配置视图的提交参数里素材只有数量,没有逐条明细 | |
| 训练开始后能看到 `training_args.json` 的内容,与命令行一致;排队中的任务显示暂无 | |
| 备注 | |
