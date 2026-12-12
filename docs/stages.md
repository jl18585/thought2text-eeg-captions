# 各阶段说明

## ① 数据准备与身份核对

```mermaid
flowchart TD
  D["THINGS-EEG2 Subject 01 数据"] --> E["EEG 数组<br/>每个条件下的脑电记录"]
  D --> M["刺激元数据<br/>条件编号与原始图片 ID"]
  D --> F["图片及特征文件<br/>图片 ID 与 CLIP 特征行号"]
  E --> T["建立对应表<br/>EEG 条件 → 图片 ID → 特征行号"]
  M --> T
  F --> T
  T --> Q{"身份与顺序是否核对一致？"}
  Q -- 否 --> X["查找缺失、重复和错位<br/>修正映射"] --> T
  Q -- 是 --> O["输出核验后的样本清单<br/>后续所有阶段共用"]
```

`python scripts/stage1_build_manifest.py` → `manifest_train.csv`（16540 行）、`manifest_test.csv`（200 行）、`stage1_audit.{json,md}`。

对应表的列：`split, cond_idx, partition, concept_idx, concept, concept_name, img_name, img_relpath, feature_row, eeg_reps`。
`cond_idx` 是 EEG 数组第 0 维的下标；`feature_row` 是 CLIP 特征文件的行号。

核对内容：

| 类别 | 检查 |
|---|---|
| EEG 文件 | 形状 `16540×4×63×250` / `200×80×63×250`；全部为有限数值；没有重复的条件；`ch_names` 63 个且训练/测试一致；`times` 250 个点，记录时间窗起止 |
| 来源 | 文件 SHA-256 与 Hugging Face 列出的一致 |
| 图片 | 训练 1654 概念 × 10 张、测试 200 概念 × 1 张；概念编号连续；文件名前缀与概念一致；无重名；训练/测试概念不重叠 |
| 顺序 | 文件夹排序得到的顺序 == 官方 `image_metadata.npy` 的顺序 |
| 特征 | 阶段③按对应表顺序写特征并保存 `*_files.txt`；阶段④加载时逐行比对，不一致直接报错 |

**sub-01 实际结果（2026-11-22）**：30 项通过、0 失败、3 警告。两个 EEG 文件的 SHA-256 与 Hugging Face 一致；
图片文件夹顺序与官方 `image_metadata.npy` 完全一致。警告有两类：

- 文件里的 `times` 有 300 个点（−0.2 s 到 0.996 s），但数据只有 250 个采样点。数量上正好对应去掉了 50 个刺激前的点，
  所以按 0–0.996 s 理解。这是按点数推断的，文件本身没有写明。
- 下面这条“核对不了的部分”。

**核对不了的部分**：预处理 EEG 文件里没有逐条件的图片 ID，“EEG 第 i 个条件 ↔ 排序后第 i 张图”依据的是 THINGS-EEG2 官方约定（OSF wiki）。
报告里把它标为 ⚠️ WARN。经验性验证放在阶段⑤的打乱/循环移位对照：映射如果错位，检索准确率会掉到随机水平。

## ② EEG 整理与数据划分

`python scripts/stage2_prepare_eeg.py` → `eeg_train_avg.npy`（`16540×1×63×250`）、`eeg_test_avg.npy`（`200×1×63×250`）、`stage2_report.json`。

- 按条件平均重复试次：训练 4 次、测试 80 次。所以结果是条件平均后的识别，不是单试次解码。
- 划分：原训练部分用固定种子 2023 分成 **15800 训练 / 740 验证**；原测试部分 **200 个条件保持独立**，不参与梯度更新和模型选择。
- 划分文件在 git 里：`splits/train_val_seed2023_condition.json`。已存在时只校验、不重新生成。

两种划分方式（`split.mode`）：

| mode | 做法 | 说明 |
|---|---|---|
| `condition`（默认） | 在 16540 个条件上随机抽 740 | 与中期报告一致。验证集的概念在训练集里出现过，比测试集容易 |
| `concept` | 抽 74 个概念，每个 10 张 | 验证集概念训练时没见过，和零样本测试更接近 |

换方式：`--set split.mode=concept`（阶段④同样加这个参数）。

可选 `prepare.normalize=channel_zscore`：只用训练子集的统计量做通道标准化。默认 `none`，与中期报告一致。

## ③ 图片监督信号

**第 1 部分：768 维 CLIP 特征**

`bash slurm/submit.sh stage3_clip` → `clip_vitl14_{train,test}.npy`（768 维，未归一化）+ `*_files.txt` + `clip_vitl14_meta.json`。

用 `openai/clip-vit-large-patch14` 的投影后图像嵌入，CLIP 不训练。测试集每个概念只有 1 张图，所以 200 个候选就是这 200 张图的特征。

**第 2 部分：每张图片一句参考描述**（阶段⑥⑧使用）

```bash
nohup bash scripts/run_on_node.sh cache_vlm captions_trial > ~/b2l_logs/run.log 2>&1 &   # 下载模型，先试 12 张看看
nohup bash scripts/run_on_node.sh captions collect > ~/b2l_logs/run.log 2>&1 &            # 16,740 张，A100 约 27 分钟
```

| 项 | 设置 |
|---|---|
| 模型 | `Qwen/Qwen2.5-VL-7B-Instruct`（Apache-2.0，公开下载），bfloat16，贪心解码，最多 40 个新 token |
| 输入 | 图片（长边缩到 448 像素）+ 数据集里这张图的物体名（如 `air_conditioner` → “air conditioner”，`bat2` → “bat”） |
| 要求 | 一句 8–15 个词的英文描述，以 A / An / Two / Several / Some 开头，必须出现物体名，再写一两个看得见的属性（颜色、材质、形状、环境），不出现 “photo / image” 字样，不读图里的文字 |
| 输出 | `$B2L_ROOT/data/captions/qwen25vl7b_{train,test}.csv`，行顺序与阶段①对应表一致；`collect` 复制到仓库 `metadata/captions/` |
| 续跑 | 原始输出每 10 个 batch 追加写入 `*_raw.jsonl`，会话中断后重新运行会跳过已完成的图片 |

物体名来自数据集标注，所以描述里的物体是对的；属性由模型看图写出，**没有人工逐条核对**。提示词原文在
`src/b2l/caption_utils.py` 的 `CAPTION_PROMPT`。没有 GPU 时可以用 `--template` 生成只含物体名的模板描述
（“A photo of a drum.”），冒烟测试用的就是它。

**第二套：简短描述 `qwen25vl7b_simple`**（2026-11-23 加入；第一套不覆盖）

第一套描述偏长（平均 10.7 个词，会罗列颜色和细节）。第二套只写图片里最主要的几样东西和它们之间的关系，例如
“Three alpacas grazing in the meadow.”、“A glass ashtray on the table.”。

```bash
B2L_CAP_CONFIG=configs/stage3_captions_simple.yaml B2L_CAP_LIMIT=40 B2L_CAP_ALSO='145 397' \
  nohup bash scripts/run_on_node.sh captions_trial > ~/b2l_logs/run.log 2>&1 &          # 试跑，可指定训练集里的某几张
B2L_CAP_CONFIG=configs/stage3_captions_simple.yaml B2L_CAP_NAME=qwen25vl7b_simple \
  nohup bash scripts/run_on_node.sh captions collect caption_gallery publish_pages > ~/b2l_logs/run.log 2>&1 &   # A100 约 31 分钟
```

| 项 | 设置 |
|---|---|
| 模型、输入 | 与第一套相同（Qwen2.5-VL-7B-Instruct、图片 + 物体名、贪心解码），最多 24 个新 token |
| 要求 | 4–9 个词的一句话：说出物体，以及它和图片里另外一两样主要东西的关系（在哪里、谁拿着或在用、在做什么）；以冠词或数量词开头，单句不带逗号，最多一个形容词，不罗列颜色和细节，不写图里的品牌、字母和数字 |
| 再问一次 | 第一次写出来超过 10 个词或带逗号的，用更严格的提示词（5–7 个词）再问一次，只有变短了才采用；两次的原始输出都留在 `*_raw.jsonl` |
| 输出 | `qwen25vl7b_simple_{train,test}.csv`、`qwen25vl7b_simple_meta.json`（含两段提示词原文和统计） |

| | 第一套 | 第二套（简短） |
|---|---|---|
| 平均词数（训练 / 测试） | 10.7 / 10.9 | 7.2 / 7.0 |
| 最长 | 20 以上 | 12（训练）、10（测试） |
| 含物体名（训练 / 测试） | 98.1% / 99.5% | 98.8% / 99.5% |
| 互不相同的句子（训练 16,540 条） | 16,251 | 15,240 |
| 被再问一次的（训练） | — | 2,383 张，其中 2,366 张采用了更短的那句；仍超限 21 张 |

提示词改过几版，取舍记在这里：在提示词里列出开头词（“A”“An”…）会让模型偏向 “An + 硬凑的形容词”；列出关系词（“held by”“hanging from”…）
会让模型把这些词用到不合适的图上（“A spider web held by a tree.”）。最后的版本两样都不列，只给例句。
例句里的两句来自人工给出的样例，所以 “on the table” 这类说法比第一套多（训练集 425 句）。
简短描述同样**没有人工逐条核对**；用它训练或评估要换新的 tag，句子变短后各项文字指标的水平会整体变化，只能和同一套描述下的对照、锚点比较。

文件说明见 [`docs/metrics.md`](metrics.md)。

## ④ 两条 EEG 语义对齐路线

```mermaid
flowchart TD
  X["一批 EEG  B×1×63×250"] --> A1["路线 A：独立 EEG 模型"] & B1["路线 B：独立 EEG 模型"]
  A1 --> A2["TSConv 编码器"] --> A3["展平 1440 → Projector → 768"] --> A4["单位归一化"]
  B1 --> B2["相同结构的 TSConv 编码器"] --> B3["展平 1440 → Projector → 768"] --> B4["单位归一化"]
  C["对应图片的固定 CLIP 特征<br/>768 维，单位归一化"]
  A4 --> LA["A：对称对比损失"]
  C --> LA
  B4 --> LB["B：配对向量 MSE"]
  C --> LB
  LA --> SA["按验证集表现保存模型 A"]
  LB --> SB["按验证集表现保存模型 B"]
```

`bash slurm/submit.sh stage4_both`，或 `python scripts/stage4_train_align.py --config configs/stage4_{contrastive,mse}.yaml`。

| 项 | 设置 |
|---|---|
| 编码器 | TSConv：时间卷积 1×25 → 平均池化 1×51/步长 5 → BN/ELU → 空间卷积 63×1 → BN/ELU/Dropout 0.5 → 1×1 卷积；展平 40×36 = **1440** |
| Projector | Linear 1440→768 → 残差(GELU, Linear 768→768, Dropout 0.5) → LayerNorm |
| 路线 A | 对称对比损失，τ = 0.07 固定，批内其他图片为负样本 |
| 路线 B | 配对向量 MSE（单位向量下等于 (2 − 2cos)/768） |
| 优化 | Adam，β = (0.5, 0.999)，batch 128，最多 40 epochs |
| 学习率 | 按 step 更新：前 2 个 epoch 线性预热，之后余弦衰减到基础学习率的 1%。基础学习率在 1e-4 / 2e-4 / 5e-4 / 1e-3 里按验证集挑选 |
| 监控指标 | 默认 `val_top5`（验证集 740 选 1 的 Top-5），两条路线用同一把尺子 |
| 保存最好的模型 | 监控指标一刷新就立刻写 `best.pt`（先写临时文件再改名，中途被杀也不会留下坏文件）；`last.pt` 每个 epoch 都写 |
| 早停 | 监控指标连续 10 个 epoch 没刷新就停止，但至少训练 15 个 epoch |
| 受控对比 | 两条路线同 seed → 同初始化、同 batch 顺序、同数据划分、同学习率日程、同早停规则，只有损失不同 |

**为什么这样设**

- 20 个 epoch 的首轮结果里，两条路线选中的都是最后一个 epoch，所以把上限提到 40。
- 路线 A 的训练损失一直降而验证损失走平，后期用小学习率可以减少在噪声上的来回摆动，所以用余弦衰减。
- 监控指标选 Top-5 而不是 Top-1：验证集只有 740 个样本，Top-1 每差一个样本就是 0.135 个百分点，抖动太大。
- 耐心值设 10：Top-5 相邻 epoch 之间也会上下波动约 1 个百分点，耐心值太小会被噪声提前叫停。

**学习率搜索**：`bash scripts/run_on_node.sh stage4_sweep select`。每条路线、每个学习率各训练一次，运行名是
`<route>_seed2023_lr<学习率>`；`select` 按各次运行的监控指标为每条路线挑一个，写进
`selected_<tag>.json`（阶段⑤读它）和对比表 `sweep_<tag>.md`。挑选只用验证集。

**记录的指标和文件**见 [`docs/metrics.md`](metrics.md)：逐 step 的学习率/损失/梯度范数，逐 epoch 的两种损失、
Top-1/3/5/10、MRR、排名中位数、训练子集上的同一套指标、向量塌缩指标，以及最好 epoch 的逐样本排名和相似度矩阵。

输出：`$B2L_ROOT/checkpoints/stage4/sub-01/<运行名>/{best,last}.pt`，
`$B2L_ROOT/results/stage4/sub-01/<运行名>/`。checkpoint 里带配置、seed、划分哈希和 git commit。

首轮 20 epoch、固定学习率 2e-4、按各自验证损失选模型的结果保留在 `results/stage4/sub-01/{contrastive,mse}_seed2023/`。

阶段④不读取测试集。

## ⑤ 图像检索评估

```mermaid
flowchart TD
  M["按验证集选定的 EEG 模型"] --> F["前向计算<br/>不更新模型"]
  T["200 个独立测试条件<br/>使用重复平均后的 EEG"] --> F
  F --> Z["200 个单位归一化 EEG 向量"]
  Z --> S["计算 200 × 200 得分矩阵"]
  C["200 个候选图片<br/>存储的 CLIP 向量"] --> S
  S --> R["每一行按得分排序<br/>得到该 EEG 的候选图片排名"]
  R --> K["检查正确图片是否在前 1、前 3、前 5 名"]
  K --> A["Top-1、Top-3、Top-5"]
  K --> E["错误案例<br/>正确图片与高分错误图片"]
  A --> L["记录固定测试结果<br/>不据此反复选择训练设置"]
  E --> L
```

`python scripts/stage5_eval_retrieval.py`（只需要 CPU，几秒钟），或 `bash scripts/run_on_node.sh stage5 collect`。

- **评估哪些模型**：读 `selected_<tag>.json`，每条路线一个，都是只用验证集挑出来的。
- **候选图片向量**：测试集每个概念只有 1 张图，所以 200 个候选就是这 200 张图的 CLIP 向量，单位归一化。
- **得分**：EEG 向量与图片向量的余弦相似度。第 i 行是第 i 个测试条件对 200 张候选图的得分。
- **只评估一次**：每次评估都追加写入 `results/stage5/<subject>/test_evaluations.jsonl`。同一个 tag 已经评估过时脚本会拒绝再跑，
  除非加 `--force`（只在上一次评估本身出错时用）。测试结果不用来挑选训练设置。

除了 Top-1/3/5/10 还记录：

| 内容 | 为什么 |
|---|---|
| MRR、排名中位数/平均数 | 用到全部 200 个样本的排名，比 Top-k 稳定 |
| 95% 置信区间（对测试条件做 bootstrap） | 200 个样本时 Top-1 的不确定性很大，比较模型必须带区间 |
| 打乱配对对照 | 把“哪张图是正确答案”随机打乱 10000 次，得到随机水平的分布和 p 值 |
| 移位对照 | 把配对整体错开 1…199 行各算一次。真实配对应当是唯一的最高点；如果阶段①的对应表整体错位，最高点会出现在别的位移上 |
| 未训练网络对照 | 同样结构、随机初始化的网络，应当在随机水平 |
| 两条路线的配对比较 | 同一批测试条件上的 McNemar 检验和差值的置信区间 |
| 逐条件排名、前 5 个候选及得分 | 错误分析：错成了什么、差多少 |
| 第 1 名选错时它与正确图片的图像相似度 | 区分“错得离谱”和“错成了相近的图片” |
| 200 × 200 得分矩阵 | 以后画热力图、做聚类 |

文件说明见 [`docs/metrics.md`](metrics.md)。

## ⑥ 训练各自的语言适配器

```mermaid
flowchart TD
  E["训练集 EEG"] --> F["冻结的 EEG 编码器 + Projector<br/>阶段④按验证集选出的模型"] --> Z["768 维 EEG 向量（单位长度）"]
  Z --> AD["线性 Adapter 768 → 3584<br/>唯一可训练的部分"] --> SP["1 个 EEG soft prompt 向量"]
  I["固定指令<br/>Describe the image in one sentence."] --> IE["指令的 token 向量"]
  C["参考描述"] --> CT["分词，构造训练目标"]
  SP --> SEQ["训练序列<br/>EEG soft prompt + 指令 + 参考描述"]
  IE --> SEQ
  CT --> SEQ
  SEQ --> LLM["冻结的 LLM（Qwen2.5-7B-Instruct）<br/>预测下一个描述 token"] --> CE["只在描述 token 上算交叉熵"]
  CE --> G["梯度穿过 LLM，只更新 Adapter"] --> SAVE["按验证集表现保存每条路线的 Adapter"]
```

```bash
nohup bash scripts/run_on_node.sh cache_llm stage6 collect > ~/b2l_logs/run.log 2>&1 &   # A100：两条路线共约 33 分钟
# 或者：python scripts/stage6_train_adapter.py --config configs/stage6_adapter.yaml
python scripts/stage6_report.py      # 只用 CPU：按当前的计分规则重算文字指标、重写 comparison.md
```

| 项 | 设置 |
|---|---|
| EEG 侧 | 阶段④ `selected_v2_40ep.json` 里两条路线各自选中的 checkpoint，eval 模式、不算梯度；输出单位长度的 768 维向量 |
| LLM | `Qwen/Qwen2.5-7B-Instruct`（Apache-2.0，公开下载），bfloat16，全部参数 `requires_grad=False`；输入向量 3584 维 |
| Adapter | 一个 `nn.Linear(768, 3584)`，2,756,096 个参数（768×3584 权重 + 3584 偏置），输出就是 1 个 soft prompt 向量 |
| 提示词 | LLM 自带的对话模板：system（模板默认）→ user：`[EEG 向量]Describe the image in one sentence.` → assistant：参考描述 |
| 训练目标 | 参考描述的每个 token 加结尾的 `<|im_end|>`，交叉熵只在这些位置上算；提示词和 EEG 位置不计损失 |
| 优化 | AdamW，lr 2e-4，前 100 步线性预热，之后余弦衰减到 1%；batch 32；最多 5 轮（2,465 步）；梯度范数上限 1.0 |
| 初始化 | 默认初始化后把权重整体乘一个数，让 soft prompt 的初始长度等于 LLM 词向量长度的中位数；偏置置 0 |
| 选模 | 每 250 步在 740 个验证条件上算一次描述交叉熵，刷新最低值就立刻保存 `adapter_best.pt` |
| 早停 | 连续 4 次评估没有刷新就停止，但至少评估 6 次 |
| 受控对比 | 两条路线同一个 LLM、同一句指令、同一批参考描述、同一个 seed（Adapter 初始值和 batch 顺序相同）、同样的预算和选模规则，只有冻结的 EEG 模型不同 |
| 数据 | 只读训练集（15,800）和验证集（740）；测试集的 EEG、特征和描述都不读 |

**每次评估同时算三个对照**（都在验证集上，只做前向计算）：

- **打乱 EEG**：每个样本换成另一个“物体不同”的样本的 EEG 向量。如果损失没有变差，说明 soft prompt 里没有和具体样本有关的信息。
- **平均向量**：所有样本都用训练集 EEG 向量的平均方向。
- **不放 EEG**：提示词里没有 EEG 位置，只有指令（不经过 Adapter，训练前算一次）。

**实现上与流程图等价的两点**

- 冻结的 EEG 模型在 eval 模式下对同一段 EEG 的输出是固定的，所以每条路线先把训练集和验证集的 768 维向量算好一次，训练时直接取用，结果与每一步都重新过一遍 EEG 模型相同。
- “参考描述前缀”用 teacher forcing 实现：整句参考描述一次送入，位置 t 的输出预测第 t+1 个 token。

**这次运行的几点事实（sub-01，tag `v1_qwen25_7b`）**

- 两条路线最好的一次评估都是最后一次（第 2,465 步），停止原因是“达到轮数上限”，早停没有触发。最后三次评估的验证损失变化不到 0.003，
  曲线已经很平，但严格说还没有证明“再训练也不会更好”。
- 学习率只试了 2e-4 这一个值。
- 梯度范数几乎每一步都超过 1.0，所以裁剪一直在起作用。Adam 对梯度的整体缩放不敏感，影响应当很小，但这一点没有单独验证。
- 验证集的 740 个条件是训练集里出现过的概念的新图片；测试集的 200 个条件是全新的概念。所以这里的验证损失衡量的是
  “同一类物体换一张图”，不等于阶段⑦⑧在测试集上的表现。
- 结果和解释见 [`results/README.md`](../results/README.md)。

### ⑥ 的变体：先用图片向量教 Adapter（tag `v2_imgpre_qwen25_7b`）

```bash
B2L_S6_CONFIG=configs/stage6_adapter_imgpre.yaml B2L_TAG=v2_imgpre_qwen25_7b \
  nohup bash scripts/run_on_node.sh stage6 stage7 stage8 collect > ~/b2l_logs/run.log 2>&1 &   # A100：约 65 分钟
python scripts/compare_tags.py results sub-01 v1_qwen25_7b v2_imgpre_qwen25_7b                  # 两组的配对比较（CPU）
```

`adapter.image_pretrain.enabled: true` 时多一步：

1. **图片阶段**：把“冻结的 EEG 模型输出的 768 维向量”换成“这张图片的 CLIP 向量”（单位长度，同一个 768 维空间），
   用完全相同的配方训练一个 Adapter（运行名 `image_clip_vitl14`）。它在验证集上的结果就是“EEG 向量完美时”的上限。
2. **EEG 阶段**：每条路线的 Adapter 不再从随机值开始，而是从图片 Adapter 开始，其余不变。开始训练前先记录
   “图片 Adapter 直接读这条路线的 EEG 向量”是什么效果（`summary.json` 的 `before_training_with_init`）。

阶段⑦对带图片 Adapter 的 tag 多生成一组上限描述：测试图片的 CLIP 向量 → 图片 Adapter（`image_clip_vitl14/test_captions.csv`），
阶段⑧把它作为 `upper:image_vector` 一行一起评估。这一行用到了测试图片的特征，只作参照，不是 EEG 的结果。

### ⑥ 的变体：只用图片向量训练 Adapter（tag `v3s_img_*`，简短描述）

目的：先不管 EEG，看“图片的 CLIP 向量 → Adapter → 冻结的 LLM”这一段本身能做到多好。这是任何 EEG 路线的上限。

```bash
B2L_S6_CONFIG=configs/stage6_image_simple.yaml \
B2L_S6_VARIANTS="v3s_img_k1|adapter.n_soft_tokens=1 v3s_img_k4|adapter.n_soft_tokens=4 v3s_img_k8|adapter.n_soft_tokens=8" \
  nohup bash scripts/run_on_node.sh tests smoke stage6_variants collect > ~/b2l_logs/run.log 2>&1 &
B2L_TAG=<选中的 tag> nohup bash scripts/run_on_node.sh stage7 stage8 collect > ~/b2l_logs/run.log 2>&1 &     # 测试集只对选中的设置评估一次
```

| 项 | 设置 |
|---|---|
| 输入 | 训练图片的 CLIP 向量（单位长度，768 维），不读 EEG；`adapter.routes: []` |
| 参考描述 | 第二套简短描述 `qwen25vl7b_simple` |
| soft prompt 个数 | `adapter.n_soft_tokens`：同一个线性层一次写出 k 个向量（768 → k × 3584），k = 1 就是原来的做法 |
| 没见过的概念开发集 | `adapter.holdout_concepts.n: 100`：按固定 seed 从训练集的 1,654 个概念里拿出 100 个，它们的图片不参与 Adapter 训练。每次评估算这些图片的描述损失（`dev_loss`），训练结束后每个概念取 2 张生成描述（`dev_captions.csv`），统计说对物体的比例 |
| 其余 | LLM、指令、优化器、学习率日程、选模规则（验证集描述损失）都与阶段⑥相同 |

为什么要拿出概念：验证集的图片是训练里见过的概念的新图片，而测试集的 200 个概念在训练里一个都没有。只看验证集的话，
“把见过的概念名背下来”的设置也会显得好。拿出的 100 个概念和测试集一样是没见过的，用它们比较不同设置，测试集就不必用来挑设置。
验证集里有一小部分图片（约 6%）恰好属于被拿出的概念，`val_captions.csv` 的 `concept_heldout` 列标了出来，
`summary.json` 的 `dev_unseen_concepts.val_seen_concepts_only` 是去掉它们之后的数字。

没有 EEG 的 tag 在阶段⑦⑧的处理：阶段⑦把 200 张测试图片的 CLIP 向量送进 Adapter（另有“换成别的图片的向量”和“平均向量”两个对照），
阶段⑧按同样的指标评估，系统名是 `image:real / image:shuffled / image:constant`；参考描述自动用这个 tag 训练时用的那一套。
这些都不是 EEG 的结果。

已跑的设置和结果见 [`results/README.md`](../results/README.md) 最上面一节：比较了 k = 1、4、8、16、32（以及 k = 8 配 3 轮训练），
按“没见过的概念上损失最低”选了 `v3s_img_k16`，测试集只评估了 `v3s_img_k1` 和 `v3s_img_k16` 两次。
汇总表：`python scripts/compare_image_variants.py results sub-01 v3s_img_`；只重写阶段⑦⑧的说明文字（不重新生成、不重新打分）：
`B2L_TAG=<tag> bash scripts/run_on_node.sh stage7_report stage8_report`。

## ⑦ 从 EEG 生成描述

```mermaid
flowchart TD
  E["一个测试条件的 EEG"] --> P["按训练时相同方式整理<br/>重复平均与维度处理"] --> M["选定路线的 EEG 模型<br/>输出 768 维向量"]
  M --> AD["该路线对应的 Adapter"] --> SP["EEG 软提示向量"]
  I["固定描述指令"] --> IE["指令词向量"]
  SP --> X["组合 LLM 输入"]
  IE --> X
  X --> N["LLM 预测下一个 token"] --> Q{"生成结束符<br/>或达到长度限制?"}
  Q -- 是 --> OUT["输出完整描述"]
  Q -- 否 --> APP["把新 token 加入上下文"] --> N
```

```bash
nohup bash scripts/run_on_node.sh tests smoke stage7 collect > ~/b2l_logs/run.log 2>&1 &   # A100：约 5 分钟，其中生成约 1 分钟
# 或者：python scripts/stage7_generate.py --config configs/stage7_generate.yaml
```

| 项 | 设置 |
|---|---|
| 输入 | 200 个测试条件的 EEG，每个条件是 80 次重复的平均，`N×1×63×250`，与阶段⑤用的是同一份（和阶段⑤保存的 EEG 向量逐元素比对，最大差 2.5e-5） |
| EEG 模型、Adapter | 阶段⑥ `adapters.json` 里每条路线选中的那一对；加载前核对两个文件的 SHA-256，核对提示词与阶段⑥逐 token 相同 |
| LLM | 冻结的 Qwen2.5-7B-Instruct，bfloat16，与阶段⑥相同 |
| 解码 | 贪心：每一步取概率最高的 token；生成 `<|im_end|>` 就结束，否则把新 token 接到上下文后面再预测；最多 40 个新 token |
| 实现 | `CaptionLM.greedy_decode`：把图里的循环原样写出来，每一步都把完整上下文重新送入 LLM（不用缓存）。200 条约 30 秒 |
| 对照（同一次运行里顺带生成） | 打乱 EEG：每个条件换成另一个测试条件的 EEG 向量；平均向量：训练集 EEG 向量的平均方向生成的那一句 |
| 不读什么 | 测试集的参考描述和图片特征都不参与生成 |
| 只生成一次 | 同一个 tag 生成后记入 `results/stage7/<subject>/test_generations.jsonl`，再跑会被拒绝（退出码 3），除非加 `--force` |

**需要知道的一点：bfloat16 下贪心解码的结果对实现细节敏感。** 拿前 8 个测试条件和 transformers 自带的 `generate()`（带缓存）对比，
路线 A 有 7 句完全相同，路线 B 只有 4 句相同。两种写法在数学上等价，差别来自 bfloat16 的舍入：当两个候选 token 的概率几乎一样时，
舍入方式不同就会选到不同的词，后面整句都跟着变。路线 B 给不同样本的 soft prompt 几乎一样，这种“几乎打平”的情况更多。
float32 的冒烟测试里两种写法 4 / 4 相同。阶段⑥在验证集上生成时用的是 `generate()`，阶段⑦用的是自己写的循环。

## ⑧ 综合比较：按 Thought2Text 的标准评估生成的描述

评估对象是阶段⑦已经固定下来的测试集描述，这一阶段不生成、不训练。指标和算法照 Thought2Text 公开的评估代码
（[仓库](https://github.com/abhijitmishra/Thought2Text) 的 `eval/metrics_based_evaluation_notebook.ipynb` 和
`eval/GPT4_evaluation_of_EEG_results.ipynb`，MIT 许可）。

```bash
nohup bash scripts/run_on_node.sh eval_setup tests smoke stage8 collect > ~/b2l_logs/run.log 2>&1 &   # A100：约 12 分钟
# 只重算一部分：python scripts/stage8_evaluate.py --parts metrics report
```

| 指标 | 怎么算（与 Thought2Text 相同） |
|---|---|
| BLEU-4、BLEU-1 | `nltk` 的 `corpus_bleu`，每次只算一对句子，按空格切词，平滑方法 4；逐句算完取平均 |
| ROUGE-1 / 2 / L | `rouge` 包的 F 值，逐句取平均 |
| METEOR | `nltk` 的 `single_meteor_score`，句子先用 `word_tokenize` 切词 |
| BERTScore | `bert_score` 包，`lang="en"`（roberta-large），取 F1，不做基线缩放 |
| 流畅度、充分性 | 让语言模型看两句话：给第 2 句（生成的描述）的流畅度打 1–5 分，再给它相对第 1 句（参考描述）的充分性打 1–5 分 |
| 候选句的清理 | 去掉不常见符号、只留第一句，空了就记为 “No response.”（这次 1,600 句没有一句被改动） |

**和 Thought2Text 不一样的地方**

- **评分模型换了**：Thought2Text 用 GPT-4o，这里用本地的 `microsoft/phi-4`（14B，MIT，bfloat16，贪心解码）。
  选它是因为生成描述的是 Qwen2.5-7B、写参考描述的是 Qwen2.5-VL，评分模型最好不是同一家。提示词的任务内容与原版相同，
  措辞是重写的，并在末尾加了“只用 JSON 回答”——本地模型没有结构化输出接口。1,600 个评分全部解析成功。
- **BERTScore 在 CPU 上算**：`bert_score` 包在这台机器的 GPU 上报错（容器里没有 C 编译器，PyTorch 某个需要即时编译的路径走不通），
  在 CPU 上正常，报告的数字来自这个包。代码里另有一份自己写的同算法实现，只在包完全不能用时才启用；
  它和包的结果逐句最多差 0.035，不是精确替代品。
- **多了三样**：CLIPScore（中期计划里有，描述直接对图片，不依赖参考描述；`2.5 × max(cos, 0)`，用阶段③同一个 CLIP）；
  对照组；配对 bootstrap 置信区间。

**评分对象（每组 200 句）**

| 组 | 是什么 | 作用 |
|---|---|---|
| 真实 EEG | 阶段⑦的描述 | 被评估的结果 |
| 打乱 EEG | 同一个 Adapter，但每个条件用的是另一个测试条件的 EEG 向量 | EEG 里和这张图有关的信息贡献了多少 |
| 同一句 | 该路线对“平均 EEG 向量”写出的那一句，200 张图都用它 | 完全不看 EEG、只说一句套话能得多少分 |
| 锚点：别的图片的参考描述 | 通顺但内容无关的句子 | 各指标在“写法相同、内容无关”时的水平 |
| 锚点：参考描述本身 | | 各指标的上限，也检查指标和评分模型是否正常 |

Thought2Text 自己的对照是“只给物体标签”和“物体标签 + 随机向量”；我们的提示词里没有物体标签，对应的是“打乱 EEG”和“同一句”。

输出在 `results/stage8/<subject>/<tag>/`：`final_report.md`（检索 + Adapter + 描述评估的总表）、`metrics_table.md`、
`paired_stats.md`、`per_caption.csv`（每句每个指标）、`judge.csv`（评分模型的原始回答）、`summary.json`。

## 属性 / 关系探查（人工标注进行中）

八个阶段之外的诊断：从现有图片里人工挑出属性清楚或关系明确的样本，分别在图片 CLIP 向量、EEG 输出向量、最终生成的描述
三个位置检查这些信息还在不在。标注页面由 `scripts/probe_make_annotation_page.py` 生成，标注规范见
[`docs/probe_annotation.md`](probe_annotation.md)，导出的标注放在 `metadata/probes/`。三项检查在收到标注后执行。
