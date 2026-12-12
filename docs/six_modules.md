# 六模块说明（协议 `b2t_v2`）

系统边界：输入是被试**观看图片时**记录的头皮 EEG（THINGS-EEG2，sub-01），输出是对所看图片的一句英文描述。这里不涉及自由思想、内心语言、语音，也不是实时单试次解码：测试用的是每张图 80 次呈现的平均。

```
M1 数据与范式 ─→ M2 预处理与监督 ─→ M3 EEG 编码器 ─→ M4 对齐与检索 ─→ [向量缓存] ─→ M5 语言生成 ─→ M6 评测与对照
 (阶段①)          (阶段②③)           (阶段④)          (阶段④⑤)         vectors.py      caption_systems.py   unified_eval.py
```

一套训练框架贯穿始终：M1–M4 沿用原有的阶段①–⑤脚本，只换配置；M5、M6 是统一协议下的一个训练器和一个评测入口，取代原来分散在阶段⑥⑦⑧和历史分支里的三套生成代码（旧代码保留，见 `docs/asset_index.md`）。协议全文在 `protocol/b2t_protocol_v2.yaml`，实验状态在 `docs/experiment_manifest.md`。

定位：**NICE 风格编码与 Thought2Text 核心生成流程的移植和工程整合**，不是任何一篇论文的严格复现（逐项对照见 `docs/reproduction_map.md`）。M5 的实验分两组，组内比较，组间不比：

| 组 | 软提示个数 | tag | 用途 |
|---|---|---|---|
| `k1` | 1 | `b2t_v2_k1` | **论文方法对照**：Thought2Text 的接口（一个投影后的位置）。主复现基线 = 这一组的 `all_final` |
| `k16` | 16 | `b2t_v2_k16` | **工程扩展**：同构的系统换成 16 个软提示；也是改进 A、B 的比较基线 |

k = 1 只让接口更接近原文，不等于严格复现。k1 与 k16 的差别是软提示个数（以及随之变化的 Adapter 参数量），不归因于其他模块。

所有命令在仓库根目录执行；集群上用 `scripts/run_on_node.sh <步骤>` 包一层（带日志和 `STATUS`）。不需要 GPU 的三条：

```bash
python scripts/b2t.py check            # 协议 ↔ 仓库：哈希、划分、概念隔离、描述行序、配置里每个被冻结的设置
python scripts/b2t.py smoke            # 合成数据上把两组的全部实验从 M1 到 M6 跑一遍（几分钟，不下载任何东西）
python scripts/b2t.py rescore-legacy   # 历史逐句结果按统一口径重算，写入 results/unified/legacy/
```

---

## M1 数据与实验范式

| | |
|---|---|
| 目的 | 确定“哪段 EEG 对应哪张图”，并固定训练 / 验证 / 测试的划分 |
| 输入 | 发布方预处理好的 `preprocessed_eeg_{training,test}.npy`、图片目录、官方 `image_metadata.npy` |
| 输出 | `manifest_{train,test}.csv`（条件 → 图片 → 概念 → 特征行号）、划分文件 |
| 张量 | 训练 `(16540, 4, 63, 250)`：条件 × 重复 × 电极 × 采样点；测试 `(200, 80, 63, 250)` |
| 时间轴 | 250 Hz，第 i 个采样点 = 刺激后 i × 4 ms，覆盖 0–996 ms。文件里的 `times` 有 300 个点（含刺激前 50 点），数据已去掉这 50 点 |
| 划分 | 概念级：74 个概念 × 10 张 = 740 张作验证，其余 1,580 个概念、15,800 张训练；测试 200 个概念各 1 张 |
| 入口 | `scripts/stage1_build_manifest.py`、`scripts/stage2_prepare_eeg.py --set split.mode=concept` |
| 验证 | 阶段①核对 30 项（形状、哈希、文件夹顺序 = 官方顺序、概念不重叠）；`tests/test_b2t_eval.py::test_protocol_matches_the_repository` 每次都重查划分哈希、概念隔离和描述行序 |

需要知道的三点：

- **“零样本”只对 EEG 监督成立**：验证和测试的概念没有任何 EEG–图片配对进入训练。CLIP、LLM、写参考描述的模型都可能见过这些概念。
- **训练 4 次平均，测试 80 次平均**。测试信噪比远高于训练，也远高于任何单试次场景；这里的结果是离线、多试次平均条件下的结果。
- “EEG 第 i 个条件 ↔ 排序后第 i 张图”依据的是数据集约定，文件里没有逐条件的图片 ID。经验性验证是检索的移位对照：映射若整体错位，最高点会出现在别的位移上。

## M2 预处理与监督构建

| | |
|---|---|
| 目的 | 把 EEG 整理成编码器的输入，把图片变成监督目标（视觉特征、参考描述） |
| 发布方完成 | 0.1–100 Hz 采集带宽、−0.2…1.0 s 分段、刺激前基线校正、降采样到 250 Hz、63 电极、只用训练数据拟合的多变量噪声归一化、去掉刺激前采样点（依据是发布方仓库的预处理脚本，本仓库没有重跑） |
| 本仓库完成 | 重复试次平均 → `(N, 1, 63, 250)`；不裁时间窗；不做额外归一化 |
| 视觉目标 | 冻结的 CLIP ViT-L/14：最终层投影后嵌入 768 维（`clip_vitl14`）；中间层 = 第 L 个 block 之后 patch token 的平均，1024 维（`clip_vitl14_l10`、`_l14`） |
| 参考描述 | `qwen25vl7b_simple`：Qwen2.5-VL-7B 看图 + **物体名**，写 4–9 个词的一句话；训练与评测用同一套 |
| 入口 | `scripts/stage2_prepare_eeg.py`、`scripts/stage3_extract_clip.py`、`scripts/stage3_extract_clip_layers.py`、`scripts/stage3_make_captions.py` |

边界：

- 主比较里所有系统用同一份平均方式、同一个时间范围、同一种归一化（无）。新方法不同时改预处理。
- 任何统计量只用训练划分拟合。改进 B 的“重中心”用的两个均值都来自训练划分（`tests/test_b2t_eval.py::test_recentering_statistics_and_adapter_training_never_read_test_rows`）。
- 写参考描述的模型拿到了物体名，所以 98.8%（训练）/ 99.5%（测试）的参考描述里有物体名。这让“说对物体”成为一个有定义的指标，也意味着参考描述不是独立的人工标注。
- 测试图片的特征和参考描述只出现在三个地方：声明过的候选图库（检索、标签预测）、名字以 `ref:` 开头的参考系统、评测。被评测的 EEG 推理路径不读它们。

## M3 EEG 编码器

| | |
|---|---|
| 目的 | 一段平均后的 EEG → 视觉特征空间里的一个单位向量 |
| 结构 | TSConv（NICE-EEG）+ 投影层 |
| 张量流 | `(B,1,63,250)` → 时间卷积 1×25 → `(B,40,63,226)` → 平均池化 1×51 步长 5 → `(B,40,63,36)` → 空间卷积 63×1 → `(B,40,1,36)` → 1×1 卷积、展平 → `(B,1440)` → Linear + 残差 + LayerNorm → `(B,D)` → 单位化 |
| 从零训练 | TSConv 与投影层（D = 768 时 1,802,496 个参数） |
| 冻结 | CLIP（只提供目标特征） |
| 入口 | `src/b2l/models/eeg_encoder.py`；训练见 M4 |

- 时间卷积沿时间轴提取 100 ms 左右的波形（25 点 = 100 ms），空间卷积把 63 个电极加权合成 40 个虚拟通道，池化把 226 个时间点压成 36 个。
- 换目标层只改变投影层的输出宽度：D = 1024 时参数是 2,630,912 个，比 D = 768 多 828,416 个（全部在投影层）。比较不同层时主干、训练预算、选模规则都相同，这个参数差是必需的维度适配，报告里写明。
- 空间卷积的权重不等于脑区定位。电极权重混合了源信号、容积传导和噪声抑制，不能据此说“模型用了某个脑区”。

## M4 跨模态对齐与检索

| | |
|---|---|
| 目的 | 让 EEG 向量和它对应图片的特征在同一空间里靠近 |
| 基线 | NICE 风格对比学习，目标 = 最终层 CLIP 特征，固定 τ = 0.07 |
| 对照 | MSE（单位向量间的均方误差）：只作几何诊断，不要求为它训练描述系统 |
| 改进 A | 目标换成中间层（L10、L14），其余不变；只用验证集决定用哪一层 |
| 训练 | Adam，β = (0.5, 0.999)，batch 128，最多 40 轮，余弦日程；学习率在 {1e-4, 2e-4, 5e-4, 1e-3} 里按验证集 Top-5 挑 |
| 输出 | 检查点 → **向量缓存**：训练 / 验证 / 测试的 EEG 向量和同空间的图片特征，带划分哈希和检查点哈希 |

```bash
# GPU。三个目标 × 学习率网格（最终层另加 MSE），每个目标各自按验证集挑一次；已完成的运行会跳过
nohup bash scripts/run_on_node.sh b2t_check b2t_align b2t_vectors collect > ~/b2l_logs/run.log 2>&1 &
# b2t_vectors 做三件事：导出 nice_final、nice_final_mse；按验证集 Top-5 在 l10 / l14 里选 mid，写 layer_selection.json，导出 nice_mid
```

同时报告两类数字（`vectors.geometry_report`，验证集在导出缓存时算，测试集在 M6 统一算一次）：

| 类别 | 指标 | 回答的问题 |
|---|---|---|
| 排名 | Top-1 / Top-5 / MRR，原始余弦与 CSLS 各一份 | 能不能把正确图片排在前面 |
| 几何 | 与自己图片的余弦、EEG 向量两两余弦、均值向量长度、与图片均值方向的余弦 | 向量是不是落在图片特征所在的位置，有没有塌成一个点 |

“排名正确”“位置接近图片分布”“保留了足够写描述的信息”是三件事，互相不能替代：对比学习的向量排名好但位置偏（历史上与正确图片的余弦只有约 0.17），MSE 的向量位置近但几乎塌缩。`tests/test_b2t_eval.py::test_geometry_separates_ranking_from_position_and_collapse` 用构造的例子固定了这个区别。

- 候选集：验证 740 张、测试 200 张，都是被评测划分自己的图片。不同层的余弦数值属于不同空间，不直接比较；跨层只比较“在同一批候选图片里排第几”。
- CSLS 的邻域统计来自被评测的查询和候选本身，是直推式修正，不是无偏估计；它与原始结果并列，不替代原始结果。
- 与 NICE-EEG 原文的差别（batch、轮数、选模、测试候选是图片自身而非概念模板）见 `docs/reproduction_map.md`。

## M5 语言生成与适配

| | |
|---|---|
| 目的 | 视觉空间里的一个向量（来自图片或 EEG）→ 一句描述 |
| Adapter | 一个线性层 `D → k × 3584`：把向量写成 k 个软提示，每个与 LLM 的词向量同宽。D = 768：k = 1 时 2,756,096 个参数，k = 16 时 44,097,536 个；D = 1024、k = 16 时 58,777,600 个 |
| 冻结 | LLM（`Qwen/Qwen2.5-7B-Instruct`，bfloat16）、CLIP、训练好的 EEG 编码器。**只有 Adapter 被训练** |
| 提示词 | system：`You are a helpful assistant.`；user：`[软提示] [标签] Describe this image in one sentence:`（与 Thought2Text 的提示词相同；无标签系统去掉标签一项） |
| 序列 | `[对话模板开头 + system][k 个软提示][（标签）指令 + 助手起始][参考描述 + 结束符]` |
| 损失 | 默认只在参考描述的 token 和结束符上算交叉熵（`train.loss_scope: caption`）。Thought2Text 的代码还把嵌入之后的提示词文本算进损失；这一做法作为可选的敏感性实验（`*_t2tloss`，`loss_scope: prompt_and_caption`） |
| 解码 | 贪心，重复惩罚 1.1（Thought2Text 主推理脚本的取值，只作用于已生成的 token），最多 24 个新 token；所有系统、所有消融用同一种解码 |
| 实现 | 左填充的 KV-cache 批量解码：提示词只编码一次，之后每步只送新 token；位置按每一行的真实 token 计数（显式 `position_ids`），所以批内的一行与单独跑这一行等价；先结束的行之后只喂被屏蔽的填充。保留每步重新编码全部上下文的参照实现，生成验证 / 测试描述时拿前 8 个样本逐句对比，结果写进 `val_generation.json` / `generation.json`。做法移植自 `feat/repro-system`（`8430f61`） |
| 入口 | `src/b2l/caption_systems.py`（训练器、生成器）、`src/b2l/label_path.py`（标签）、`scripts/b2t.py caption --group k1|k16` |

### 主复现基线：`all_final`（标签辅助，Thought2Text 的阶段 2 → 阶段 3）

| 步骤 | 实验 | 输入 | 提示词里的标签 | 训练什么 |
|---|---|---|---|---|
| 阶段 2 | `img_final_label` | 训练图片的 CLIP 最终层特征 | 真标签 | 线性 Adapter，从随机初始化开始 |
| 阶段 3 | `all_final` | 训练集 EEG 向量（NICE 风格编码器，已冻结） | 真标签 | **同一个** Adapter 继续训练 |
| 推理 | `all_final` | 测试 EEG 向量 | **只来自 EEG 的预测标签** | — |

标签路径：

- 推理标签的来源只有一条：`EEG 向量 → 与候选图库里每张图片的特征算余弦 → 最相似的一张（预测图片）→ 这张图片的概念名`。候选图库 = 被评测划分自己的图片（测试 200 张 / 200 个概念，每个概念 1 张，所以“预测图片 → 概念名”是一一对应；验证 740 张 / 74 个概念）。这是“有候选图库”的设定，不是开放词表。
- 测试真标签不进入正常推理：真标签进入任何名字不以 `ref:` 开头的系统都会被 `assert_no_ground_truth` 拦下（`LabelLeakError`）。真标签只出现在训练提示词和明确标注的参考组 `ref:oracle_label`。
- 训练看到的标签全对，推理看到的标签只有一部分对。这个分布差异没有被消除，只能如实报告：每个带标签实验记录验证 / 测试 / 训练图库上的标签准确率，结果按“预测标签对 / 错”分层。
- Thought2Text 的阶段 3 只用分类器预测正确的训练样本。这里默认不筛选（`labels.train_filter: none`），原因见 `docs/reproduction_map.md`；筛选开关（`predicted_correct`）保留，训练图库上的标签准确率每次都记录。

### 四个论文消融：同一个训练好的 `all_final`，只改推理输入

| 组 | 软提示 | 提示词里的标签 | Thought2Text 对应脚本 |
|---|---|---|---|
| `ALL` | EEG 向量 | 预测标签 | `inference.py` |
| `ONLY_OBJ` | 无（软提示位置从提示词里去掉） | 预测标签 | `inference_chance.py` |
| `ONLY_EEG` | EEG 向量 | 无 | `inference_only_eeg.py` |
| `OBJ+RAND_EMB` | 随机向量（`torch.rand` 均匀分布，缩放到单位长度）经同一个 Adapter | 预测标签 | `inference_chance2.py` |

这四组**不是四个模型**：`system_plan` 让一个带标签训练的 Adapter 在一次生成里写出全部四组（`test_captions.csv` 的 `paper_ablation = 1`）。`scripts/b2t.py check` 会核对这一点。

另外两个需要单独训练的系统：

| 实验 | 定义 |
|---|---|
| `all_final_nostage2` | NO_STAGE2：不做图片预训练，Adapter 从随机初始化直接在 EEG 向量上训练；其余与 `all_final` 完全相同 |
| `eeg_final`（及 `img_final`、`eeg_final_nostage2`） | **独立的无标签工程基线**：训练和推理都不带标签。它不是原论文的 ONLY_EEG（那是 `all_final` 推理时去掉标签），报告里始终用“无标签系统 `eeg_final`”这个名字 |

### 论文之外的对照（同一个 `all_final` 一并生成）

| 组 | 软提示 | 标签 | 用来回答 |
|---|---|---|---|
| `ALL:shuffled_vec_fixed_label` | 别的样本的 EEG 向量 | **自己的预测标签不变** | 标签固定时，连续向量还有没有贡献 |
| `ALL:shuffled_joint` | 别的样本的 EEG 向量 | 那个样本的预测标签 | 整体换成别的样本（不能替代上一行） |
| `ALL:constant_mean_fixed_label` | 训练均值向量 | 自己的预测标签 | 同上，用常量向量 |
| `ref:oracle_label` | 真实 EEG 向量 | **真标签** | 参考：标签全对时的表现，不是 EEG 结果 |
| `ref:image_feature` | 所看图片自身的特征 | 预测标签 | 参考：向量换成真图特征时的表现，不是 EEG 结果 |

无标签的 Adapter 生成 `eeg:real`（真实 EEG）、`eeg:shuffled_vec`（打乱 EEG）、`eeg:constant_mean`（常量均值）和 `ref:image_feature`（真图特征参考）。

### 其他系统（只在 k16 组）

| 用途 | 实验 |
|---|---|
| 改进 A：中间层目标 | `img_mid` → `eeg_mid`；`all_final_labelmid`（只换标签来源的编码器） |
| 改进 B：图片侧桥接 / 抗噪 Adapter | `frozen_direct`、`frozen_recenter`、`img_final_noise`、`frozen_noise_direct`、`frozen_noise_recenter` |

```bash
# GPU。先指定组，再按依赖顺序写实验名；每个实验：训练（只读训练 / 验证）→ 验证集描述 → 测试集描述（一次）→ 参考描述 NLL
B2L_B2T_GROUP=k1 B2L_B2T_EXPS="img_final_label all_final all_final_nostage2" \
  nohup bash scripts/run_on_node.sh b2t_caption b2t_eval collect > ~/b2l_logs/run.log 2>&1 &
python scripts/b2t.py caption --group k1 --config configs/b2t/all_final.yaml --parts train   # 只训练；中断后重跑会从 adapter_last.pt 接着训练
```

**权重复用**：只有“训练指纹”逐字段完全相同、且检查点文件的 SHA-256 与记录一致才复用，否则重训。字段：被试、输入向量（哈希）、编码器检查点（哈希）与特征空间、输入类型与变换、划分（方式、种子、大小、两个哈希）、参考描述（哈希）、**初始检查点（哈希）**、**提示词**、标签设置与标签编码器、**损失范围**、**软提示个数**、LLM、**完整训练配方**、随机种子；不含 tag、实验名、解码和评测设置。只是软提示个数或模型名相同不构成复用的理由。复用时把检查点复制过来并在 `summary.json` 里写明 `reused_from` 和核对过的字段；`adapter.reuse_from: <tag>/<实验>` 可以指定来源，任何一项不一致就报错并列出差异，不会悄悄改成重训。四个推理消融本来就共用 `all_final` 的同一个检查点；k1 与 k16 的 Adapter 形状不同，永远不共享。历史协议的权重（条件级划分、另一套描述或提示词）指纹必然不同，不会被复用。逐字段校验的做法移植自 `feat/repro-system`。

两个不要混的 NLL：`ref_nll` 是给定输入时**参考描述**的逐 token 负对数似然（需要参考描述，属于评测侧的诊断）；`gen_nll` 是模型**自己生成的那句话**的负对数似然（按模型自己的概率算，不含重复惩罚）。检查点按验证集 `ref_nll` 选（`val_loss`），但 NLL 最低不等于内容最忠实：历史数据里“所有图都输出同一句话”的 NLL 比真实 EEG 更低。

其他要点：

- 标签让不同样本的提示词长度不同。批内左侧补齐、屏蔽注意力、位置按真实 token 计数；在绝对位置（GPT-2）和旋转位置（Qwen2）两种小模型上验证过：同一行单独跑和放在批里跑，损失与贪心输出一致；KV-cache 解码与参照实现逐 token 一致（k = 1 和 16、ALL / ONLY_OBJ / ONLY_EEG 三种提示词、有的行先结束）；带重复惩罚的解码与 `transformers` 的 `generate(inputs_embeds=…, do_sample=False, repetition_penalty=…)` 逐 token 一致（`tests/test_b2t_padding_real_model.py`）。
- 软提示个数相同不代表 Adapter 容量相同：输入维度不同（768 对 1024）参数量就不同，带标签与否提示词长度也不同。

## M6 评测、对照与追溯

| | |
|---|---|
| 目的 | 所有系统用同一个入口、同一套参考描述、同一个评委、同一种输出格式打分，并按样本 ID 配对比较 |
| 输入 | 各实验的 `test_captions.csv`（生成时写下，评测不改动）、测试参考描述、测试图片的最终层 CLIP 特征 |
| 输出 | 每组一份：`results/b2t/sub-01/b2t_v2_k1/eval/` 和 `…/b2t_v2_k16/eval/`，各含 `per_caption.csv`、`summary.csv`、`tables.md`、`retrieval_geometry.csv`、`summary.json` |
| 入口 | `scripts/b2t.py eval --group k1|k16`；`src/b2l/unified_eval.py` |

```bash
B2L_B2T_GROUP=k1 nohup bash scripts/run_on_node.sh b2t_eval collect > ~/b2l_logs/run.log 2>&1 &     # GPU（评委模型）
B2L_B2T_GROUP=k1 B2L_B2T_EVAL_PARTS="metrics report" bash scripts/run_on_node.sh b2t_eval           # 只重算一部分
python scripts/b2t.py trace --group k1 --experiment all_final --sample-id 0                         # 单个样本从 EEG 到描述的完整轨迹
```

`tables.md` 的结构固定，一组描述只出现在一张表里：

| 小节 | 内容 |
|---|---|
| 推理时放进提示词的标签 | 每个带标签实验的候选图库、检索方式、测试集标签准确率 |
| 论文设置 | 各带标签实验的 `ALL` / `ONLY_OBJ` / `ONLY_EEG` / `OBJ+RAND_EMB`（`all_final_nostage2` 的几行即 NO_STAGE2） |
| 带标签系统的对照 | `ALL:shuffled_vec_fixed_label`、`ALL:shuffled_joint`、`ALL:constant_mean_fixed_label` |
| 无标签系统 | `eeg_final` 等的 `eeg:real`（真实 EEG）、`eeg:shuffled_vec`（打乱 EEG）、`eeg:constant_mean`（常量均值） |
| 参考（不是 EEG 结果） | `ref:oracle_label`、`ref:image_feature`、图片 Adapter 的各组、参考描述锚点 |
| 配对比较 | 协议里列出的、两边都在本组的比较 |
| 按预测标签对 / 错分层 | 带标签实验的每组描述，各拆成两行 |

| 指标 | 定义 |
|---|---|
| BLEU-1/4、ROUGE-1/2/L、METEOR、BERTScore | 与 Thought2Text 公开的评测 notebook 相同的算法，逐句算后平均；候选句先做同样的清理 |
| 流畅度、充分性 | `microsoft/phi-4` 打 1–5 分（原文用 GPT-4o）；未与人工评分对照 |
| CLIPScore | 2.5 × max(cos(描述文本嵌入, 所看图片嵌入), 0)，系数只乘一次；同时保存未缩放的 `clip_cos`，报告里附缩放检查 |
| Cap2Img | 描述的文本嵌入在 200 张测试图片里检索所看的那张：Top-1、Top-5、MRR（原始余弦）和 CSLS 后的 Top-5，分列 |
| Obj named | 严格：概念名的每个词都作为完整单词出现在描述里（小写、按字母数字切词、容忍单复数）。别名：严格命中，或命中 `metadata/obj_aliases.json` 里人工列出的别名。没列出的近义词、上位词一律算没说对 |
| 多样性 | 不同描述的句数、Distinct-1/2、最常见一句的占比 |
| 检索与几何 | 见 M4；测试集只在这里算一次 |

读这些数字时：

- 流畅度高、Distinct 高都不说明描述对。流畅度反映的是 LLM；多样性反映的是输入有变化。
- 文字重合指标对句式很敏感。历史数据里（图片向量、简短描述）一句固定的话拿到过 ROUGE-1 35.4，高于同一套参考描述下各 EEG 系统的 26–31。所以每张表都带“常量一句”“打乱向量”“无关参考描述”三个锚点，结论看差值不看绝对值。
- `ref:image_feature` 是这个 Adapter 和这个 LLM 在图片特征输入下的参考表现，是经验上的参照，不是理论上限。
- 配对 bootstrap 按相同的样本 ID 重采样（1 万次）。测试集每个概念 1 张图，样本即概念；验证集每个概念 10 张，要按概念整组重采样（`paired_bootstrap(..., clusters=...)`）。区间描述的是“这几个固定模型换一批测试图片”的不确定性，不包含换随机种子重训的波动，也不代表其他被试。
- 不同协议的结果不放进同一个比较：`aligned_pair` 遇到协议不同、样本集合不同或参考描述不同会直接报错，表格按协议分块。k1 与 k16 各写各的目录和表，协议里没有任何跨组的配对比较。
- NICE 原协议（候选是每个概念的模板特征）与本项目的统一协议（候选是被评测划分自己的图片）是两套候选图库；本项目只实现后者，两者的分数不放在一起比。

## 运行顺序

| 阶段 | 命令 | 需要 |
|---|---|---|
| 1 | `bash scripts/run_on_node.sh b2t_check b2t_smoke` | CPU |
| 2 | `B2L_B2T_TARGETS=final bash scripts/run_on_node.sh b2t_check b2t_align b2t_vectors b2t_gpu_smoke collect`（最终层对齐 + MSE 对照；真实模型冒烟：k1 带标签的图片预训练 → EEG 适配、无标签，k16 带 / 不带标签，各训练 60 步，只用验证集，记录提前结束、缓存解码对照、显存，输出实测预算） | GPU |
| 3a | `B2L_B2T_GROUP=k1 B2L_B2T_EXPS="img_final_label all_final all_final_nostage2" bash scripts/run_on_node.sh b2t_caption b2t_eval collect` | GPU，**A. k = 1 标签辅助主基线及论文消融**、带标签的 NO_STAGE2 |
| 3b | `B2L_B2T_GROUP=k1 B2L_B2T_EXPS="img_final eeg_final eeg_final_nostage2" … b2t_caption b2t_eval collect` | GPU，**B. 独立无标签工程对照**（含无标签的 NO_STAGE2） |
| 3c（可选） | `B2L_B2T_GROUP=k1 B2L_B2T_EXPS="img_final_label_t2tloss all_final_t2tloss" …` | GPU，损失覆盖范围的敏感性 |
| 4 | `B2L_B2T_GROUP=k16 B2L_B2T_EXPS="img_final_label all_final all_final_nostage2 img_final eeg_final eeg_final_nostage2" …` | GPU，**C. k = 16 工程扩展** |
| 后续（本轮不跑） | `B2L_B2T_GROUP=k16 B2L_B2T_EXPS="img_mid eeg_mid all_final_labelmid" …`（先 `B2L_B2T_TARGETS="l10 l14" … b2t_align b2t_vectors`） | 改进 A |
| 后续（本轮不跑） | `B2L_B2T_GROUP=k16 B2L_B2T_EXPS="frozen_direct frozen_recenter img_final_noise frozen_noise_direct frozen_noise_recenter" …` | 改进 B；之后是稳定性复核 |
| 最后 | `python scripts/b2t.py manifest --write` | CPU |

配置冻结后统一生成和评测：同一个 tag 下每个实验的测试描述只生成一次（账本 `test_generations.jsonl`），再跑会被拒绝；改了系统就换 tag。`b2t_eval` 每次都会把该组已有的全部实验重新汇总，所以分几批跑不影响最后的表。
