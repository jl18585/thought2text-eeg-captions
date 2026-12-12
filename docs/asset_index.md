# 现有资产索引与复用状态

更新：2026-11-26。依据是仓库里的记录（`results/`、`metadata/`、各运行的 `summary.json` 和账本）。服务器 `$B2L_ROOT`
上的大文件本次没有重新逐个核对是否仍在；标了“服务器”的条目在使用前由对应脚本自动校验（行序、哈希、划分），校验不过会直接报错。

状态的含义：

| 状态 | 含义 |
|---|---|
| **可直接复用** | 与协议 `b2t_v2` 的设置一致，可以原样作为输入 |
| **可重新计分** | 逐样本输出还在，可在统一评测口径下重算指标，但保留它原来的协议标记 |
| **仅历史诊断** | 划分、描述、提示词或结构与 `b2t_v2` 不同，只能作为动机和对照背景，不能当作新配置的结果 |
| **必须重训** | 想在 `b2t_v2` 下使用就要重新训练 |
| **未运行** | 代码和配置在，结果没有 |

同一个文件名不等于同一个实验：判断能否复用看的是划分哈希、训练用的图像与描述集合、归一化统计、输入特征、软提示个数和提示词。

## 1. 数据与监督信号

| 资产 | 位置 | 状态 | 依据 |
|---|---|---|---|
| sub-01 预处理 EEG（训练 16540×4×63×250，测试 200×80×63×250） | 服务器 `data/raw/things-eeg2/Preprocessed_data_250Hz/sub-01/` | 可直接复用 | 阶段①核对 30 项通过，SHA-256 与发布源一致（`metadata/sub-01/stage1_audit.md`） |
| 条件 ↔ 图片 ↔ 特征行 对应表 | `metadata/sub-01/manifest_{train,test}.csv` | 可直接复用 | 哈希写入协议；`b2t.py check` 核对 |
| 重复平均后的 EEG（`eeg_{train,test}_avg.npy`，全窗口、不做归一化） | 服务器 `data/processed/sub-01/` | 可直接复用 | 与协议的 `time_window: [0, 250]`、`normalize: none` 一致 |
| 概念级划分（15,800 / 740，74 个验证概念） | `splits/train_val_seed2023_concept.json` | 可直接复用 | 哈希 `648b0eef8caa0f2c` / `36f2dd3e18bebdba`；验证、测试概念与训练互不重叠（已测试） |
| 条件级划分 | `splits/train_val_seed2023_condition.json` | 仅历史诊断 | 验证概念在训练里出现过 |
| CLIP ViT-L/14 最终层特征（768 维） | 服务器 `data/features/clip_vitl14_{train,test}.npy` | 可直接复用 | 阶段③；加载时逐行比对文件清单 |
| CLIP 中间层特征（L4…L24 的 patch 平均，1024 维） | 服务器 `data/features/clip_vitl14_l{L}_{train,test}.npy` | 可直接复用（L10、L14 用于改进 A） | `scripts/stage3_extract_clip_layers.py`，2026-11-24 提取 |
| 简短参考描述 `qwen25vl7b_simple`（16,540 + 200 句） | `metadata/captions/` | 可直接复用 | 训练与测试行序和对应表一致（已测试）；生成时给了物体名；未人工逐条核对 |
| 长参考描述 `qwen25vl7b` | `metadata/captions/` | 仅历史诊断 | `b2t_v2` 统一用简短描述 |
| 属性 / 关系探针标注页 | `annotation/` | 未运行（等人工标注） | 不属于 `b2t_v2` 的核心矩阵 |

## 2. 模型权重（都在服务器）

| 资产 | 训练时的条件 | 状态 | 原因 |
|---|---|---|---|
| 阶段④ `v2_40ep`：`contrastive_seed2023_lr2.0e-4`、`mse_seed2023_lr2.0e-4` | 条件级划分，最终层目标 | **必须重训**（历史结果仅作诊断） | 训练集含有概念级验证集里 74 个概念的图片，不能再用这 74 个概念做选模；向量缓存导出时会因划分哈希不符而拒绝 |
| 阶段⑥ `v1_qwen25_7b`、`v2_imgpre_qwen25_7b` 的 Adapter | 条件级划分，长描述，1 个软提示 | 仅历史诊断 | 划分、参考描述、软提示个数都不同 |
| 阶段⑥ `v3s_img_k{1,4,8,16,32}` 图片 Adapter | 条件级划分去掉 100 个概念，简短描述 | **必须重训** | 训练图片里有概念级验证集的概念；提示词也不同（`b2t_v2` 改用 Thought2Text 的 system 提示和指令）。训练指纹不符，自动复用会拒绝 |
| Gate 1 编码器（`nvol_v1`、`nvol_v2_soft_nvol`：时间窗 × 目标层） | 概念级划分，历史配方 | 仅历史诊断；可选地作为“另一套配方”的附加对照 | 划分一致，但配方与 NICE 风格基线差九处以上，不能算作改进 A。`vectors.py` 能读取这种检查点，用时必须单独标明 |
| Gate 2 桥接（Flow、MapHead、NVOL bridge）、Gate 3 单流 / 双流 Adapter | 概念级划分，历史配方 | 仅历史诊断 | 结构不同 |
| `v3_dual`（一个编码器两个输出头） | 条件级划分 | 未运行（代码在 `main`，没有结果入库） | — |

## 3. 逐样本输出与已有结果

| 资产 | 位置 | 状态 | 说明 |
|---|---|---|---|
| 阶段⑤ 检索 `v2_40ep`（200 选 1） | `results/stage5/sub-01/v2_40ep/` | 仅历史诊断 | 路线 A Top-1 17.5% / Top-5 43.5%，路线 B 1.5% / 6.5% |
| 阶段⑧ 逐句结果：`v1_qwen25_7b`、`v2_imgpre_qwen25_7b` | `results/stage8/sub-01/<tag>/per_caption.csv` | 可重新计分（协议 `main_v1`） | 已重算，见 `results/unified/legacy/` |
| 阶段⑧ 逐句结果：`v3s_img_k1`、`v3s_img_k16` | 同上 | 可重新计分（协议 `main_v3s`） | 图片向量输入，不是 EEG 结果 |
| 历史分支测试集评估 `nvol_v3_method4`（13 组 × 200 句） | `results/exp_nvol/sub-01/nvol_v3_method4/test_eval/` | 可重新计分（协议 `nvol_v3`） | 已重算；配对结论与原 `paired_stats.md` 一致 |
| Gate 1–4 验证集结果（`nvol_v1`、`nvol_v1_fix`、`nvol_v2_soft_nvol`、`nvol_v3_method4`） | `results/exp_nvol/sub-01/` | 仅历史诊断 | 动机与失败记录 |
| 课程报告（LaTeX / PDF、5 张图） | `report/brain_to_text_report.*`、`report/figures/` | 仅历史诊断 | 其中“正配双流通过全部显著性检验”与 `paired_stats.md` 不符（只有对打乱对照全面可靠）；由 `report/technical_report.md` 取代 |
| 旧对照表 | `report/reproduction_comparison_table.md` | 仅历史诊断 | 更正见 `docs/reproduction_map.md` 第 6 节 |
| 协议 `b2t_v1`（软提示统一为 16 个、标签路径可选） | `protocol/b2t_protocol_v1_superseded.yaml` | 仅历史诊断 | 在任何实验运行之前被 `b2t_v2` 取代；文件保留，没有对应的结果或权重 |
| 单样本 trace notebook | `notebooks/trace_one_eeg_to_caption.ipynb` | 仅历史诊断 | 追踪的是历史分支的双流系统；新系统用 `scripts/b2t.py trace` |

统一口径重算（`python scripts/b2t.py rescore-legacy`，只用 CPU）核对到的三件事：

1. 用存档的描述重新算 BLEU / ROUGE / METEOR，与存档数值逐句最大相差约 1e-16（8,000 句）。
2. 存档的 CLIPScore 全部等于 2.5 × max(cos, 0)，系数只乘了一次，没有重复缩放。
3. 统一的物体命名定义与存档的 `object_hit` 在 8,000 行里没有一行不同。

## 4. 测试集已经被看过几次

sub-01 的 200 个测试条件在设计过程中被评估过 6 个 tag：

| 时间 | tag | 内容 |
|---|---|---|
| 2026-11-23 | `v2_40ep` | 检索 |
| 2026-11-23 | `v1_qwen25_7b`、`v2_imgpre_qwen25_7b` | 生成 + 评估 |
| 2026-11-24 | `v3s_img_k1`、`v3s_img_k16` | 图片向量生成 + 评估 |
| 2026-11-25 | `nvol_v3_method4` | 检索、桥接、13 组生成、token 遮蔽 |

改进 A（换中间层）和改进 B（图片侧桥接 + 抗噪）的想法本身就是看过这些测试结果之后形成的，所以 `b2t_v2` 在 sub-01 测试集上的结果只能算探索性结果，换 tag 不会让它重新变成干净的保留集。

## 5. 历史名称与 `b2t_v2` 名称的对应

历史结果保留在原目录、原协议标记下，不改名。它们各自相当于 `b2t_v2` 里的哪类系统，见 `docs/reproduction_map.md` 2.3 节；要点是 `v1_qwen25_7b`、`v2_imgpre_qwen25_7b` 都是**无标签**系统（与 `eeg_final_nostage2`、`eeg_final` 同类），不是 Thought2Text 定义的 ONLY_EEG。

分支 `feat/repro-system`（`8430f61`，含 `cc46401`）：已按远程实际状态核对。它只有在无 GPU 机器上用玩具模型做的测量，没有训练过 Adapter，因此没有可复用的权重，也没有属于 `b2t_v2` 的结果；从它移植的只有解码的显式位置处理和复用校验的做法（见 `docs/reproduction_map.md` 第 5 节）。该分支原样保留。

## 6. 入口的调整

- 默认入口：`scripts/run_on_node.sh` 的 `b2t_*` 步骤和 `scripts/b2t.py`（协议 `b2t_v2`；生成与评测要指定组：`B2L_B2T_GROUP=k1|k16` / `--group k1|k16`）。
- 历史入口保留、不删除：阶段①–⑧（`stage1`…`stage8`）仍是数据准备和对齐训练的实现；`gate1_nvol`、`gate2_flow`、`gate3_dual`、`gate4_probe`、`nvol_*` 步骤和 `configs/exp_gate*.yaml` 原样保留，只是不再出现在主流程里，也不需要为本次工作重跑。
