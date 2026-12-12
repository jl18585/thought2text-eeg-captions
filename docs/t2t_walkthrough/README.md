# Brain-to-Text（Thought2Text）完整工程讲解案例

本案例以复现 **Thought2Text**（Mishra et al., NAACL Findings 2025, `arXiv:2410.07507v2`）在原数据集 **CVPR2017（40 类 ImageNet-EEG）** 上的完整三阶段系统为主线，按 **8 份核心材料 + 3 条测试样本端到端追踪**组织，用于教学讲解、答辩展示与可复现工程审计。

> **配套核心文件**：
> - 端到端单样本逐层追踪（3 条典型样本）：[`single_sample_trace.md`](single_sample_trace.md)
> - 统一逐样本预测 CSV（全被试 19,870 行）：[`results/t2t/walkthrough/all_predictions_unified.csv`](../../results/t2t/walkthrough/all_predictions_unified.csv)
> - 统一逐样本预测 CSV（单被试 3,900 行；被试 1 取自修正划分后的重跑，见第 7 节）：[`results/t2t/walkthrough/subject_predictions_unified.csv`](../../results/t2t/walkthrough/subject_predictions_unified.csv)
> - 诊断统计与作者锚点重评：[`diagnostics_summary.json`](../../results/t2t/walkthrough/diagnostics_summary.json)、[`author_zip_anchor.md`](../../results/t2t/walkthrough/author_zip_anchor.md)
> - 一键重建脚本：[`scripts/t2t_build_walkthrough_bundle.py`](../../scripts/t2t_build_walkthrough_bundle.py)

---

## 目录（对应 8 份材料）

1. [工程入口说明](#1-工程入口说明)
2. [实验配置与作者设置差异](#2-实验配置与作者设置差异)
3. [数据说明、审计与多模态配对示例](#3-数据说明审计与多模态配对示例)
4. [核心代码与模块连接](#4-核心代码与模块连接)
5. [三阶段训练记录与收敛证据](#5-三阶段训练记录与收敛证据)
6. [全被试评估结果（2 LLM × 5 变体）](#6-全被试评估结果2-llm--5-变体)
7. [单被试评估结果（6 名被试稳定性）](#7-单被试评估结果6-名被试稳定性)
8. [诊断归因与作者参照（事实 vs 推断）](#8-诊断归因与作者参照事实-vs-推断)

---

## 1. 工程入口说明

| 项目 | 信息 |
|---|---|
| GitHub 仓库 | <https://github.com/GITHUB_USER/thought2text-eeg-captions> |
| 复现分支 | `feat/t2t-repro`（与 `main` 分支上的 THINGS-EEG2 流水线完全隔离） |
| 实验运行代码 Commit | `cb5264b`（`Thought2Text resume: continue training from the last finished epoch`） |
| 实验结果入库 Commit | `e9fd9b8`（`Thought2Text author-protocol results: Stage 1, Qwen2.5-7B and Mistral-7B-v0.3 (Phi-4 judge)`） |
| 被试 1 划分修正与重跑 | 代码 `288d775`（`splits.single_split_align=picture`），结果 `9040e47`（tag `t2t_v1_picsplit`），划分审计 [`results/t2t/split_audit.json`](../../results/t2t/split_audit.json) |
| 运行手册与环境约定 | [`README.md`](../../README.md)、[`docs/thought2text_reproduction.md`](../thought2text_reproduction.md)、[`configs/env.sh`](../../configs/env.sh) |
| 验证算力环境 | NYU HPC 单卡 NVIDIA A100 40 GB（代码与单元测试在 CPU 校验，训练/推理/评估在 A100 执行） |

### 最短复现命令（NYU 集群 A100 会话）

```bash
# 1. 拉取分支并激活环境
git fetch origin && git checkout -b feat/t2t-repro origin/feat/t2t-repro
source configs/env.sh && b2l_activate

# 2. 本地自检（57 项 pytest + 合成数据全链路 smoke test，CPU 可跑）
python -m pytest -q
python scripts/t2t_smoke_test.py

# 3. 下载 CVPR2017 预处理数据（EEG + 划分 + 素描图 + GPT-4o 字幕）、缓存 CLIP 与 LLM，并审计
bash scripts/setup/07_download_thought2text.sh all
bash scripts/setup/07_download_thought2text.sh llms

# 4. 完整跑通 author 协议：Stage 1 + 全被试主表(5 变体) + 6 被试 subject-wise + Phi-4 评估 + 收集小文件
#    （支持 T2T_RESUME=1 应对集群会话超时中断，按 epoch / 推理行断点续跑）
T2T_PROTOCOL=author T2T_RESUME=1 T2T_JUDGE=phi4 \
T2T_LLM_CONFIGS="configs/t2t/qwen25_7b_author.yaml configs/t2t/mistral_7b_v03_author.yaml" \
nohup bash scripts/run_on_node.sh t2t_full > ~/b2l_logs/t2t_author.log 2>&1 &
```

---

## 2. 实验配置与作者设置差异

本次完整结果全部在 **`protocol=author`** 下运行，配置文件位于 [`configs/t2t/stage1_author.yaml`](../../configs/t2t/stage1_author.yaml)、[`configs/t2t/mistral_7b_v03_author.yaml`](../../configs/t2t/mistral_7b_v03_author.yaml)、[`configs/t2t/qwen25_7b_author.yaml`](../../configs/t2t/qwen25_7b_author.yaml)、[`configs/t2t/eval.yaml`](../../configs/t2t/eval.yaml)，所有协议开关集中定义在 [`src/b2l/t2t/protocol.py`](../../src/b2l/t2t/protocol.py)。

| 维度 | 本次复现（`protocol=author`） | 作者论文（`arXiv:2410.07507v2`） | 作者官方仓库（`abhijitmishra/Thought2Text`） | 差异说明 |
|---|---|---|---|---|
| 随机种子 | `42` | 提及设 seed | `42` | 完全一致 |
| Stage 1 编码器 | `ChannelNetEncoder`（5,226,970 参数），512 维嵌入 + 40 类线性头 | ChannelNet + 分类器 | 同左 | 完全一致 |
| Stage 1 视觉目标 | `openai/clip-vit-base-patch32`（`_sketch.JPEG` 未归一化 512 维 `image_embeds`） | CLIP ViT-B/32（称素描图可选） | 硬编码加载 `_sketch.JPEG` | 完全一致（预缓存至磁盘，数学等价） |
| Stage 1 优化器与超参 | AdamW，`lr=2e-5`，`bs=16`，`100 epochs`，`wd=0.001`，`warmup=0.3`，`constant` LR，`max_grad_norm=0.3`，`loss=CE+MSE` | 论文 5.2 写 `lr=1e-4`、`0.5*CE+0.5*MSE` | `args.py:74` 默认 `lr=2e-5`、`train_eeg_classifier.py:65` 为 `CE+MSE` | **严格对齐作者代码**（非论文笔误） |
| Stage 2/3 LLM 模型 | `mistralai/Mistral-7B-Instruct-v0.3`、`Qwen/Qwen2.5-7B-Instruct` | Mistral-v0.3、Qwen2.5-7B、LLaMA-3-8B | 同左 | 已跑前两个模型；LLaMA-3-8B 配置已预置（需 gated 权限） |
| LLM 精度与优化器 | **原生 `bfloat16`** + `AdamW`（仅训练 `mm_proj`，LLM 与 EEG 编码器完全冻结） | 提及在 RTX 4060Ti 训练 | `--load_in_8bit --bf16` + `paged_adamw_8bit` | **主要硬件适配差异**：A100 40GB 显存充裕，改用原生 bf16（避免 8-bit 量化噪声） |
| Stage 2/3 超参 | `bs=16` × `grad_accum=4`（有效 batch 64），Stage 2 `5 epochs` + Stage 3 `5 epochs`，`lr=2e-5`，`warmup=0.3`，`constant` LR，`max_grad_norm=0.3`，选末 epoch（`last`） | batch 16，每阶段 5 epochs，`lr=2e-5` | `finetune_llm.py` 同左 | 完全一致 |
| Stage 3 样本筛选 | 启用 `Filter`（仅保留 Stage 1 分类正确样本），且提取时 `eeg_encoder` 维持 `train()` 态 | 论文未提及 | `datautils.py:248-278` + `finetune_llm.py:166` | **严格对齐作者代码** |
| 提示词与损失范围 | System `"You are a helpful assistant."` + User `"<image> <label_string> Describe this image in one sentence:"`；**全序列算 CE 损失**（仅 `<image>` 与 pad 为 `-100`）；复现 `eos==pad` 截断与推理 `suffix.strip()` | 论文 4.2 声称仅对描述 token 算损失，提示词无 `"image"` | `datautils.py:132` + `model.py:241-298` + `inference.py:138` | **严格对齐作者代码** |
| 解码设置 | `max_new_tokens=100`，`repetition_penalty=1.1`；`ALL`/`NO_STAGE2` 设 `do_sample=False`，其余 3 组沿用 LLM 默认；`ONLY_OBJ` 复现 prompt 泄漏；`OBJ+RAND_EMB` 用 `torch.rand()` | 论文 5.2 称默认采样参数 | `inference.py` 设 `do_sample=False`，另 3 脚本未设 | **严格对齐作者代码** |
| 评审模型（Flu / Ade） | 本地 **`microsoft/phi-4`**（14B，bfloat16，贪心解码，1–5 分制） | **OpenAI `gpt-4o`**（1–5 分制） | `eval/GPT4_evaluation_of_EEG_results.ipynb` | 工程脚本同时支持 `--judge gpt4o`（断点续评），本次已跑完本地 `phi-4` |

---

## 3. 数据说明、审计与多模态配对示例

### 3.1 数据审计结论（[`results/t2t/data_audit.json`](../../results/t2t/data_audit.json)）

原始数据来自 Spampinato et al. (CVPR 2017) / Palazzo et al. (TPAMI 2020) 40 类 ImageNet-EEG 范式，经 Thought2Text 作者补充 GPT-4o 描述与素描图后打包发布：

- **EEG 信号**：`eeg_55_95_std.pth` 共 `11,965` 条记录，来自 **6 名被试**，**128 通道**，1 kHz 采样，已做 55–95 Hz 带通滤波与标准化。
- **样本过滤与时间切片**（[`dataset.py`](../../src/b2l/t2t/dataset.py)）：先过滤掉时长不在 `[450, 600]` 采样点内的异常试次（全被试共丢弃 `11 + 4 + 10 = 25` 条），再截取 `[20, 460)` 时间窗，统一整形为 **`(1, 128, 440)`** 的 `float32` 张量。
- **原划分核验（与论文 Section 5.1 完全一致）**：
  - 全被试（`block_splits_by_image_all.pth`）：**`train = 7,959` / `val = 1,994` / `test = 1,987`**（合计 `11,940`）。
  - 单被试（`block_splits_by_image_single.pth`）：该文件只含索引 `0–999`（即全被试划分在文件中第一个被试前 1,000 条记录上的截取），所以每名被试只用到约一半试次：`train = 663–669` / `val = 166–167` / `test = 161–164`（6 人测试集分别为 `161 / 163 / 164 / 164 / 162 / 161`，合计 `975`，不是全被试测试集按被试拆分）。
  - **被试 1 的划分修正**：作者代码把这 1,000 个索引当作“该被试记录列表里的位置”。被试 2–6 各有 1,996 条记录且图片顺序相同，位置与图片一一对应；被试 1 只有 1,985 条记录，位置错开，按位置读时它的 163 条测试样本中有 87 条落在全被试训练集（Stage 1 编码器的训练数据）、19 条落在全被试验证集。本文档中被试 1 的单被试结果改用按图片对齐的读法（`splits.single_split_align=picture`，`train = 663` / `val = 166` / `test = 161`，每一份都落在全被试划分的同一份内）；对被试 2–6 两种读法选出的试次完全相同。完整核对见 [`results/t2t/split_audit.json`](../../results/t2t/split_audit.json)（[`scripts/t2t_audit_splits.py`](../../scripts/t2t_audit_splits.py)）。
- **视觉与文本模态完整性**：`1,996` 张唯一刺激图对应的 `_sketch.JPEG` 缺失 **`0`**、`_caption.txt` 缺失 **`0`**、空字幕 **`0`**（原始 RGB `.JPEG` 不参与训练与推理，仅记录参考路径）。
- **40 类标签映射核验**：动态从 `eeg_55_95_std.pth` 反推的 `id2label` 与作者常量 [`AUTHOR_ID2LABEL`](../../src/b2l/t2t/constants.py#L51-L92) 40 类 **100% 一致**（`id2label_diffs = {}`），例如 `0 -> horse`、`28 -> guitar`、`30 -> piano`、`35 -> elephant`、`37 -> train`。

### 3.2 多模态配对示例（一条测试样本如何进入系统）

以测试集第 `476` 号样本（详见 [`single_sample_trace.md`](single_sample_trace.md)）为例，四个模态通过 `record["image"] -> images[img_id]` 精确绑定：

| 模态 | 来源文件 / 字段 | 本条样本的具体值 | 工程中的用途 |
|---|---|---|---|
| **EEG** | `eeg_55_95_std.pth["dataset"][rec_idx]["eeg"]` | `subject = 1`，原始 `(128, T)` 切片 `[20:460]` → `(1, 128, 440)` | Stage 1 编码器输入；Stage 3 与推理阶段唯一真实生物信号 |
| **类别 ID 与标签** | `record["label"]` + `LABEL_MAP[synset]` | `label = 35`，`synset = n02504458` → `"elephant"` | Stage 1 40 类 CE 监督；Stage 2/3 训练期提示词（推理期改用分类器预测值） |
| **视觉刺激（素描图）** | `$B2L_ROOT/data/raw/thought2text/images/n02504458/n02504458_2716_sketch.JPEG` | 素描化 RGB 图 → CLIP ViT-B/32 `image_embeds` `(512,)` | Stage 1 MSE 对齐目标；Stage 2 投影器预训练输入（**推理阶段不使用**） |
| **参考文本描述** | `$B2L_ROOT/data/raw/thought2text/images/n02504458/n02504458_2716_caption.txt` | `"A large elephant with tusks and a long trunk, standing in a grassy field."` | Stage 2/3 teacher-forcing 监督目标；测试集评估参考句 |

> 注：按仓库存储约定，原始 EEG 与图像文件存放在集群 `$B2L_ROOT/data/raw/thought2text/`，不提交进 GitHub；仓库内保存完整元信息、划分审计、训练日志与逐样本预测/评分结果。

---

## 4. 核心代码与模块连接

```mermaid
flowchart LR
  subgraph Data["数据层 src/b2l/t2t/dataset.py"]
    EEG["CVPR2017 EEG\n(1, 128, 440)"]
    SK["Sketch Image\nCLIP ViT-B/32 -> (512,)"]
    CAP["GPT-4o Caption\n+ 40-class Label"]
  end

  subgraph S1["Stage 1: train_stage1.py"]
    CN["ChannelNetEncoder\nchannelnet.py"]
    EMB["H_eeg (512,)"]
    CLS["Linear(512, 40)\npred_label"]
    CN --> EMB
    EMB --> CLS
  end

  subgraph S23["Stage 2 & 3: train_stage23.py + projector_lm.py"]
    FILT["Stage 3 Filter\n(author: 仅保留分类正确)"]
    PROJ["Linear Projector mm_proj\n512 -> D_llm (唯一可训练参数)"]
    LLM["Frozen LLM\nMistral-7B (4096) / Qwen2.5-7B (3584)"]
    FILT --> PROJ --> LLM
  end

  subgraph Eval["推理与评估: infer.py + evaluate.py"]
    INF["5 变体推理\nALL / NO_STAGE2 / ONLY_EEG / ONLY_OBJ / OBJ+RAND_EMB"]
    EV["text_eval.py + Phi-4 / GPT-4o\nROUGE / BLEU / METEOR / BERTScore / Flu / Ade / 诊断"]
    INF --> EV
  end

  EEG --> CN
  SK -. "Stage 1 MSE 目标" .-> EMB
  SK -. "Stage 2 预训练输入" .-> PROJ
  CAP -. "Stage 1 CE & Stage 2/3 LM Loss" .-> LLM
  EMB --> FILT
  CLS -->|"pred_label 插入提示词"| LLM
  LLM --> INF
```

| 模块 | 文件路径 | 核心职责与关键符号 |
|---|---|---|
| 常量与诊断规则 | [`src/b2l/t2t/constants.py`](../../src/b2l/t2t/constants.py) | 40 类映射 `LABEL_MAP` / `AUTHOR_ID2LABEL`；检测规则 `mentions_object`、`is_refusal`、`has_prompt_leak` |
| 数据加载与筛选 | [`src/b2l/t2t/dataset.py`](../../src/b2l/t2t/dataset.py) | `load_raw_cvpr2017`、`load_split_indices`、`slice_eeg`、`extract_or_load_clip_embeddings`、`build_stage3_dataset`（含 `Filter`） |
| 协议开关 | [`src/b2l/t2t/protocol.py`](../../src/b2l/t2t/protocol.py) | `PROTOCOL_PRESETS`（集中切换 `author` 与 `clean` 的 7 项配置） |
| Stage 1 编码器与训练 | [`src/b2l/t2t/channelnet.py`](../../src/b2l/t2t/channelnet.py)、[`train_stage1.py`](../../src/b2l/t2t/train_stage1.py) | `ChannelNetEncoder`（Temporal + Spatial + 4 ResBlocks + 512 投影 + 40 类分类头）、`run_t2t_stage1` |
| 投影器与冻结 LLM | [`src/b2l/t2t/projector_lm.py`](../../src/b2l/t2t/projector_lm.py) | `Thought2TextProjectorLM`、`build_training_example`（含 `author_eos_pad_slice` 与损失 mask）、`build_inference_prompt` |
| Stage 2 & 3 训练 | [`src/b2l/t2t/train_stage23.py`](../../src/b2l/t2t/train_stage23.py) | `run_t2t_stage23`（Stage 2 共享缓存 + Stage 3 `ALL` / `NO_STAGE2` + 全被试/单被试） |
| 5 变体推理 | [`src/b2l/t2t/infer.py`](../../src/b2l/t2t/infer.py) | `run_t2t_infer`（单次加载 LLM 跑完 5 变体；支持 `resume.py` 行级断点续跑） |
| 评估与指标 | [`src/b2l/t2t/evaluate.py`](../../src/b2l/t2t/evaluate.py)、[`src/b2l/text_eval.py`](../../src/b2l/text_eval.py) | `score_prediction_df`、`judge_scores_local`（Phi-4）、`judge_scores_openai`（GPT-4o）、`evaluate_author_predictions_zip` |
| 断点续跑 | [`src/b2l/t2t/resume.py`](../../src/b2l/t2t/resume.py) | Epoch 级训练恢复与行级推理恢复，保证中断重跑与不中断结果一致 |

---

## 5. 三阶段训练记录与收敛证据

### 5.1 Stage 1：ChannelNet（EEG → 512 维 CLIP 空间 + 40 类分类）

来源：[`results/t2t/stage1/channelnet_author_seed42/summary.json`](../../results/t2t/stage1/channelnet_author_seed42/summary.json)、[`metrics.csv`](../../results/t2t/stage1/channelnet_author_seed42/metrics.csv)、[`train.log`](../../results/t2t/stage1/channelnet_author_seed42/train.log)

![Stage 1 Training Curves](../../results/t2t/walkthrough/figures/stage1_curves.png)

- **训练目标**：联合最小化 `CE(logits, y_obj) + MSE(H_eeg, H_clip_sketch)`，共 100 epochs（耗时 4,598 s，约 76 分钟）。
- **收敛表现**：验证集总损失从 Epoch 1 的 `3.947` 降至 Epoch 90 的 **`1.425`**；验证集 40 类准确率从 `2.57%`（随机 2.5%）稳步升至 **`59.48%`**；EEG 与 CLIP 素描向量的余弦相似度最终达到 **`0.519`**（MSE `0.298`）。曲线同时展示了一个典型双目标动力学现象：Epoch 1–12 MSE 先快速坍缩到均值向量（`val_mse` 跌至 `0.12`、余弦虚高到 `0.74`，但分类准确率仍停留在 `2.5%` 随机水平），随后 Epoch 15–25 分类 CE 梯度打破均值坍缩、拉开 40 类特征，MSE 短暂抬升后随准确率同步收敛。
- **最佳 Checkpoint 选择依据**：严格按作者 `train_eeg_classifier.py` 规则，**仅依据验证集分类准确率最高**选出 **Epoch 90** 保存为 `best.pt`（测试集不参与选模）。
- **测试集一次性结果（`N = 1,987`）**：总准确率 **`57.83%`**（6 被试分别为 `45.8% / 64.8% / 61.1% / 64.3% / 60.6% / 50.3%`），测试余弦相似度 **`0.518`**，显著高于作者公开 `predictions.zip` 的 `51.69%`。

### 5.2 Stage 2（图像 CLIP 预训练投影器）与 Stage 3（EEG 适配）

来源：[`Mistral all/summary.json`](../../results/t2t/t2t_v1/Mistral-7B-Instruct-v0.3/author/all/all/summary.json)、[`Mistral no_stage2/summary.json`](../../results/t2t/t2t_v1/Mistral-7B-Instruct-v0.3/author/all/no_stage2/summary.json)、[`Qwen2.5 all/summary.json`](../../results/t2t/t2t_v1/Qwen2.5-7B-Instruct/author/all/all/summary.json)、[`Qwen2.5 no_stage2/summary.json`](../../results/t2t/t2t_v1/Qwen2.5-7B-Instruct/author/all/no_stage2/summary.json)

![Stage 2 & 3 Loss Curves](../../results/t2t/walkthrough/figures/stage23_curves.png)

| 模型 | 阶段 / 模式 | 可训练参数 | 有效训练样本 | Epoch 0 Val Loss | Epoch 5 Train / Val Loss | 关键观察 |
|---|---|---:|---:|---:|---:|---|
| **Mistral-7B-v0.3** | Stage 2（CLIP 素描） | 2,101,248 | 7,959 | 5.436 | 2.542 / **2.717** | 5 epoch 快速收敛并共享复用 |
| | Stage 3 `ALL`（接 S2） | 2,101,248 | 6,769 (`Filter` 85.0%) | 3.974 | 2.577 / **2.636** | 从 S2 起步，初始 loss 低 1.56，最终更优 |
| | Stage 3 `NO_STAGE2` | 2,101,248 | 6,769 (`Filter` 85.0%) | 5.533 | 2.833 / 2.796 | 无 S2 预热，5 epoch 后仍未追平 `ALL` |
| **Qwen2.5-7B** | Stage 2（CLIP 素描） | 1,838,592 | 7,959 | 5.782 | 2.730 / **2.772** | 5 epoch 稳定收敛 |
| | Stage 3 `ALL`（接 S2） | 1,838,592 | 6,769 (`Filter` 85.0%) | 3.860 | 2.580 / **2.601** | 接 S2 后快速收敛至低位 |
| | Stage 3 `NO_STAGE2`（全被试） | 1,838,592 | 6,769 (`Filter` 85.0%) | 5.762 | 3.267 / 3.219 | 明显欠收敛（推理拒答率升至 14.6%） |
| | Stage 3 `NO_STAGE2`（单被试 S1，修正划分） | 1,838,592 | 541 (`Filter` 81.6%) | 5.728 | 5.244 / **5.312** | **仅约 45 个优化步，几乎停在随机初始化（拒答率 79.5%）** |

> Checkpoint 选择：`protocol=author` 严格按作者 `finetune_llm.py` 取末 epoch（`projector_last.pt`）；从上表可见所有全被试运行在 Epoch 5 均仍处于单调下降阶段，末 epoch 即最佳 epoch。

---

## 6. 全被试评估结果（2 LLM × 5 变体）

来源：[`Mistral comparison.md`](../../results/t2t/t2t_v1/Mistral-7B-Instruct-v0.3/author/all/eval/comparison.md)、[`Qwen2.5 comparison.md`](../../results/t2t/t2t_v1/Qwen2.5-7B-Instruct/author/all/eval/comparison.md)、统一预测表 [`all_predictions_unified.csv`](../../results/t2t/walkthrough/all_predictions_unified.csv)（19,870 行）。

![All-Subjects 5-Variant Comparison](../../results/t2t/walkthrough/figures/all_variants_comparison.png)

### 6.1 完整主表（`N = 1,987`，BLEU/ROUGE/METEOR 与诊断项为 `%`，BERTScore 为 `0–1`，Phi-4 Flu/Ade 为 `1–5`）

| 模型 | 变体 | ROUGE-1 | ROUGE-2 | ROUGE-L | BLEU-1 | BLEU-4 | METEOR | BERTScore | Phi4-Flu | Phi4-Ade | ClsAcc% | ExpHit% | PredHit% | Refuse% | Leak% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Mistral-7B-v0.3** | **`ALL`** | **32.5** | **9.7** | **29.4** | **26.6** | **6.3** | **26.8** | **0.903** | 4.94 | 1.56 | 57.9 | **48.6** | 83.4 | 0.0 | 0.0 |
| | `NO_STAGE2` | 30.3 | 8.3 | 27.5 | 24.6 | 5.5 | 25.1 | 0.900 | 4.94 | 1.50 | 57.9 | 46.3 | 77.5 | 0.0 | 0.0 |
| | `ONLY_EEG` | 26.9 | 5.1 | 24.1 | 22.6 | 3.9 | 21.2 | 0.893 | 4.98 | 1.11 | 57.9 | 10.0 | 12.3 | 0.1 | 0.0 |
| | `ONLY_OBJ` | 19.2 | 3.5 | 15.3 | 15.3 | 2.6 | 22.8 | 0.870 | 4.94 | 1.50 | 57.9 | 47.7 | 79.4 | 0.0 | **100.0** |
| | `OBJ+RAND_EMB` | 19.4 | 4.5 | 16.4 | 16.3 | 3.1 | 24.8 | 0.880 | 4.99 | **1.57** | 57.9 | 46.5 | 79.6 | 0.0 | 0.0 |
| **Qwen2.5-7B** | **`ALL`** | **30.0** | **7.5** | **25.9** | **24.3** | **4.9** | **24.8** | **0.896** | 4.91 | 1.47 | 57.9 | 48.7 | 82.0 | 0.4 | 0.0 |
| | `NO_STAGE2` | 18.8 | 4.1 | 16.2 | 15.7 | 3.2 | 20.0 | 0.876 | 4.87 | 1.36 | 57.9 | 45.3 | 78.2 | 14.6 | 0.1 |
| | `ONLY_EEG` | 26.1 | 4.4 | 22.7 | 21.9 | 3.6 | 20.4 | 0.888 | 4.96 | 1.07 | 57.9 | 6.2 | 7.4 | 0.6 | 0.0 |
| | `ONLY_OBJ` | 18.8 | 3.4 | 15.5 | 15.3 | 2.6 | 21.9 | 0.860 | 4.51 | **1.53** | 57.9 | **50.3** | **85.5** | 0.0 | **100.0** |
| | `OBJ+RAND_EMB` | 4.3 | 0.7 | 3.8 | 3.4 | 0.8 | 8.8 | 0.855 | 4.97 | 1.14 | 57.9 | 11.4 | 20.0 | **78.7** | 0.1 |

### 6.2 统一逐样本 CSV 字段与检测规则

[`all_predictions_unified.csv`](../../results/t2t/walkthrough/all_predictions_unified.csv) 与 [`subject_predictions_unified.csv`](../../results/t2t/walkthrough/subject_predictions_unified.csv) 保留以下标准字段（`infer/*.csv` 与 `eval/per_sample_*.csv` 已逐行对齐校验）：

| 字段 | 说明 |
|---|---|
| `sample_id`, `subject_id`, `image_id`, `synset` | 测试集 0-based 行号（跨模型/跨变体一一对应）、被试编号 `1–6`、刺激图名与 synset |
| `model`, `variant`, `protocol`, `scope` | 实验身份（HF 模型名、5 变体名、`author`、`all` 或 `subject-1..6`） |
| `true_label`, `pred_label`, `cls_correct` | 真实 40 类物体名、Stage 1 预测物体名及是否一致（`0/1`） |
| `reference`, `prediction`, `prediction_clean` | 参考描述、模型原始生成文本、经 Thought2Text `clean_caption_t2t` 清洗后的首句文本 |
| `judge_model`, `fluency`, `adequacy` | 评审模型（`microsoft/phi-4`）及 1–5 分制流畅度与充分性打分 |
| `rouge1..bertscore_f1`, `n_tokens` | 逐样本 NLG 指标与生成 token 数 |
| `exp_hit`, `pred_hit`, `refuse`, `prompt_leak` | 诊断标记（实现在 [`constants.py`](../../src/b2l/t2t/constants.py)）：<br>• `exp_hit` / `pred_hit`：将复合标签按 `or`/`and` 拆分后做整词、单复数容忍正则匹配；<br>• `refuse`：大小写不敏感匹配 13 条常见拒答短语（如 `"i'm sorry"`、`"don't have access"`、`"haven't provided"`、`"unable to see"`、`"as a text-based ai"`）；<br>• `prompt_leak`：检测输出是否包含 `"describe this image in one sentence"` 或 `"<image>"` |

### 6.3 消融与模型间差异要点

1. **Mistral-7B-v0.3 整体强于 Qwen2.5-7B**：在全部 5 变体上 Mistral 均 0% 拒答，对单 token soft prompt 扰动鲁棒性明显更好；Qwen2.5 对未充分对齐或随机的 soft prompt 极度敏感，易触发安全/缺图拒答（`OBJ+RAND_EMB` 78.7%、`NO_STAGE2` 14.6%）。
2. **Stage 2 的净贡献**：在两个模型上 `ALL` 的 ROUGE / BLEU / METEOR / Adequacy 均高于 `NO_STAGE2`；对 Qwen2.5 而言，Stage 2 更是把拒答率从 `14.6%` 压到 `0.4%` 的关键预热步骤。
3. **去掉标签后的 `ONLY_EEG`**：ROUGE-1 仍维持在 `26.9` / `26.1`（因为学到了简短字幕句式），但 `ExpHit` 骤降至 `10.0%` / `6.2%`（40 类随机 2.5%），Adequacy 跌至 `1.11` / `1.07`。

---

## 7. 单被试评估结果（6 名被试稳定性）

来源：[`Mistral subject_wise_comparison.md`](../../results/t2t/t2t_v1/Mistral-7B-Instruct-v0.3/author/subject_wise_comparison.md)、[`Qwen2.5 subject_wise_comparison.md`](../../results/t2t/t2t_v1/Qwen2.5-7B-Instruct/author/subject_wise_comparison.md)、[`subject_predictions_unified.csv`](../../results/t2t/walkthrough/subject_predictions_unified.csv)。

![Subject-Wise Stability](../../results/t2t/walkthrough/figures/subject_wise_stability.png)

| 被试 | 测试集 N | Stage 1 ClsAcc% | Mistral `ALL` (R1 / B1 / Ade) | Mistral `NO_STAGE2` (R1 / B1 / Ade) | Qwen2.5 `ALL` (R1 / B1 / Ade / Ref%) | Qwen2.5 `NO_STAGE2` (R1 / B1 / Ade / Ref%) |
|---|---:|---:|---|---|---|---:|
| `subject-1`（修正划分） | 161 | 48.4% | **25.8 / 21.5** / 1.34 | 18.1 / 15.8 / 1.33 | **17.4 / 14.9 / 1.19** / 16.8% | 5.8 / 4.8 / 1.11 / 79.5% |
| `subject-2` | 163 | 65.0% | **28.6 / 24.0** / 1.53 | 20.2 / 17.8 / 1.61 | **17.9 / 15.2 / 1.31** / 17.2% | 4.5 / 3.4 / 1.15 / 84.7% |
| `subject-3` | 164 | 61.6% | **28.3 / 23.5** / 1.47 | 20.5 / 17.7 / 1.54 | **18.7 / 16.0 / 1.36** / 15.9% | 4.8 / 3.7 / 1.12 / 82.9% |
| `subject-4` | 164 | 66.5% | **29.3 / 24.8** / 1.51 | 22.8 / 19.5 / 1.70 | **18.4 / 15.2 / 1.40** / 20.1% | 4.3 / 3.4 / 1.16 / 82.3% |
| `subject-5` | 162 | 60.5% | **29.9 / 24.9** / 1.44 | 19.4 / 16.6 / 1.54 | **19.1 / 16.5 / 1.39** / 9.9% | 5.6 / 4.6 / 1.14 / 74.7% |
| `subject-6` | 161 | 50.9% | **28.0 / 23.1** / 1.38 | 19.3 / 16.6 / 1.48 | **19.6 / 16.3 / 1.34** / 14.3% | 4.7 / 3.8 / 1.12 / 83.2% |

> **关于被试 1 的更正（2026-11-28）**：本表最初的 `subject-1` 行（`N = 163`，Stage 1 `ClsAcc = 76.1%`，Mistral `ALL` Adequacy `1.61`）不是留出测试结果。按作者代码的位置读法，被试 1 的 163 条测试样本里有 87 条在 Stage 1 的训练集、19 条在其验证集，Stage 1 在这 106 条上的准确率为 `90.6%`，在其余 57 条上为 `49.1%`。上表已换成按图片对齐划分后重跑的结果（tag `t2t_v1_picsplit`，同一个 Stage 1 检查点与同一个 Stage 2 投影器，只重跑被试 1 的 Stage 3、推理与评估）。原结果仍保留在 `results/t2t/t2t_v1/<模型>/author/subject-1/`，仅供对照，不应引用。作者官方代码采用同样的位置读法，其被试 1 的单被试数字按代码推断存在相同重叠（未用其输出验证）。被试 2–6 与全被试主表不受影响。

**稳定性结论**：
- 在**全部 6 名被试**上，两个模型的 `ALL` 在 ROUGE-1 与 BLEU-1 上均一致且大幅领先 `NO_STAGE2`（Mistral 领先 `+6.5 ~ +10.5` ROUGE-1；Qwen2.5 领先 `+11.6 ~ +14.9` ROUGE-1），验证了小样本个性化适配下 Stage 2 预热的核心作用（对应论文 Figure 2）。
- 跨被试差异主要跟随 Stage 1 分类准确率波动（如 Mistral `ALL` Adequacy 在 `subject-4` 分类 66.5% 时为 `1.51`，在 `subject-6` 分类 50.9% 时为 `1.38`，在 `subject-1` 分类 48.4% 时为 `1.34`）。
- 值得注意的细节：在 Mistral 上，`NO_STAGE2` 句式更长更通用，ROUGE/BLEU 明显更低，但 Phi-4 Adequacy 在被试 2–6 上反而略高 `0.07–0.19`，在被试 1 上持平（`1.33` 对 `1.34`）；而在 Qwen2.5 上，`NO_STAGE2` 因仅约 40–45 步严重欠训导致 **74.7%–84.7% 拒答**，与作者 `predictions.zip`（80.1%–89.0% 拒答）高度吻合。

---

## 8. 诊断归因与作者参照（事实 vs 推断）

### 8.1 分类正确 vs 分类错误分层统计（`N = 1,987`，来源 [`diagnostics_summary.json`](../../results/t2t/walkthrough/diagnostics_summary.json)）

| 模型 | 变体 | 分类正确（`n = 1,150`，57.9%）R1 / Ade / ExpHit% | 分类错误（`n = 837`，42.1%）R1 / Ade / ExpHit% |
|---|---|---:|---:|
| **Mistral-7B-v0.3** | `ALL` | **37.8 / 1.96 / 83.7%** | 25.1 / **1.01** / **0.4%** |
| | `NO_STAGE2` | 35.0 / 1.86 / 79.6% | 24.0 / 1.01 / 0.6% |
| | `ONLY_EEG` | 27.4 / 1.15 / 11.9% | 26.3 / 1.07 / **7.4%** |
| | `ONLY_OBJ` | 21.8 / 1.86 / 81.5% | 15.6 / 1.00 / 1.3% |
| | `OBJ+RAND_EMB` | 22.0 / **1.98** / 79.5% | 16.0 / 1.00 / 1.1% |
| **Qwen2.5-7B** | `ALL` | **33.1 / 1.81 / 83.0%** | 25.7 / **1.01** / **1.7%** |
| | `NO_STAGE2` | 21.0 / 1.62 / 77.7% | 15.8 / 1.00 / 1.0% |
| | `ONLY_EEG` | 26.6 / 1.10 / 8.6% | 25.3 / 1.03 / 2.9% |
| | `ONLY_OBJ` | 21.4 / **1.91** / 86.6% | 15.1 / 1.00 / 0.4% |
| | `OBJ+RAND_EMB` | 4.8 / 1.22 / 19.7% | 3.6 / 1.02 / 0.0% |

### 8.2 拒答、提示词残留与 Token 截断实证实例

- **100% 提示词残留（`ONLY_OBJ`）**：因作者 `inference_chance.py` 保留 `<image>` 且未按输入 token 长度切片、仅以 `pred_label` 切分字符串，导致全部 `1,987` 条 `ONLY_OBJ` 输出都残留提示词前缀：
  - Mistral 样本 `#476`：`Describe this image in one sentence:  an elephant standing on a grassy plain...`
  - Qwen2.5 样本 `#476`：`Describe this image in one sentence:\nassistant\n a large African elephant...`
- **OOD 噪声与欠训拒答（Qwen2.5）**：
  - `OBJ+RAND_EMB` 拒答 **`78.7%`**（如样本 `#5`：`"I'm sorry, but I don't see any image attached to your request..."`）；
  - `NO_STAGE2` 全被试拒答 **`14.6%`**、单被试拒答 **`74.7%–84.7%`**；样本 `#5` 中甚至出现 `"There is no widely known image or concept called 'Tetcodeguitar.'"`，直接暴露未收敛的 soft prompt token 粘连在 `"guitar"` 前。
- **`eos_token_id == pad_token_id` 截断审计**：在 `summary.json` 的 `train_audit` 中可精确观察到作者 `model.py:241-298` 的切片效应——Mistral 每条训练样本截断 `1` 个 suffix token（7,959 / 7,959）；Qwen2.5 因 `<|im_end|>` 在 system/user/assistant 末尾各出现 1 次，每条训练样本截断 `1` 个 prefix token 与 `2` 个 suffix token（`7,959` / `15,918`）。

### 8.3 与原论文 Table 2 及作者官方 `eval/predictions.zip` 参照

完整同口径重评结果见 [`results/t2t/walkthrough/author_zip_anchor.md`](../../results/t2t/walkthrough/author_zip_anchor.md)（由 [`scripts/t2t_eval.py`](../../scripts/t2t_eval.py) 直接重评官方 `abhijitmishra/Thought2Text/eval/predictions.zip` 得到，BLEU-1 / BLEU-4 / METEOR 与论文 Table 2 **精确到 0.0%**）：

| 对比系统 | 我们的复现（ROUGE-1 / BLEU-1 / BLEU-4 / METEOR / Phi4-Ade） | 论文 Table 2（同序，GPT4-Ade） | 作者 zip 同口径（R1 / B1 / B4 / MET） |
|---|---|---|---|
| `Mistral-7B-v0.3: ALL` | **32.5 / 26.6 / 6.3 / 26.8** / 1.56 | 30.6 / 26.0 / 6.1 / 26.2 / 1.65 | 32.1 / 26.0 / 6.1 / 26.2 |
| `Mistral-7B-v0.3: NO_STAGE2` | **30.3 / 24.6 / 5.5 / 25.1** / 1.50 | 29.2 / 24.1 / 5.0 / 24.0 / 1.60 | 30.6 / 24.1 / 5.0 / 24.0 |
| `Mistral-7B-v0.3: ONLY_EEG` | 26.9 / 22.6 / 3.9 / 21.2 / 1.11 | 26.7 / 23.3 / 4.2 / 22.0 / 1.25 | 27.9 / 23.3 / 4.2 / 22.0 |
| `Qwen2.5-7B: ALL` | **30.0 / 24.3 / 4.9 / 24.8** / 1.47 | 26.4 / 22.7 / 3.7 / 21.1 / 1.28 | 27.5 / 22.7 / 3.7 / 21.1 |
| `Qwen2.5-7B: ONLY_EEG` | 26.1 / **21.9** / 3.6 / 20.4 / 1.07 | 25.2 / 21.9 / 3.2 / 20.2 / 1.10 | 26.2 / 21.9 / 3.2 / 20.2 |
| `Qwen2.5-7B: ONLY_OBJ` | 18.8 / 15.3 / 2.6 / 21.9 / **1.53** | 17.6 / 14.8 / 2.4 / 21.0 / **1.47** | 18.2 / 14.8 / 2.4 / 21.0 |
| `Qwen2.5-7B: OBJ+RAND_EMB` | 4.3 / 3.4 / 0.8 / 8.8 / 1.14 | 1.7 / 1.3 / 0.3 / 6.4 / 1.01 | 1.8 / 1.3 / 0.3 / 6.4 |

### 8.4 严格区分：可证实的复现事实 vs 需进一步消融验证的机制推断

> [!IMPORTANT]
> **一、已由实验数据直接证实的事实（Facts）**
> 1. **原方法与原指标完整复现**：在原数据划分（`7959/1994/1987`）与 `protocol=author` 下，Mistral-7B-v0.3 与 Qwen2.5-7B-Instruct 的全被试 5 变体排序、6 被试 `ALL > NO_STAGE2` 规律以及 Qwen `ONLY_OBJ` Adequacy 反超、Qwen `NO_STAGE2`/`OBJ+RAND_EMB` 拒答现象均与原论文及官方 `predictions.zip` 高度一致。
> 2. **语义正确性高度绑定于上游分类标签**：当 Stage 1 分类正确时，Mistral/Qwen `ALL` 的 `ExpHit` 为 `83.7%`/`83.0%`、Adequacy 为 `1.96`/`1.81`；一旦分类错误，`ExpHit` 跌至 `0.4%`/`1.7%`、Adequacy 跌至 `1.01`/`1.01`。
> 3. **EEG 连续表征存在弱于标签、但高于随机的闭集类别信号**：去掉标签后的 `ONLY_EEG` 在 Mistral/Qwen 上 `ExpHit` 为 `10.0%`/`6.2%`（40 类随机基线为 `2.5%`），且在分类错误子集上 Mistral `ONLY_EEG` 仍有 `7.4%` 的真实物体命中（见 [`single_sample_trace.md`](single_sample_trace.md) 样本 `#5`）。
> 4. **作者原代码基线存在客观实现缺陷**：`ONLY_OBJ` 存在 `100.0%` 提示词泄漏；`OBJ+RAND_EMB` 的 `torch.rand()` 触发 Qwen `78.7%` 拒答；训练期 `eos==pad` 切片导致 Qwen 每条截断 3 个 token、Mistral 截断 1 个 token。

> [!NOTE]
> **二、尚需后续实验定量验证的机制推断（Hypotheses / Future Work）**
> 1. **去除代码缺陷后的 EEG 净增益**：若在 `protocol=clean` 下修复 `ONLY_OBJ` 提示词泄漏、统一贪心解码、改用同范数高斯噪声做 `OBJ+RAND_EMB`，并仅对 caption 算损失，`ALL` 相对 `ONLY_OBJ` / `OBJ+RAND_EMB` 在 Adequacy 上究竟是否还存在显著提升（推断：ROUGE/BLEU 风格差距会显著缩小，Adequacy 差距可能趋近于 0），需运行预置的 `configs/t2t/*_clean.yaml` 实测确认。
> 2. **Qwen2.5 `ALL` 高于作者的原因**：推断主要源于原生 `bf16`（vs 作者 `8-bit`）与 Stage 1 准确率提升 `+6.1%`，若需严格剥离，可在相同 Stage 1 权重下对比 `load_in_8bit=true` 与 `false`。
> 3. **Phi-4 vs GPT-4o 绝对分差**：本地 `microsoft/phi-4` 给出的 Fluency 略高、Adequacy 略严于论文 GPT-4o；如需与论文 Table 2 绝对值对齐，可对已有 CSV 直接运行 `T2T_JUDGE=gpt4o bash scripts/run_on_node.sh t2t_eval`。
> 4. **CVPR2017 Block Design 的外部效度**：CVPR2017 同类图片分块呈现可能使 Stage 1 利用时间自相关获得 `57.8%` 分类准确率（Li et al., TPAMI 2021）；这解释了为何同一思路迁移到快速随机呈现、200 未见概念的 THINGS-EEG2 时难以复制，但本仓库未在 CVPR2017 上重采无块效应数据，故作为外部文献背景而非本实验直接测得结论。
