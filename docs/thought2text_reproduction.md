# Thought2Text 原方法复现说明

本模块（[`src/b2l/t2t/`](../src/b2l/t2t/)）在当前仓库中独立实现并验证 **Thought2Text**（Mishra et al., NAACL Findings 2025, `arXiv:2410.07507v2`）的完整三阶段方法与全部 5 组对照实验，不改动原有 THINGS-EEG2 主流水线（Stages 1–8），并直接复用 [`src/b2l/text_eval.py`](../src/b2l/text_eval.py) 的 NLG 评测与本地评分基础设施。

> 完整 8 份材料工程讲解案例与 3 条样本端到端追踪见：[`docs/t2t_walkthrough/README.md`](t2t_walkthrough/README.md) 与 [`docs/t2t_walkthrough/single_sample_trace.md`](t2t_walkthrough/single_sample_trace.md)。

---

## 1. 系统组成与对应文件

| 组成 | 实现位置 | 说明 |
|---|---|---|
| 原数据集、划分、预处理与审核 | [`dataset.py`](../src/b2l/t2t/dataset.py)、[`constants.py`](../src/b2l/t2t/constants.py)、[`t2t_audit_data.py`](../scripts/t2t_audit_data.py) | CVPR2017 `eeg_55_95_std.pth` + `block_splits_by_image_{all,single}.pth`；`450 <= T <= 600` 过滤；切片 `20:460` → `(1, 128, 440)`；`_sketch.JPEG` 与 `_caption.txt`；40 类映射核验 |
| Stage 1：ChannelNet + MSE + CE | [`channelnet.py`](../src/b2l/t2t/channelnet.py)、[`train_stage1.py`](../src/b2l/t2t/train_stage1.py)、[`t2t_stage1.py`](../scripts/t2t_stage1.py) | 原版 ChannelNet 输出 512 维嵌入（对齐 `openai/clip-vit-base-patch32` `_sketch.JPEG` 未归一化 `image_embeds`）+ 40 类分类头；按验证集准确率保存 `best.pt` |
| Stage 2 & 3：线性投影器预训练 + EEG 适配 | [`projector_lm.py`](../src/b2l/t2t/projector_lm.py)、[`train_stage23.py`](../src/b2l/t2t/train_stage23.py)、[`t2t_stage23.py`](../scripts/t2t_stage23.py) | 冻结 LLM 与 EEG 编码器，仅训练 `nn.Linear(512, D_llm)`；Stage 2 在全量训练图像上预训练并缓存复用；Stage 3 支持 `ALL` 与 `NO_STAGE2`、支持全被试与单被试 1–6 |
| 5 组推理变体 | [`infer.py`](../src/b2l/t2t/infer.py)、[`t2t_infer.py`](../scripts/t2t_infer.py) | `ALL`、`NO_STAGE2`、`ONLY_EEG`、`ONLY_OBJ`、`OBJ+RAND_EMB`；单次加载冻结 LLM 完成全变体与多被试推理 |
| 评估与评分 | [`evaluate.py`](../src/b2l/t2t/evaluate.py)、[`t2t_eval.py`](../scripts/t2t_eval.py) | BLEU-1/4、ROUGE-1/2/L、METEOR、BERTScore + 诊断指标（`cls_acc`、`exp_hit`、`pred_hit`、`refuse`、`prompt_leak`）+ 本地 `microsoft/phi-4` 和/或 OpenAI `gpt-4o`（断点续评缓存）+ 直接重评作者 `eval/predictions.zip` 作锚点 |

---

## 2. 双轨协议核对：`protocol=author` vs `protocol=clean`

通过逐行核对作者官方仓库 [`abhijitmishra/Thought2Text`](https://github.com/abhijitmishra/Thought2Text) 与其公开的 `eval/predictions.zip`，我们在 [`src/b2l/t2t/protocol.py`](../src/b2l/t2t/protocol.py) 中把所有论文与代码的差异显式参数化为两套协议（任意单项仍可通过 `--set` 单独覆写）：

| 核对项 | `protocol: author`（忠实对齐原仓库代码） | `protocol: clean`（修复已核实 bug，公平归因） |
|---|---|---|
| Stage 1 超参 | `lr=2e-5`（`args.py:74`）、`CE + MSE`、验证 `drop_last=true, shuffle=true` | `lr=1e-4`（论文 5.2）、`0.5*CE + 0.5*MSE`（论文 Eq. 1）、验证全量不打乱 |
| Stage 3 训练筛选 | 启用 `Filter`（仅保留 Stage 1 分类正确样本），且 `eeg_encoder` 维持 `train()` 态 | 默认关闭 `Filter`（可 `--set stage3.filter_correct_only=true` 单独做消融），强制 `eeg_encoder.eval()` |
| 提示词与截断 | 还原 `pad_token_id = eos_token_id` 计数切片（在 Qwen2.5 含 `<\|im_end\|>` 时会切掉 `<label_string>`）+ 推理 `suffix.strip()` | 用真实 token 长度拼接，完整保留 `<label_string>`，训练与推理空格完全一致 |
| 损失计算范围 | 全序列（含 system/user 提示词、`<label_string>` 与 caption；仅 `<image>` 与 pad 为 `-100`） | 仅 caption + EOS token 计算 CE 损失（其余 `-100`），与论文 Section 4.2 一致 |
| 解码设置 | `ALL`/`NO_STAGE2` 用 `do_sample=False`；其余 3 组沿用 LLM 默认采样 | 全部 5 组统一贪心解码（`do_sample=False, repetition_penalty=1.1, max_new_tokens=100`） |
| `ONLY_OBJ` | 还原 `inference_chance.py`（保留 `<image>` 并按标签切分，100% 泄漏提示词前缀） | 去掉 `<image>` 并按输入长度精确切片，无提示词泄漏 |
| `OBJ+RAND_EMB` | `torch.rand()`（`[0, 1]` 均匀分布，易触发 Qwen2.5/Llama-3 拒答） | 同均值/方差/L2 范数高斯随机向量，公平检验 EEG 语义贡献 |
| 单被试划分的读法（`splits.single_split_align`） | `position`：把 `block_splits_by_image_single.pth` 的 0–999 当作该被试记录列表里的位置（`datautils.py`）。被试 1 少 11 条记录，位置错开，163 条测试样本里有 87 条落在阶段一的训练集、19 条落在验证集 | `picture`：先由这些索引得到图片，再取该被试看这些图片的试次；每一份都落在全被试划分的同一份里，对记录完整的被试两种读法选出的试次相同 |

预置 LLM 配置位于 [`configs/t2t/`](../configs/t2t/)：
- `qwen25_7b_{author,clean}.yaml`（`Qwen/Qwen2.5-7B-Instruct`，公开权重）
- `mistral_7b_v03_{author,clean}.yaml`（`mistralai/Mistral-7B-Instruct-v0.3`，需 `HF_TOKEN`）
- `llama3_8b_{author,clean}.yaml`（`meta-llama/Meta-Llama-3-8B-Instruct`，需 `HF_TOKEN`）

---

## 3. 在 NYU 集群上运行

### 3.1 准备数据与模型缓存（CPU 或 GPU 会话）

```bash
source configs/env.sh && b2l_activate

# 下载作者预处理好的 CVPR2017 数据并核验（7959 / 1994 / 1987），同时缓存 CLIP ViT-B/32
bash scripts/setup/07_download_thought2text.sh all

# 缓存目标 LLM（Mistral / Llama-3 需先 export HF_TOKEN=...）
bash scripts/setup/07_download_thought2text.sh llms

# 若需要使用 OpenAI GPT-4o 评分
bash scripts/setup/07_download_thought2text.sh openai
```

### 3.2 一键运行完整流水线（A100 40GB GPU 会话）

所有步骤已集成至 [`scripts/run_on_node.sh`](../scripts/run_on_node.sh)：

```bash
# 1) 快速合成数据自检（CPU 即可）
bash scripts/run_on_node.sh tests t2t_smoke

# 2) 单协议（author 或 clean）完整跑通：Stage 1 + 全被试主表(5 变体) + 6 被试 subject-wise + 评估 + 收集小文件
T2T_PROTOCOL=author \
T2T_LLM_CONFIGS="configs/t2t/qwen25_7b_author.yaml configs/t2t/mistral_7b_v03_author.yaml configs/t2t/llama3_8b_author.yaml" \
T2T_JUDGE=phi4 \
nohup bash scripts/run_on_node.sh t2t_full > ~/b2l_logs/t2t_author.log 2>&1 &

# 3) 对照运行 clean 协议（可指定 --set stage1.checkpoint=... 复用同一 Stage-1 编码器做纯 Stage 2/3 对照）
T2T_PROTOCOL=clean \
T2T_LLM_CONFIGS="configs/t2t/qwen25_7b_clean.yaml configs/t2t/mistral_7b_v03_clean.yaml configs/t2t/llama3_8b_clean.yaml" \
T2T_JUDGE=phi4 \
nohup bash scripts/run_on_node.sh t2t_full > ~/b2l_logs/t2t_clean.log 2>&1 &

# 4) 开启 OpenAI GPT-4o 评分（可随时中断重跑，已评样本自动写入 judge_cache/*.jsonl 续评）
export OPENAI_API_KEY="sk-..."
T2T_LLM_CONFIGS="configs/t2t/mistral_7b_v03_author.yaml" T2T_JUDGE=both \
bash scripts/run_on_node.sh t2t_eval collect

# 5) 直接重评作者官方 eval/predictions.zip 作为同口径锚点
T2T_AUTHOR_ZIP=/path/to/Thought2Text/eval/predictions.zip T2T_JUDGE=none \
bash scripts/run_on_node.sh t2t_eval_author_zip collect
```

也可按阶段拆分调用：`t2t_audit`、`t2t_stage1`、`t2t_all_train`、`t2t_all_infer`、`t2t_subject_train`、`t2t_subject_infer`、`t2t_eval`、`t2t_eval_author_zip`、`t2t_full`。

### 3.3 会话被取消后续跑（`T2T_RESUME=1`）

集群上的 GPU 会话可能在任意时刻被取消（实际记录到的会话长度从半小时到四小时不等），而完整流水线每个 LLM 需要数小时。加上 `T2T_RESUME=1` 后，重跑同一条命令会跳过已经完成的部分：

```bash
T2T_RESUME=1 T2T_PROTOCOL=author T2T_JUDGE=phi4 \
T2T_LLM_CONFIGS="configs/t2t/qwen25_7b_author.yaml" \
nohup bash scripts/run_on_node.sh t2t_full > ~/b2l_logs/t2t_author.log 2>&1 &
```

- 阶段一：同名运行的 `summary.json`、`best.pt` 存在且协议、种子、数据、模型、训练设置一致时跳过。
- 阶段二/三：一个单元是「LLM × 协议 × 范围（全被试或某个被试）× 模式（`all` 或 `no_stage2`）」。`summary.json`、所选投影器、`config.yaml` 都在，阶段一检查点的 sha256 相同，且数据、LLM、训练、协议设置未变时跳过。每个单元都从 `set_seed(seed)` 和新建的投影器开始，所以跳过已完成单元不影响其余单元的结果。
- 推理：已完成的变体（测试行、投影器、阶段一检查点、解码设置都一致）跳过；未完成的变体从 `<变体>.partial.jsonl` 里已保存的行继续。为了让中断过的运行与不中断的运行给出相同的描述，这个模式下采样变体（`do_sample` 不为 False，即 author 协议的三个消融变体）按行设定随机种子，OBJ+RAND_EMB 的随机向量生成器会跳过已完成的行。贪心解码的 ALL 与 NO_STAGE2 的解码不受影响；采样变体的结果与不加 `T2T_RESUME` 时的随机序列不同（分布相同）。
- 训练中途：阶段一、阶段二和每个阶段三单元在每个 epoch 结束时保存状态（`resume_state*.pt`：权重、优化器、学习率调度、数据顺序生成器、随机数状态、历史记录），被取消后从下一个 epoch 继续，训练完成后删除该文件。author 协议下阶段三的 EEG 向量是在编码器处于 train() 状态时提取的，取值依赖当时的随机数状态；这个模式下在提取前重新设定种子，使「刚训练完阶段二」与「从缓存读取阶段二」两种情况得到相同的阶段三数据。
- 评测：某个范围的 `eval/summary.json` 比它覆盖的所有预测 CSV 都新、评分方式相同时跳过。

不设置 `T2T_RESUME` 时，所有代码路径与原来相同。实现见 [`src/b2l/t2t/resume.py`](../src/b2l/t2t/resume.py)，测试见 `tests/test_t2t.py::test_resume_skips_finished_units_and_continues_inference`。


### 3.4 被试 1 的单被试划分修正（`splits.single_split_align=picture`）

`author` 协议默认按作者代码的位置读法使用 `block_splits_by_image_single.pth`，这会让被试 1 的单被试测试集与阶段一的训练数据重叠（163 条里 87 条在训练集、19 条在验证集，见 [`results/t2t/split_audit.json`](../results/t2t/split_audit.json)）。只修正这一点、其余保持 `author` 协议时：

```bash
T2T_RESUME=1 T2T_PROTOCOL=author T2T_JUDGE=phi4 T2T_SUBJECTS=1 \
T2T_SET="experiment.tag=t2t_v1_picsplit splits.single_split_align=picture" \
T2T_LLM_CONFIGS="configs/t2t/qwen25_7b_author.yaml configs/t2t/mistral_7b_v03_author.yaml" \
bash scripts/run_on_node.sh t2t_subject_train t2t_subject_infer t2t_eval collect
```

换 tag 是为了不覆盖原结果；要复用原来的阶段二投影器，先把 `checkpoints/t2t/t2t_v1/<模型>/author/stage2_shared` 复制到新 tag 下。被试 2–6 两种读法选出的试次相同，不需要重跑。`clean` 协议默认使用 `picture`。
