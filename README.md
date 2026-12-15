# Can EEG Captions Distinguish Images Within the Same Category?

**Reproducing Thought2Text and Comparing Five Encoder Objectives** · Qiheng Li & Juquan Li · Project mentor: Chenqian Le ·
ECE-GY 6123 Image and Video Processing, New York University

Code, configurations and result tables for the course report and the talk. This is a cleaned public copy of the
project repository; [`PUBLIC_COPY.md`](PUBLIC_COPY.md) lists what was left out (dataset pictures, other trained weights,
report PDFs) and which strings were rewritten.

## Where the report's results are

The report cites four commits of the private repository. Each one is a snapshot branch here.

| In the report | Here | Private commit |
|---|---|---|
| Table I and the subject-wise correction (Thought2Text reproduction) | branch `paper-table1` · [`docs/t2t_walkthrough/`](docs/t2t_walkthrough/README.md) · `results/t2t/` | `34cd3a3` |
| Table II (five encoder objectives A–E) | branch `paper-table2` · [`docs/t2t_kd_seed42_validation.md`](docs/t2t_kd_seed42_validation.md) · `results/t2t_kd/` | `7385c33` |
| Table III and the teacher-probe correction (contrastive pilot) | branch `paper-table3` · [`docs/t2t_instance_contrastive_pilot.md`](docs/t2t_instance_contrastive_pilot.md) · `results/t2t_instance_contrastive/` | `2045658` |
| The separate THINGS-EEG2 retrieval experiment (post-midterm report) | branch `things-eeg2-retrieval` · `report/technical_report.md` | `19e2ba2` |
| Talk: notebook, exported materials, deck scripts | [`talk/`](talk/README.md) | – |

`main` is the `paper-table3` snapshot plus `talk/`; it contains the code and results of the first three rows.
Run scripts: `scripts/run_on_node.sh`, `scripts/t2t_kd_run.sh`, `scripts/t2t_ic_run.sh`.
Thought2Text code lives in `src/b2l/t2t/`, its configurations in `configs/t2t/`.

The four author-protocol Stage 2 projectors (best and last, for Mistral and Qwen) are in
[`checkpoints/t2t/`](checkpoints/t2t/README.md) with their SHA-256 checksums.

No license file has been added yet.

The rest of this file is the project README as it stood in the private repository (in Chinese). It describes the
earlier THINGS-EEG2 pipeline, stages ① to ⑧, whose code and results are also in this repository.

---

# Brain-to-Language：用大语言模型从 EEG 生成视觉描述

NYU ECE-GY 6123 Image and Video Processing 课程项目 · Qiheng Li & Juquan Li · Mentor: Chenqian Le

研究问题：被试看图时记录的 EEG（THINGS-EEG2）能否支持对所看图片的一句话描述？
做法：先把 EEG 对齐到固定的 768 维 CLIP 图像空间，比较 **A 对比学习** 与 **B MSE** 两种对齐目标；
然后冻结 EEG 模型和 LLM，只训练一个线性适配器，从 EEG 生成描述。

---

## 工作流与存储分工

```
Mac 本地 ── 管理 GitHub、阅读代码（git push / pull）
   │
Cloud Bursting OOD — VSCode Server（CPU，2 核 / 1.7 GB）── 克隆项目、配置 Python、下载数据、调试
   │
GPU 会话（A100 40GB × 1，12 核 / 85 GB）── 阶段①②（要大内存）、③ CLIP 特征、④ 对齐训练 ……
   │
保存 checkpoint、日志和实验结果 ── GitHub 只管代码；大数据和模型文件放服务器 $B2L_ROOT
```

| 放在哪 | 内容 |
|---|---|
| **GitHub（本仓库）** | 代码、配置、Slurm 脚本、**固定的数据划分文件** `splits/`、阶段①对应表 `metadata/`、小体积结果摘要 `results/` |
| **服务器 `$B2L_ROOT`**（默认 `/scratch/$USER/b2l`） | 原始 EEG 与图片、处理后的数组、CLIP 特征、checkpoint、Slurm 日志、完整实验输出 |

```
$B2L_ROOT/
├── envs/b2l/                      conda 环境
├── cache/huggingface/             HF 模型与数据缓存
├── data/
│   ├── raw/things-eeg2/           Preprocessed_data_250Hz/sub-01/、images/、image_metadata.npy、checksums_*.json
│   ├── processed/sub-01/          manifest_*.csv、stage1_audit.*、eeg_{train,test}_avg.npy、stage2_report.json
│   └── features/                  clip_vitl14_{train,test}.npy + *_files.txt
├── checkpoints/stage4/sub-01/<route>_seed2023/{best,last}.pt
├── results/stage4/sub-01/<route>_seed2023/{metrics.csv,summary.json,config.yaml,train.log}
└── logs/slurm/
```

## Pipeline 与进度

```mermaid
flowchart TD
  S1["① 数据准备与身份核对<br/>EEG、图片、CLIP 特征一一对应"] --> S2["② EEG 整理与数据划分<br/>重复试次平均；固定训练/验证/测试集"]
  S1 --> S3["③ 准备图片监督信号<br/>768 维 CLIP 特征与图片描述"]
  S2 --> S4["④ 训练两条 EEG 语义对齐路线<br/>A：对比学习；B：MSE"]
  S3 --> S4
  S4 --> S5["⑤ 图像检索评估"]
  S4 --> S6["⑥ 训练各自的语言适配器<br/>冻结 EEG 模型与 LLM"]
  S3 --> S6
  S6 --> S7["⑦ 从 EEG 生成描述"]
  S5 --> S8["⑧ 综合比较与复现"]
  S7 --> S8
```

| 阶段 | 内容 | 状态 | 入口 |
|---|---|---|---|
| ① | EEG 条件 → 图片 ID → 特征行号对应表 + 核对报告 | ✅ sub-01 已跑：30 通过 / 0 失败 / 3 警告 | `scripts/stage1_build_manifest.py` |
| ② | 重复试次平均、`N×1×63×250`、seed 2023 划分 15800/740/200 | ✅ sub-01 已跑，划分文件已入库 | `scripts/stage2_prepare_eeg.py` |
| ③ | 768 维 CLIP 特征（ViT-L/14）｜每张图片一句参考描述 | ✅ 特征已提取（16540 + 200）；描述已生成（16,540 + 200 条，Qwen2.5-VL-7B，98.1% 含物体名，未人工核对）；另有一套简短描述 `qwen25vl7b_simple`（平均 7 个词，只写主要物体和它们的关系） | `scripts/stage3_extract_clip.py`、`scripts/stage3_make_captions.py` |
| ④ | TSConv + Projector，路线 A 对比 / 路线 B MSE | ✅ sub-01 两条路线各训练 20 epoch，结果见 [`results/`](results/README.md) | `scripts/stage4_train_align.py` |
| ⑤ | 200 选 1 检索、置信区间、打乱/移位对照、错误案例 | ✅ sub-01 已评估：路线 A Top-1 17.5% / Top-5 43.5%，路线 B 1.5% / 6.5%（[`results/`](results/README.md)） | `scripts/stage5_eval_retrieval.py` |
| ⑥ | 线性适配器 768 → LLM 输入嵌入（冻结 Qwen2.5-7B-Instruct） | ✅ sub-01 两条路线各训练一个 Adapter：验证集描述损失 A 2.32 / B 2.23（打乱 EEG 后 2.53 / 2.35），但生成的描述几乎说不出正确的物体（[`results/`](results/README.md)） | `scripts/stage6_train_adapter.py` |
| ⑦ | EEG + 固定提示词 → 一句描述 | ✅ sub-01 两条路线各为 200 个测试条件生成了一句（全部正常结束）；说出正确物体名的：路线 A 1 句、路线 B 0 句，完整评估在阶段⑧（[`results/`](results/README.md)） | `scripts/stage7_generate.py` |
| ⑧ | 按 Thought2Text 的指标评估描述（BLEU、ROUGE、METEOR、BERTScore、流畅度/充分性）+ CLIPScore + 打乱 EEG 对照 + 最终对比 | ✅ sub-01：ROUGE-1 24.3 / 25.9，充分性 1.14 / 1.11（满分 5）；比打乱 EEG 略高，区间不含 0（[`results/`](results/README.md)） | `scripts/stage8_evaluate.py` |

追加实验（`v2_imgpre_qwen25_7b`）：先用 CLIP 图片向量教 Adapter，再换成 EEG。给图片向量时同一个 Adapter 在测试集上能说对 39% 的物体，
换成 EEG 向量后仍然基本说不对，说明瓶颈在 EEG 向量而不在 Adapter（[`results/`](results/README.md)）。

各阶段细节见 [`docs/stages.md`](docs/stages.md)；各阶段保存的文件和每个指标的含义见 [`docs/metrics.md`](docs/metrics.md)；
Thought2Text 原数据集与原方法完整双轨复现（`author` vs `clean`）见 [`docs/thought2text_reproduction.md`](docs/thought2text_reproduction.md)。

## 从零开始（第一次）

完整步骤和集群上的实际限制见 [`docs/setup_from_scratch.md`](docs/setup_from_scratch.md)。最短路径：

```bash
# ---- Mac 本地 ----
git clone https://github.com/GITHUB_USER/thought2text-eeg-captions.git

# ---- OOD Code Server，CPU 会话（Partition: interactive）----
cd /scratch/$USER && git clone https://github.com/GITHUB_USER/thought2text-eeg-captions.git && cd EEG_brain-to-language
PIP_NO_CACHE_DIR=1 bash scripts/setup/00_create_env.sh # Miniforge + conda env + PyTorch
source configs/env.sh && b2l_activate
python scripts/smoke_test.py                           # 合成数据跑通 ①→②→④
bash scripts/setup/01_download_eeg.sh                  # sub-01 EEG + SHA-256
bash scripts/setup/02_download_images.sh               # 图片 + image_metadata.npy
bash scripts/setup/03_cache_clip.sh                    # CLIP 权重缓存
B2L_NV_VERSION=610.43.02 bash scripts/setup/04_nvidia_userspace_libs.sh   # 容器里用 GPU 需要的驱动库

# ---- 关掉 CPU 会话，开 GPU 会话（GPUs: 1，Partition: c12m85-a100-1，1 小时）----
cd /scratch/$USER/EEG_brain-to-language && mkdir -p ~/b2l_logs
nohup bash scripts/run_on_node.sh check stage1 stage2 stage3 > ~/b2l_logs/run.log 2>&1 &            # ①②③，约 4 分钟
nohup bash scripts/run_on_node.sh check smoke stage4_sweep select collect > ~/b2l_logs/run.log 2>&1 &  # ④ 学习率搜索
cat /scratch/$USER/b2l/logs/node/STATUS                # 出现 ALL_DONE 后取消会话
```

之后每次打开终端：`cd /scratch/$USER/EEG_brain-to-language && source configs/env.sh && b2l_activate`

## 仓库结构

```
EEG_brain-to-language/
├── configs/              YAML 配置（_base_ 继承，${B2L_ROOT} 展开）+ env.sh 路径约定
├── docs/                 工作流、从零部署、各阶段说明
├── metadata/<subject>/   阶段①生成的对应表与核对报告（小文件，入库共享）
├── metadata/captions/    阶段③生成的参考描述（每张图片一句）
├── splits/               固定的训练/验证划分（入库，所有路线共用）
├── results/              小体积结果摘要与图（入库）；完整输出在 $B2L_ROOT/results
├── scripts/
│   ├── setup/            00 环境 → 01 EEG → 02 图片 → 03 CLIP 权重 → 04 GPU 驱动库 → 05 描述模型与 LLM 权重 → 06 评估用的包和评分模型
│   ├── run_on_node.sh    在 OOD 会话里按顺序跑各阶段
│   ├── stage1_build_manifest.py
│   ├── stage2_prepare_eeg.py
│   ├── stage3_extract_clip.py
│   ├── stage3_make_captions.py   每张图片一句参考描述
│   ├── stage4_train_align.py
│   ├── stage4_select.py  在一组运行里为每条路线挑出验证集最好的一次
│   ├── stage5_eval_retrieval.py
│   ├── stage6_train_adapter.py   每条路线一个线性 Adapter（EEG 向量 → LLM 的一个 soft prompt）
│   ├── stage6_report.py / stage6_stats.py   重算文字指标；验证集置信区间与配对比较（只用 CPU）
│   ├── stage7_generate.py        测试集 EEG → 每条路线每个条件一句描述
│   ├── stage8_evaluate.py        按 Thought2Text 的指标评估描述，输出最终对比
│   ├── compare_tags.py           两组 Adapter 在同一批条件上的配对比较（只用 CPU）
│   └── smoke_test.py
├── slurm/                submit.sh + 各阶段 sbatch
├── src/b2l/              data/（读取、对应表、划分、描述）、models/（TSConv+Projector、Adapter）、losses.py、
│                         train_align.py（阶段④）、eval_retrieval.py（阶段⑤）、train_adapter.py（阶段⑥）、generate_captions.py（阶段⑦）、
│                         text_eval.py + evaluate_captions.py（阶段⑧）
└── tests/                pytest
```

## 协作约定

- `main` 分支保持可运行；新功能开分支 `feat/<stage>-<desc>`，合并前跑 `pytest` 和 `smoke_test.py`。
- 不提交数据、特征、checkpoint（`.gitignore` 已拦截 `*.npy *.pt` 等）。
- 每次正式实验：提交代码 → 记下 commit hash（会自动写进 `summary.json` 和 checkpoint）→ 把 `summary.json` 复制到 `results/`。
- 测试集的 200 个条件只在阶段⑤按验证集选定模型之后评估一次，不能拿来调参。

## 参考

THINGS-EEG2 (Gifford et al., 2022) · NICE-EEG (Song et al., ICLR 2024) · CLIP (Radford et al., 2021) ·
Thought2Text (Mishra et al., NAACL Findings 2025) · BLIP-2 (Li et al., 2023) · CLIPScore (Hessel et al., 2021)
