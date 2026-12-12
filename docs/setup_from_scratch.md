# 从零部署：Mac → Cloud Bursting OOD → GPU

仓库：<https://github.com/GITHUB_USER/thought2text-eeg-captions>

本文按 2026-11-22 在 NYU burst 集群上实际跑通的过程写成。

## 集群上的实际情况（先读这个）

| 项 | 实际值 |
|---|---|
| OOD 地址 | <https://ood.burst.hpc.nyu.edu>（校外需要 NYU VPN） |
| Slurm 账号 | `YOUR_SLURM_ACCOUNT` |
| CPU 分区 `interactive` | Code Server 会话只有 **2 核 / 约 1.7 GB 内存**：够写代码、装环境、下载数据，**不够**处理真实 EEG |
| GPU 分区 `c12m85-a100-1` | 12 核 / 85 GB / 1 张 A100；要排队 |
| Code Server 终端 | 跑在 Singularity 容器里（Fedora 39），提示符是 `Singularity>`；**没有 `sbatch` / `squeue` / `sinfo`** |
| OOD 的 Shell 应用 | 不可用 |
| 存储 | `/home/<NetID>` 和 `/scratch/<NetID>` 在各会话之间共享；本项目全部放 `/scratch` |

| GPU 在容器里 | 容器没有用 `--nv` 启动，缺 NVIDIA 用户态库，PyTorch 默认看不到 GPU；用 `scripts/setup/04_nvidia_userspace_libs.sh` 解决 |
| 同时开两个会话 | 2026-11-22 两次观察到：同时有两个会话在跑时，其中一个被系统取消（`CANCELLED ... DUE to SIGNAL Terminated`，分别在 23:11:01 和 23:21:01 UTC）。原因没有确认，**建议同一时间只开一个会话** |

所以在 OOD 里跑计算有两条路：

- **A（已验证）**：再开一个带 GPU 的 Code Server 会话，在它的终端里用 `scripts/run_on_node.sh` 按顺序跑，跑完立刻取消会话。
- **B（未验证）**：从 Mac 终端 `ssh` 到 burst 登录节点，用 `bash slurm/submit.sh ...` 提交 sbatch 作业。

## 0. Mac 本地

```bash
git clone https://github.com/GITHUB_USER/thought2text-eeg-captions.git
```

Mac 上只读代码、改代码、`git push`，不放数据、不跑训练。

## 1. 打开 CPU 会话

1. 校外先连 NYU VPN，浏览器打开 <https://ood.burst.hpc.nyu.edu>。
2. **Interactive Apps → Code Server**，填：GPUs `0`，Account `YOUR_SLURM_ACCOUNT`，Partition `interactive`，Hours `4`，**Launch**。
3. 状态变成 Running 后点 **Connect to VS Code**，`` Ctrl+` `` 打开终端。

## 2. 克隆代码、建环境（CPU 会话，约 15 分钟）

```bash
cd /scratch/$USER
git clone https://github.com/GITHUB_USER/thought2text-eeg-captions.git
cd EEG_brain-to-language
PIP_NO_CACHE_DIR=1 bash scripts/setup/00_create_env.sh
source configs/env.sh && b2l_activate
python scripts/smoke_test.py      # 合成数据：① → ② → ④ 两条路线各 2 个 epoch
python -m pytest -q
```

脚本做了什么：在 `/scratch/$USER/miniforge3` 安装 Miniforge → 在 `/scratch/$USER/b2l/envs/b2l` 建 Python 3.11 环境 →
装 `requirements.txt` → 装带 CUDA 的 PyTorch（默认 `cu126`）→ `pip install -e .`。
`PIP_NO_CACHE_DIR=1` 是为了在 1.7 GB 内存下装 PyTorch 不被杀。

之后每次新开终端：

```bash
cd /scratch/$USER/EEG_brain-to-language && source configs/env.sh && b2l_activate
```

## 3. 下载数据（CPU 会话，约 5 分钟）

```bash
bash scripts/setup/01_download_eeg.sh       # sub-01 EEG + 记录 HF 列出的 SHA-256
bash scripts/setup/02_download_images.sh    # 图片（校验 SHA-256）+ 官方 image_metadata.npy
bash scripts/setup/03_cache_clip.sh         # CLIP ViT-L/14 权重（只下载，不加载）
B2L_NV_VERSION=610.43.02 bash scripts/setup/04_nvidia_userspace_libs.sh   # GPU 驱动库（见下）
```

`04_nvidia_userspace_libs.sh` 从 NVIDIA 官网下载与节点内核驱动同版本的安装包（461 MB），只解压、不安装、不需要 root，
把 `libcuda` 等用户态库放到 `/scratch/$USER/b2l/nvidia-libs/<版本>/`。`configs/env.sh` 发现版本匹配时自动加进 `LD_LIBRARY_PATH`。
节点驱动版本变了的话，在 GPU 会话里不带 `B2L_NV_VERSION` 再跑一次即可。

| 数据 | 来源 | 大小 |
|---|---|---|
| `preprocessed_eeg_training.npy` / `preprocessed_eeg_test.npy` | Hugging Face `LidongYang/EEG_Image_decode` | 7.8 GB / 1.9 GB |
| 图片 `images_set.tar.gz` | 同上 | 约 0.8 GB |
| `image_metadata.npy` | OSF `y63gw`（THINGS-EEG2 官方 Image set） | < 1 MB |
| CLIP ViT-L/14 | Hugging Face `openai/clip-vit-large-patch14` | 约 1.7 GB |

## 4. 跑阶段 ①②③④（GPU 会话）

训练 EEG 文件是 7.8 GB 的 float64 数组，要整个读进内存，所以 ①② 也必须在大内存会话里跑。

1. 先把 CPU 会话 Cancel 掉，然后在 OOD 里开一个 Code Server：GPUs `1`，Account `YOUR_SLURM_ACCOUNT`，Partition `c12m85-a100-1`，Hours `1`。
2. 排到后 **Connect to VS Code**，在终端里：

```bash
cd /scratch/$USER/EEG_brain-to-language && git pull
mkdir -p ~/b2l_logs
nohup bash scripts/run_on_node.sh check stage1 stage2 stage3 stage4 collect > ~/b2l_logs/run.log 2>&1 &
cat /scratch/$USER/b2l/logs/node/STATUS      # 反复看这个文件，直到出现 ALL_DONE 或 FAIL
```

3. 看到 `ALL_DONE` 后，回到 OOD 的 **My Interactive Sessions**，把这个 GPU 会话 **Cancel** 掉，否则会一直扣 GPU 时长。

2026-11-22 的实际耗时（A100）：check 29 s、① 105 s、② 14 s、③ 58 s、④ 两条路线 58 s + 39 s，合计约 5 分钟。
`check.log` 里应看到 `cuda available:True` 和 `NVIDIA A100-SXM4-40GB`。

每一步的完整输出在 `/scratch/$USER/b2l/logs/node/<step>.log`。①跑完后看 `metadata/sub-01/stage1_audit.md`：不能有 ❌，⚠️ 逐条读一遍。

## 4b. 参考描述和阶段⑥（GPU 会话，约 1 小时 20 分钟）

需要先跑完阶段④和 `select`。两个模型都公开下载、不需要 HF token，共约 32 GB，放在 `/scratch` 的 `$HF_HOME`。

```bash
cd /scratch/$USER/EEG_brain-to-language; git pull -q
# ① 测试、冒烟测试、下载描述模型，先给 12 张图试写描述（约 6 分钟）
nohup bash scripts/run_on_node.sh check tests smoke cache_vlm captions_trial > ~/b2l_logs/run.log 2>&1 &
cat /scratch/$USER/b2l/logs/node/captions_trial.log          # 看看描述的样子
# ② 16,740 条描述（约 27 分钟）→ 下载 LLM → 两条路线的 Adapter（约 33 分钟）→ 收集小文件
nohup bash scripts/run_on_node.sh captions cache_llm stage6 collect > ~/b2l_logs/run.log 2>&1 &
```

描述生成可以断点续跑；阶段⑥已经完成的路线（有 `summary.json`）再次运行时会跳过，要重训加 `--force`。

阶段⑦（测试集生成描述，约 5 分钟）：`nohup bash scripts/run_on_node.sh tests smoke stage7 collect > ~/b2l_logs/run.log 2>&1 &`。
同一个 tag 只生成一次，再跑会被拒绝。

阶段⑧（评估，约 12 分钟）：`nohup bash scripts/run_on_node.sh eval_setup tests smoke stage8 collect > ~/b2l_logs/run.log 2>&1 &`。
`eval_setup` 安装 `rouge`、`nltk`、`bert-score`，下载 nltk 数据和评分模型 `microsoft/phi-4`（约 29 GB，公开下载）。

## 5. 把小结果同步回 GitHub

`run_on_node.sh collect` 把每次运行的小文件复制到仓库的 `results/`，对应表和核对报告在 `metadata/`。在服务器上：

```bash
cd /scratch/$USER/EEG_brain-to-language
git add metadata results && git commit -m "sub-01: ..." && git push origin main
```

服务器上的推送凭证（Deploy key 或个人凭证）由使用者自己配置，这里不记录。

checkpoint（`*.pt`）和 `val_predictions.npz` 留在服务器，不进 git。

## 日常循环

```
Mac 改代码 → git push
CPU 会话   → git pull → 读代码、调试、python scripts/smoke_test.py
GPU 会话   → nohup bash scripts/run_on_node.sh <steps> → 跑完取消会话
结果       → results/ 和 metadata/ → git push
```

## 常见问题

| 现象 | 处理 |
|---|---|
| 终端里 `sbatch: command not found` | 正常，Code Server 终端在容器里。用上面的路线 A，或从 Mac `ssh` 到 burst 登录节点提交 |
| `Environment variable ${B2L_ROOT} is not set` | 先 `source configs/env.sh` |
| 进程显示 `Killed` | 内存不够。`interactive` 会话只有 1.7 GB，真实数据要在 `c12m85-a100-1` 会话里跑 |
| `torch.cuda.is_available()` 为 False | CPU 会话里是正常的；GPU 会话里也是 False 就运行 `bash scripts/setup/04_nvidia_userspace_libs.sh`，再 `source configs/env.sh` |
| 会话突然断开，VS Code 一直 "Attempting to reconnect" | 回 My Interactive Sessions 看状态；如果是 Completed 说明作业被取消了。`/scratch` 里的文件都在，重开会话后接着跑 |
| GPU 会话一直 Queued | 该分区全校课程共用，高峰期要等；可以先关掉页面，排到后在 My Interactive Sessions 里连接 |
