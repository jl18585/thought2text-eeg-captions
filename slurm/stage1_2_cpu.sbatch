#!/bin/bash
# 阶段①②只需要 CPU + 内存（训练 EEG 文件解压到内存约 4–8 GB）。也可以直接在 OOD VSCode 终端里跑。
#SBATCH --job-name=b2l_stage1_2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source configs/env.sh; b2l_activate
python scripts/stage1_build_manifest.py --config configs/data.yaml
python scripts/stage2_prepare_eeg.py --config configs/stage2_prepare.yaml
