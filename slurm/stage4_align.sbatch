#!/bin/bash
# 由 slurm/submit.sh stage4 <contrastive|mse> 提交；ROUTE 通过 --export 传入。
# 额外覆盖参数：EXTRA_SET="train.epochs=40 train.select_by=val_top1"
#SBATCH --job-name=b2l_stage4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=01:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source configs/env.sh; b2l_activate
: "${ROUTE:?set ROUTE=contrastive or ROUTE=mse}"
nvidia-smi --query-gpu=name,memory.total --format=csv
# shellcheck disable=SC2086
python scripts/stage4_train_align.py --config "configs/stage4_${ROUTE}.yaml" --set ${EXTRA_SET:-}
