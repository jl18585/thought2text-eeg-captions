#!/bin/bash
#SBATCH --job-name=b2l_stage3_clip
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=00:45:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source configs/env.sh; b2l_activate
nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/stage3_extract_clip.py --config configs/stage3_clip.yaml
