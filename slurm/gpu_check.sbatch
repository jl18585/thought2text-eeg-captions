#!/bin/bash
#SBATCH --job-name=b2l_gpu_check
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=00:15:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source configs/env.sh; b2l_activate
hostname; nvidia-smi
python scripts/setup/check_env.py
python -c "import torch; x=torch.randn(4096,4096,device='cuda'); print('matmul ok', float((x@x).mean()))"
