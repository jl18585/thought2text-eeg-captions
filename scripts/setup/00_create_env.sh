#!/usr/bin/env bash
# 第 0 步：在 Cloud Bursting OOD 的 VSCode Server 终端里（CPU 即可）从零创建环境。
#   bash scripts/setup/00_create_env.sh
# 可选：TORCH_CUDA=cu124 bash scripts/setup/00_create_env.sh   （默认 cu126，A100 可用）
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO"
source configs/env.sh

echo "== B2L_ROOT = $B2L_ROOT"
mkdir -p "$B2L_ROOT"/{data/raw,data/processed,data/features,cache,envs,checkpoints,results,logs/slurm}

# 1) Miniforge（装在 scratch，避免 home 配额不足）
if [ ! -x "$B2L_CONDA/bin/conda" ]; then
  echo "== installing Miniforge -> $B2L_CONDA"
  tmp="$(mktemp -d)"
  curl -fsSL -o "$tmp/miniforge.sh" \
    https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
  bash "$tmp/miniforge.sh" -b -p "$B2L_CONDA"
  rm -rf "$tmp"
fi
set +u   # conda 激活脚本与 set -u 不兼容
# shellcheck disable=SC1091
source "$B2L_CONDA/etc/profile.d/conda.sh"

# 2) conda 环境（Python + 非 CUDA 依赖）
if [ ! -d "$B2L_ENV" ]; then
  echo "== creating env -> $B2L_ENV"
  conda env create -p "$B2L_ENV" -f environment.yml
else
  echo "== env exists, updating pip requirements"
  conda activate "$B2L_ENV"
  pip install -r requirements.txt
fi
conda activate "$B2L_ENV"
set -u

# 3) PyTorch（官方 CUDA wheel）
TORCH_CUDA="${TORCH_CUDA:-cu126}"
if ! python -c "import torch" 2>/dev/null; then
  echo "== installing torch ($TORCH_CUDA)"
  pip install torch torchvision --index-url "https://download.pytorch.org/whl/${TORCH_CUDA}"
fi

# 4) 本项目包（可编辑安装）
pip install -e .

# 5) 检查
python scripts/setup/check_env.py
echo
echo "== done. 之后每次打开终端："
echo "   cd $REPO && source configs/env.sh && b2l_activate"
