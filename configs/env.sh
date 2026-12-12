#!/usr/bin/env bash
# 统一的服务器路径约定。用法：source configs/env.sh
# 如需修改（例如换 scratch 路径），复制 configs/env.local.sh.example 为 configs/env.local.sh 再改，
# env.local.sh 不进 git。

_B2L_CFG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$_B2L_CFG_DIR/env.local.sh" ] && source "$_B2L_CFG_DIR/env.local.sh"

export B2L_REPO="${B2L_REPO:-$(dirname "$_B2L_CFG_DIR")}"
# 服务器上大文件的根目录：数据 / 特征 / checkpoint / 日志 / 结果
export B2L_ROOT="${B2L_ROOT:-/scratch/${USER:-$(id -un)}/b2l}"
export B2L_SUBJECT="${B2L_SUBJECT:-sub-01}"

# conda 装在 scratch（home 配额小）
export B2L_CONDA="${B2L_CONDA:-/scratch/${USER:-$(id -un)}/miniforge3}"
export B2L_ENV="${B2L_ENV:-$B2L_ROOT/envs/b2l}"

# 模型/数据缓存也放 scratch
export HF_HOME="${HF_HOME:-$B2L_ROOT/cache/huggingface}"
export TORCH_HOME="${TORCH_HOME:-$B2L_ROOT/cache/torch}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$B2L_ROOT/cache/pip}"

# Slurm 账号/分区：在 configs/env.local.sh 里填写（登录 burst 后用 sinfo / sacctmgr 查）
export B2L_SLURM_ACCOUNT="${B2L_SLURM_ACCOUNT:-CHANGE_ME}"
export B2L_GPU_PARTITION="${B2L_GPU_PARTITION:-CHANGE_ME}"
export B2L_CPU_PARTITION="${B2L_CPU_PARTITION:-interactive}"

# OOD Code Server 容器里没有 NVIDIA 用户态库。若已用 scripts/setup/04_nvidia_userspace_libs.sh
# 解压过与内核驱动同版本的库，并且系统里找不到 libcuda，就把它加进来。
if [ -r /proc/driver/nvidia/version ]; then
  _nv="$(grep NVRM /proc/driver/nvidia/version 2>/dev/null | grep -oE '[0-9]+\.[0-9]+(\.[0-9]+)?' | head -1 || true)"
  if [ -n "$_nv" ] && [ -e "$B2L_ROOT/nvidia-libs/$_nv/libcuda.so.1" ] \
     && ! { ldconfig -p 2>/dev/null | grep -q 'libcuda\.so\.1'; }; then
    case ":${LD_LIBRARY_PATH:-}:" in
      *":$B2L_ROOT/nvidia-libs/$_nv:"*) ;;
      *) export LD_LIBRARY_PATH="$B2L_ROOT/nvidia-libs/$_nv${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
         export PATH="$B2L_ROOT/nvidia-libs/$_nv:$PATH" ;;
    esac
  fi
  unset _nv
fi

b2l_activate() {
  # conda 的激活脚本在 `set -u` 下会报未定义变量，这里临时关闭
  local _had_u=0
  case $- in *u*) _had_u=1; set +u ;; esac
  # shellcheck disable=SC1091
  source "$B2L_CONDA/etc/profile.d/conda.sh"
  conda activate "$B2L_ENV"
  [ "$_had_u" = 1 ] && set -u
  return 0
}
