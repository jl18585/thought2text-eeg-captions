#!/usr/bin/env bash
# OOD 的 Code Server 容器没有用 --nv 启动：/dev/nvidia0 在，但容器里没有 NVIDIA 用户态驱动库
# （libcuda.so.1 等），所以 PyTorch 报 cuda available=False。
#
# 本脚本从 NVIDIA 官网下载与节点内核驱动**同版本**的安装包，只解压（不安装、不需要 root），
# 取出用户态库放到 $B2L_ROOT/nvidia-libs/<版本>/。configs/env.sh 在版本匹配时会自动把它加进
# LD_LIBRARY_PATH。删掉该目录即可还原。
#
# 在带 GPU 的 Code Server 会话里运行一次：
#   bash scripts/setup/04_nvidia_userspace_libs.sh
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO"; source configs/env.sh

# 也可以在 CPU 会话里提前准备好（省 GPU 会话的时间）：B2L_NV_VERSION=610.43.02 bash scripts/setup/04_...sh
if [ -n "${B2L_NV_VERSION:-}" ]; then
  VER="$B2L_NV_VERSION"
elif [ -r /proc/driver/nvidia/version ]; then
  VER="$(grep NVRM /proc/driver/nvidia/version | grep -oE '[0-9]+\.[0-9]+(\.[0-9]+)?' | head -1)"
else
  echo "这里没有 NVIDIA 内核驱动：请在带 GPU 的会话里运行，或用 B2L_NV_VERSION=<版本> 指定"; exit 1
fi
DEST="$B2L_ROOT/nvidia-libs/$VER"
echo "== kernel driver $VER -> $DEST"

if [ ! -e "$DEST/libcuda.so.1" ]; then
  TMP="$(mktemp -d)"
  RUN="NVIDIA-Linux-x86_64-$VER.run"
  curl -fSL -o "$TMP/$RUN" "https://us.download.nvidia.com/XFree86/Linux-x86_64/$VER/$RUN"
  sh "$TMP/$RUN" --extract-only --target "$TMP/x" > /dev/null
  mkdir -p "$DEST"
  for f in "$TMP/x"/libcuda.so.* "$TMP/x"/libnvidia-ml.so.* "$TMP/x"/libnvidia-nvvm.so.* \
           "$TMP/x"/libnvidia-ptxjitcompiler.so.* "$TMP/x"/nvidia-smi; do
    [ -e "$f" ] && cp "$f" "$DEST/"
  done
  # SONAME 链接（libcuda.so.1 等）
  ldconfig -n "$DEST" 2> /dev/null || true
  [ -e "$DEST/libcuda.so.1" ] || ln -sf "libcuda.so.$VER" "$DEST/libcuda.so.1"
  [ -e "$DEST/libnvidia-ml.so.1" ] || ln -sf "libnvidia-ml.so.$VER" "$DEST/libnvidia-ml.so.1"
  rm -rf "$TMP"
fi
ls -l "$DEST"

[ -e /dev/nvidiactl ] || { echo "== 库已就绪；这个会话没有 GPU，跳过 CUDA 测试"; exit 0; }
source configs/env.sh       # 重新加载，让 LD_LIBRARY_PATH 生效
b2l_activate
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
python -c "import torch; print('cuda available:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0)); x=torch.randn(4096,4096,device='cuda'); print('matmul ok', float((x@x).mean()))"
