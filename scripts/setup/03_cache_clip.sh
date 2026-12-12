#!/usr/bin/env bash
# 第 3 步：提前把 CLIP ViT-L/14 权重缓存到 $HF_HOME（约 1.7 GB），之后提特征就不用再下载。
# 只下载文件、不把模型加载进内存（interactive 分区的会话只有约 1.7 GB 内存）。
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO"; source configs/env.sh; b2l_activate
python -c '
from huggingface_hub import snapshot_download
name = "openai/clip-vit-large-patch14"
path = snapshot_download(name, allow_patterns=["*.json", "*.txt", "model.safetensors"])
print("cached", name, "->", path)
'
