#!/usr/bin/env bash
# 第 7 步：准备 Thought2Text 原任务数据（CVPR2017 40 类 ImageNet-EEG + 素描图 + GPT-4o 描述）
# 与所需模型缓存（CLIP ViT-B/32、可选 LLM 权重、可选 openai 评分依赖）。
#
# 用法：
#   bash scripts/setup/07_download_thought2text.sh data          # 从作者 Google Drive 下载所需文件到 $B2L_ROOT/data/raw/thought2text（可重跑续传；T2T_FETCH_RGB=1 另取原图）
#   bash scripts/setup/07_download_thought2text.sh clip          # 缓存 openai/clip-vit-base-patch32
#   bash scripts/setup/07_download_thought2text.sh llms          # 缓存 Qwen2.5-7B / Mistral-7B-v0.3 / Llama-3-8B（后两者需 HF_TOKEN）
#   bash scripts/setup/07_download_thought2text.sh openai        # 安装 openai SDK（用于 GPT-4o 评分）
#   bash scripts/setup/07_download_thought2text.sh audit         # 核验数据文件与 7959/1994/1987 划分
#   bash scripts/setup/07_download_thought2text.sh all           # 顺序执行 data + clip + audit
#
# 若 Google Drive 触发配额限制，可在本地浏览器下载作者链接并解压到 $B2L_ROOT/data/raw/thought2text/：
#   https://drive.google.com/drive/folders/1XqV6MMl28iYXkQBMEFHfEXllGmCbqpOu?usp=sharing
# 期望目录结构：
#   $B2L_ROOT/data/raw/thought2text/block/eeg_55_95_std.pth
#   $B2L_ROOT/data/raw/thought2text/block/block_splits_by_image_all.pth
#   $B2L_ROOT/data/raw/thought2text/block/block_splits_by_image_single.pth
#   $B2L_ROOT/data/raw/thought2text/images/<synset>/<image_name>{_sketch.JPEG,.JPEG,_caption.txt}

set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO"
source configs/env.sh
b2l_activate

T2T_DATA="${B2L_ROOT}/data/raw/thought2text"
GDRIVE_URL="https://drive.google.com/drive/folders/1XqV6MMl28iYXkQBMEFHfEXllGmCbqpOu"

do_data() {
  mkdir -p "$T2T_DATA"
  if ! python -c "import gdown" >/dev/null 2>&1; then
    pip install --quiet gdown
  fi
  # 只取本流水线读取的文件（55–95 Hz 的 EEG、两个划分文件、每张图的素描图和描述），并行下载；
  # 已在磁盘上的文件会保留，所以中断或被 Google Drive 限流后重跑同一条命令即可续传。
  # 整个文件夹还有另外三个 1.5–3 GB 的 EEG 文件和每张图约五张频谱图，逐个下载要几个小时，这里不取。
  echo "Fetching Thought2Text processed dataset from Google Drive into $T2T_DATA ..."
  python scripts/setup/t2t_fetch_drive.py --out "$T2T_DATA" --workers "${T2T_FETCH_WORKERS:-6}" ${T2T_FETCH_RGB:+--rgb}
  ls -la "$T2T_DATA"
}

do_clip() {
  python - <<'PY'
import time
from huggingface_hub import snapshot_download
t0 = time.time()
p = snapshot_download("openai/clip-vit-base-patch32", allow_patterns=["*.json", "*.txt", "*.safetensors", "*.bin"])
print(f"cached openai/clip-vit-base-patch32 -> {p} ({time.time() - t0:.0f}s)", flush=True)
PY
}

do_llms() {
  # 默认按 T2T_CACHE_LLMS（空格分隔）缓存；Mistral/Llama 需先 export HF_TOKEN=...
  local models="${T2T_CACHE_LLMS:-Qwen/Qwen2.5-7B-Instruct mistralai/Mistral-7B-Instruct-v0.3 meta-llama/Meta-Llama-3-8B-Instruct}"
  python - $models <<'PY'
import sys, time
from huggingface_hub import snapshot_download
for m in sys.argv[1:]:
    t0 = time.time()
    try:
        p = snapshot_download(m, allow_patterns=["*.json", "*.txt", "*.safetensors", "*.jinja", "*.model"])
        print(f"cached {m} -> {p} ({time.time() - t0:.0f}s)", flush=True)
    except Exception as exc:
        print(f"WARN failed to cache {m}: {exc}", flush=True)
PY
}

do_openai() {
  pip install --quiet "openai>=1.40"
}

do_audit() {
  python scripts/t2t_audit_data.py --config configs/t2t/base.yaml
}

[ $# -gt 0 ] || set -- all
for action in "$@"; do
  case "$action" in
    data)   do_data ;;
    clip)   do_clip ;;
    llms)   do_llms ;;
    openai) do_openai ;;
    audit)  do_audit ;;
    all)    do_data; do_clip; do_audit ;;
    *) echo "Unknown action: $action" >&2; exit 2 ;;
  esac
done
