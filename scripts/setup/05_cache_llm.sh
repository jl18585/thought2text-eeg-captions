#!/usr/bin/env bash
# 第 5 步：把阶段③描述生成和阶段⑥用到的模型提前下载到 $HF_HOME（都在 /scratch，不占 /home）。
#   bash scripts/setup/05_cache_llm.sh vlm    # Qwen/Qwen2.5-VL-7B-Instruct，约 17 GB（生成参考描述）
#   bash scripts/setup/05_cache_llm.sh llm    # Qwen/Qwen2.5-7B-Instruct，约 15 GB（冻结的 LLM）
#   bash scripts/setup/05_cache_llm.sh        # 两个都下载
# 两个模型都是 Apache-2.0、公开下载，不需要 HF token。只下载文件，不加载模型。
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO"; source configs/env.sh; b2l_activate
df -h "$B2L_ROOT" | tail -1
python - "${@:-vlm llm}" <<'PY'
import sys, time
from huggingface_hub import snapshot_download
names = {"vlm": "Qwen/Qwen2.5-VL-7B-Instruct", "llm": "Qwen/Qwen2.5-7B-Instruct"}
for key in " ".join(sys.argv[1:]).split():
    t0 = time.time()
    path = snapshot_download(names[key], allow_patterns=["*.json", "*.txt", "*.safetensors", "*.jinja"])
    print(f"cached {names[key]} -> {path} ({time.time() - t0:.0f}s)", flush=True)
PY
du -sh "$HF_HOME" 2>/dev/null || true
