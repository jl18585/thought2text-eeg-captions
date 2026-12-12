#!/usr/bin/env bash
# 第 6 步：阶段⑧（按 Thought2Text 的评估代码）需要的包、nltk 数据和评分模型。
#   - pip: rouge、nltk、bert-score（与 Thought2Text 的评估 notebook 用的是同样的包）
#   - nltk 数据（punkt、wordnet）下载到 $HF_HOME/../nltk_data
#   - 评分模型 microsoft/phi-4（MIT，约 29 GB）和 BERTScore 用的 roberta-large（约 1.4 GB）下载到 $HF_HOME
# 用法：bash scripts/setup/06_eval_packages.sh [评分模型名]
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO"; source configs/env.sh; b2l_activate
PIP_NO_CACHE_DIR=1 pip install -q "rouge>=1.0.1" "nltk>=3.8" "bert-score>=0.3.12"
export HF_HUB_DISABLE_XET=1
JUDGE="${1:-microsoft/phi-4}"
python - "$JUDGE" <<'PY'
import sys, time
sys.path.insert(0, "src")
from b2l.text_eval import ensure_nltk_data, package_versions
print("nltk data ->", ensure_nltk_data())
print("packages:", package_versions())
from huggingface_hub import snapshot_download
# BERTScore (lang="en") loads "roberta-large"; that short name is an alias of FacebookAI/roberta-large and the
# hub's xet download fails for the alias, so both names are fetched with the classic download path.
for name, pats in ((sys.argv[1], ["*.json", "*.txt", "*.safetensors", "*.jinja", "*.model"]),
                   ("FacebookAI/roberta-large", ["config.json", "tokenizer*.json", "vocab.json", "merges.txt", "model.safetensors"]),
                   ("roberta-large", ["config.json", "tokenizer*.json", "vocab.json", "merges.txt", "model.safetensors"])):
    t0 = time.time()
    try:
        path = snapshot_download(name, allow_patterns=pats)
        print(f"cached {name} -> {path} ({time.time() - t0:.0f}s)", flush=True)
    except Exception as e:
        print(f"could not cache {name}: {type(e).__name__}: {str(e)[:160]}", flush=True)
        if name == sys.argv[1]:
            raise
PY
du -sh "$HF_HOME" 2>/dev/null || true
