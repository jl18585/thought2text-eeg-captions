#!/usr/bin/env bash
# 第 1 步：下载 Subject 01 的 63 通道 / 250 Hz 预处理 EEG（约 5–10 GB）及其 SHA-256。
#   bash scripts/setup/01_download_eeg.sh            # 默认 sub-01
#   B2L_SUBJECT=sub-02 bash scripts/setup/01_download_eeg.sh
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO"; source configs/env.sh; b2l_activate

DEST="$B2L_ROOT/data/raw/things-eeg2"
mkdir -p "$DEST"
INCLUDE="Preprocessed_data_250Hz/${B2L_SUBJECT}/*"
echo "== downloading $INCLUDE -> $DEST"

if command -v hf >/dev/null 2>&1; then
  hf download LidongYang/EEG_Image_decode --repo-type dataset --include "$INCLUDE" --local-dir "$DEST"
else
  huggingface-cli download LidongYang/EEG_Image_decode --repo-type dataset --include "$INCLUDE" --local-dir "$DEST"
fi

python scripts/setup/fetch_hf_checksums.py --subject "$B2L_SUBJECT" --out-dir "$DEST"
ls -lh "$DEST/Preprocessed_data_250Hz/${B2L_SUBJECT}"
