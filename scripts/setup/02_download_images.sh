#!/usr/bin/env bash
# 第 2 步：下载 THINGS-EEG2 图片（训练 16540 张 + 测试 200 张）与官方 image_metadata.npy。
#   bash scripts/setup/02_download_images.sh
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO"; source configs/env.sh; b2l_activate

RAW="$B2L_ROOT/data/raw/things-eeg2"
DL="$RAW/downloads"
mkdir -p "$DL" "$RAW/images"

# 2a) 图片包（Hugging Face 镜像，约 780 MB）
if [ ! -f "$DL/images_set.tar.gz" ]; then
  if command -v hf >/dev/null 2>&1; then
    hf download LidongYang/EEG_Image_decode images_set.tar.gz --repo-type dataset --local-dir "$DL"
  else
    huggingface-cli download LidongYang/EEG_Image_decode images_set.tar.gz --repo-type dataset --local-dir "$DL"
  fi
fi
# 校验 SHA-256（01_download_eeg.sh 已经生成 checksums 文件）
CK="$RAW/checksums_${B2L_SUBJECT}.json"
if [ -f "$CK" ]; then
  python - "$CK" "$DL/images_set.tar.gz" <<'EOF'
import hashlib, json, sys
exp = json.load(open(sys.argv[1])).get("images_set.tar.gz")
h = hashlib.sha256()
with open(sys.argv[2], "rb") as f:
    for b in iter(lambda: f.read(1 << 24), b""):
        h.update(b)
got = h.hexdigest()
print("images_set.tar.gz sha256:", got, "OK" if got == exp else f"MISMATCH (expected {exp})")
sys.exit(0 if exp is None or got == exp else 1)
EOF
fi
echo "== extracting -> $RAW/images"
tar -xzf "$DL/images_set.tar.gz" -C "$RAW/images"
find "$RAW/images" -maxdepth 3 -type d -name "*_images" -print

# 2b) 官方 image_metadata.npy（OSF 项目 y63gw，用来独立核对图片顺序）
if [ ! -f "$RAW/image_metadata.npy" ]; then
  echo "== fetching image_metadata.npy from OSF (y63gw)"
  REMOTE="$(osf -p y63gw ls 2>/dev/null | grep -m1 'image_metadata.npy' || true)"
  if [ -n "$REMOTE" ] && osf -p y63gw fetch "$REMOTE" "$RAW/image_metadata.npy"; then
    echo "   ok: $RAW/image_metadata.npy"
  else
    echo "   !! 自动下载失败。请在浏览器打开 https://osf.io/y63gw/ → Files，下载 image_metadata.npy，"
    echo "      再用 OOD 的文件管理器上传到 $RAW/image_metadata.npy 。没有它阶段①会给出 WARN（不会中断）。"
  fi
fi
