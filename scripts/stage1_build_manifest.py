#!/usr/bin/env python
"""Stage 1 — 数据准备与身份核对：EEG 条件 -> 图片 ID -> CLIP 特征行号.

Outputs ($B2L_ROOT/data/processed/<subject>/):
    manifest_train.csv, manifest_test.csv, stage1_audit.json, stage1_audit.md
and a copy of the (small) manifests + audit in the repo under metadata/ so the team shares one table.

Usage:
    python scripts/stage1_build_manifest.py --config configs/data.yaml
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from b2l.config import REPO_ROOT, load_config  # noqa: E402
from b2l.data.manifest import audit_to_markdown, build_manifest  # noqa: E402
from b2l.utils import save_json  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. expected.n_train=40")
    ap.add_argument("--skip-hash", action="store_true", help="skip SHA-256 of the multi-GB EEG files")
    ap.add_argument("--no-repo-copy", action="store_true", help="do not copy manifests into metadata/")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    out = Path(cfg["paths"]["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)

    df_tr, df_te, audit = build_manifest(cfg, skip_hash=args.skip_hash)
    df_tr.to_csv(out / "manifest_train.csv", index=False)
    df_te.to_csv(out / "manifest_test.csv", index=False)
    save_json({"ok": audit.ok, "summary": audit.summary(), "checks": audit.checks, "info": audit.info},
              out / "stage1_audit.json")
    md = audit_to_markdown(audit)
    (out / "stage1_audit.md").write_text(md)
    print(md)

    if not args.no_repo_copy:
        meta = REPO_ROOT / "metadata" / cfg["subject"]
        meta.mkdir(parents=True, exist_ok=True)
        for f in ("manifest_train.csv", "manifest_test.csv", "stage1_audit.md"):
            shutil.copy(out / f, meta / f)
        print(f"[stage1] copied manifests + audit to {meta} (commit these)")

    print(f"[stage1] {'OK' if audit.ok else 'FAILED'} -> {out}")
    return 0 if audit.ok else 1


if __name__ == "__main__":
    sys.exit(main())
