#!/usr/bin/env python3
"""Audit the downloaded CVPR2017 / Thought2Text dataset files, splits, images, and captions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from b2l.config import load_config
from b2l.t2t.dataset import audit_cvpr2017
from b2l.utils import save_json


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit CVPR2017 Thought2Text dataset")
    ap.add_argument("--config", default="configs/t2t/base.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--out", default=None, help="Optional JSON report path")
    args = ap.parse_args()

    cfg = load_config(args.config, overrides=args.set)
    d = cfg["data"]
    report = audit_cvpr2017(
        eeg_dataset_path=d["eeg_dataset"],
        splits_all_path=d["splits_all_path"],
        image_dir=d["image_dir"],
        splits_single_path=d.get("splits_single_path"),
        split_num=int(d.get("split_num", 0)),
        time_low=int(d.get("time_low", 20)),
        time_high=int(d.get("time_high", 460)),
        len_min=int(d.get("len_min", 450)),
        len_max=int(d.get("len_max", 600)),
    )
    out_path = Path(args.out) if args.out else Path(cfg["experiment"]["output_root"]) / "results" / "t2t" / "data_audit.json"
    save_json(report, out_path)
    print(json.dumps(report, indent=2, ensure_ascii=False))

    missing = report["missing_files"]
    if missing["sketch_jpeg"] > 0 or missing["caption_txt"] > 0:
        print(f"ERROR: missing required files: {missing}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
