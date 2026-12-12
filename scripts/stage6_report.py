#!/usr/bin/env python
"""Stage 6 — 重新计算文字指标并重写对比表（只用 CPU，不加载 LLM）.

Recomputes "object named" and word overlap from each route's val_captions.csv with the current scoring rules,
updates summary.json and rewrites comparison.md. Losses, captions and checkpoints are not touched.

Usage:
    python scripts/stage6_report.py --config configs/stage6_adapter.yaml
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from b2l.adapter_report import rebuild_report  # noqa: E402
from b2l.config import load_config  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/stage6_adapter.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    out_root = Path(cfg["experiment"]["output_root"]) / "results" / "stage6" / cfg["subject"] / cfg["adapter"]["tag"]
    print(rebuild_report(out_root))
    return 0


if __name__ == "__main__":
    sys.exit(main())
