#!/usr/bin/env python
"""Export qualitative stimulus images and a single-sample instrumented full-pipeline trace for the report & notebook.

Usage:
    python scripts/exp_export_report_assets.py --config configs/exp_gate3_dual_llm_v3.yaml
    python scripts/exp_export_report_assets.py --config configs/exp_gate3_dual_llm_v3.yaml --trace-split test --trace-cond-idx 42
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from b2l.config import load_config  # noqa: E402
from b2l.export_trace import export_report_assets  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/exp_gate3_dual_llm_v3.yaml")
    ap.add_argument("--trace-split", choices=["test", "val"], default="test")
    ap.add_argument("--trace-cond-idx", type=int, default=None, help="Fixed cond_idx to trace (auto-selected if omitted)")
    ap.add_argument("--val-qual-conds", nargs="*", type=int, default=None)
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    export_report_assets(
        cfg,
        trace_split=args.trace_split,
        trace_cond_idx=args.trace_cond_idx,
        val_qual_conds=args.val_qual_conds,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
