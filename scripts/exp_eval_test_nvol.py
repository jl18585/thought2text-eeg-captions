#!/usr/bin/env python
"""Run independent 200-condition test-split evaluation for `feat/temporal-nvol-flow` (Gates 1-4 + Thought2Text suite).

Usage:
    python scripts/exp_eval_test_nvol.py --config configs/exp_gate3_dual_llm_v3.yaml
    python scripts/exp_eval_test_nvol.py --config configs/exp_gate3_dual_llm_v3.yaml --parts metrics clipscore judge report
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from b2l.config import load_config  # noqa: E402
from b2l.nvol_test_eval import run_nvol_test_eval  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/exp_gate3_dual_llm_v3.yaml")
    ap.add_argument("--eval8-config", default="configs/stage8_eval.yaml")
    ap.add_argument("--parts", nargs="+", choices=["generate", "metrics", "clipscore", "judge", "report"], default=None)
    ap.add_argument("--force", action="store_true", help="Allow re-running test generation even if already logged")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    eval8_cfg = load_config(args.eval8_config)
    return run_nvol_test_eval(cfg, eval8_cfg, parts=args.parts, force=args.force)


if __name__ == "__main__":
    sys.exit(main())
