#!/usr/bin/env python
"""Gate 3 CLI: train CapDec noise-injected Dual/Single-Stream picture adapters and evaluate all 7 EEG groups
(including Swapped-Window falsification control) on the unseen-concept validation split with ZERO EEG fine-tuning.

Usage (A100 ~45 min):
    python scripts/exp_gate3_dual_llm.py --config configs/exp_gate3_dual_llm.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from b2l.config import load_config  # noqa: E402
from b2l.dual_caption import run_gate3_dual_llm  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/exp_gate3_dual_llm.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    run_gate3_dual_llm(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
