#!/usr/bin/env python
"""Gate 1 CLI: run the Temporal-Hierarchical Neural Visibility Matrix (EEG windows x CLIP layers).

Usage (A100 ~25 min):
    python scripts/exp_gate1_nvol_matrix.py --config configs/exp_gate1_nvol.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from b2l.config import load_config  # noqa: E402
from b2l.temporal_nvol import run_gate1_matrix  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/exp_gate1_nvol.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    run_gate1_matrix(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
