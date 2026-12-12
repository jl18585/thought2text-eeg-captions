#!/usr/bin/env python
"""Gate 2 CLI: train Conditional Flow Matching manifold bridges and detached MapHead baselines on Gate 1 embeddings.

Usage (A100 ~20 min):
    python scripts/exp_gate2_flow_bridge.py --config configs/exp_gate2_flow.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from b2l.config import load_config  # noqa: E402
from b2l.temporal_nvol import run_gate2_bridge  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/exp_gate2_flow.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    run_gate2_bridge(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
