#!/usr/bin/env python3
"""Train Thought2Text Stage 1: ChannelNet + CLIP image-embedding MSE + 40-class object CE."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from b2l.config import load_config
from b2l.t2t.resume import stage1_done, write_stage1_key
from b2l.t2t.train_stage1 import run_t2t_stage1


def main() -> int:
    ap = argparse.ArgumentParser(description="Thought2Text Stage 1 (ChannelNet + MSE + CE)")
    ap.add_argument("--config", default="configs/t2t/stage1_author.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--resume", action="store_true", help="Skip if a finished run with the same settings exists")
    args = ap.parse_args()

    cfg = load_config(args.config, overrides=args.set)
    summary = stage1_done(cfg) if args.resume else None
    if summary is not None:
        print(f"[resume] Stage 1 already finished ({summary['name']}); skipping training")
    else:
        summary = run_t2t_stage1(cfg, resume=args.resume)
        write_stage1_key(cfg)
    print(
        f"Stage 1 done ({summary['name']}): best_epoch={summary['best_epoch']} "
        f"val_acc={summary['best_val']['acc']:.4f} test_acc={summary['test']['acc']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
