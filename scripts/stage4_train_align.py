#!/usr/bin/env python
"""Stage 4 — 训练 EEG 语义对齐路线 A（对比学习）或 B（MSE）.

Usage:
    python scripts/stage4_train_align.py --config configs/stage4_contrastive.yaml
    python scripts/stage4_train_align.py --config configs/stage4_mse.yaml
    # quick check: --set train.epochs=2

Outputs:
    $B2L_ROOT/checkpoints/stage4/<subject>/<route>_seed<seed>/{best,last}.pt
    $B2L_ROOT/results/stage4/<subject>/<route>_seed<seed>/{metrics.csv,summary.json,config.yaml,train.log}
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from b2l.config import load_config  # noqa: E402
from b2l.train_align import train  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    summary = train(load_config(args.config, args.set))
    b = summary["best_metrics"]
    print(f"[stage4] {summary['name']}: best epoch {summary['best_epoch']} of {summary['epochs_run']} "
          f"({summary['stop_reason']}) | {summary['select_by']} {summary['best_value']:.4f} "
          f"| val top1/top5 {b['val_top1']:.3f}/{b['val_top5']:.3f} mrr {b['val_mrr']:.3f} "
          f"(chance top1 {summary['baselines']['chance_val_top1']:.4f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
