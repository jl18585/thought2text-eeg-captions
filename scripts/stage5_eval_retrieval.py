#!/usr/bin/env python
"""Stage 5 — 图像检索评估：验证集选定的 EEG 模型 × 200 个独立测试条件（只做前向计算）.

For each route's selected checkpoint (stage4_select.py): 200 unit-normalised EEG vectors x 200 candidate CLIP
image vectors -> 200 x 200 score matrix -> rank of the correct picture -> Top-1/3/5/10, MRR, rank statistics,
bootstrap confidence intervals, shuffled-pairing and shifted-pairing controls, error cases, and a paired
comparison between routes.

Outputs ($B2L_ROOT/results/stage5/<subject>/<tag>/):
    <run>/test_summary.json     metrics, CIs, controls, checkpoint hash
    <run>/test_ranks.csv        one row per test condition: rank, scores, top-5 picks
    <run>/test_similarity.csv   the 200 x 200 score matrix
    <run>/test_errors.md        correct cases, most confident errors, near misses
    <run>/test_predictions.npz  EEG embeddings + score matrix (stays on the server)
    comparison.json / comparison.md
and ../test_evaluations.jsonl — a ledger of every evaluation of the test split.

The test result of a tag is fixed: a second run is refused unless --force is given.

Usage:
    python scripts/stage5_eval_retrieval.py --config configs/stage5_eval.yaml
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from b2l.config import load_config  # noqa: E402
from b2l.eval_retrieval import run_stage5  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/stage5_eval.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--tag", default=None)
    ap.add_argument("--force", action="store_true", help="re-evaluate a tag whose test result already exists")
    args = ap.parse_args()
    return run_stage5(load_config(args.config, args.set), args.tag, args.force)


if __name__ == "__main__":
    sys.exit(main())
