#!/usr/bin/env python
"""Stage 6 — 训练线性 Adapter：768 维 EEG 向量 -> 冻结 LLM 的一个 soft prompt 向量（每条路线一个）.

    training EEG -> frozen EEG encoder + projector -> 768-d vector -> linear adapter (trainable) -> 1 soft prompt
    [EEG soft prompt] + "Describe the image in one sentence." + reference caption -> frozen LLM
    cross-entropy on the caption tokens; gradients pass through the LLM; only the adapter is updated;
    the adapter with the lowest validation caption loss is kept for each route.

Needs: stage 4 selection (selected_<tag>.json), reference captions (scripts/stage3_make_captions.py), 1 GPU.
Outputs: $B2L_ROOT/results/stage6/<subject>/<adapter.tag>/ and $B2L_ROOT/checkpoints/stage6/... (see
src/b2l/train_adapter.py for the file list).

Usage:
    python scripts/stage6_train_adapter.py --config configs/stage6_adapter.yaml
    python scripts/stage6_train_adapter.py --routes contrastive          # one route only
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from b2l.config import load_config  # noqa: E402
from b2l.train_adapter import run_stage6  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/stage6_adapter.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--routes", nargs="*", default=None)
    ap.add_argument("--force", action="store_true", help="retrain a route whose summary.json already exists")
    args = ap.parse_args()
    return run_stage6(load_config(args.config, args.set), args.routes, args.force)


if __name__ == "__main__":
    sys.exit(main())
