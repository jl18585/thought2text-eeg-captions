#!/usr/bin/env python
"""Stage 7 — 从测试集 EEG 生成描述（每条路线、每个测试条件一句）.

    test EEG -> frozen EEG model of the route -> 768-d vector -> the route's adapter -> EEG soft prompt
    [EEG soft prompt + fixed instruction] -> frozen LLM, one token at a time, until the end token or the
    length limit -> one caption

Needs: stage 6 (adapters.json) and one GPU for a few minutes. The captions of a tag are generated once;
a second run is refused unless --force is given. Output files: see src/b2l/generate_captions.py.

Usage:
    python scripts/stage7_generate.py --config configs/stage7_generate.yaml
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from b2l.config import load_config  # noqa: E402
from b2l.generate_captions import run_stage7  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/stage7_generate.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--tag", default=None)
    ap.add_argument("--force", action="store_true", help="generate again for a tag that already has test captions")
    args = ap.parse_args()
    return run_stage7(load_config(args.config, args.set), args.tag, args.force)


if __name__ == "__main__":
    sys.exit(main())
