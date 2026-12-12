#!/usr/bin/env python
"""Stage 8 — 按 Thought2Text 的标准评估从测试集 EEG 生成的描述，并汇总成最终对比.

BLEU-1/4, ROUGE-1/2/L, METEOR, BERTScore against the reference captions; fluency and adequacy (1-5) rated by
a local LLM in place of GPT-4; CLIPScore against the pictures; shuffled-EEG and constant-caption controls;
paired bootstrap; final_report.md with the retrieval (stage 5) and adapter (stage 6) results next to it.

Needs: stage 7 captions, the test reference captions, `bash scripts/setup/06_eval_packages.sh`, one GPU for the judge.
Outputs: $B2L_ROOT/results/stage8/<subject>/<tag>/ (see src/b2l/evaluate_captions.py).

Usage:
    python scripts/stage8_evaluate.py --config configs/stage8_eval.yaml
    python scripts/stage8_evaluate.py --parts metrics report        # only some parts (each part keeps its own file)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from b2l.config import load_config  # noqa: E402
from b2l.evaluate_captions import run_stage8  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/stage8_eval.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--tag", default=None)
    ap.add_argument("--parts", nargs="*", default=None, choices=["metrics", "clipscore", "judge", "report"])
    args = ap.parse_args()
    return run_stage8(load_config(args.config, args.set), args.tag, args.parts)


if __name__ == "__main__":
    sys.exit(main())
