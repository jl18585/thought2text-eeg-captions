#!/usr/bin/env python
"""Rewrite results/stage7/<subject>/<tag>/comparison.md from the saved summaries (no model, nothing is generated).

    python scripts/stage7_rewrite_comparison.py --tag v3s_img_k16
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from b2l.config import load_config  # noqa: E402
from b2l.generate_captions import comparison_markdown  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/stage7_generate.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    out = Path(cfg["experiment"]["output_root"]) / "results" / "stage7" / cfg["subject"] / args.tag
    gen = json.loads((out / "generation.json").read_text())
    summaries = {r["name"]: json.loads((out / r["name"] / "summary.json").read_text()) for r in gen["runs"].values()}
    md = comparison_markdown(args.tag, cfg["subject"], summaries)
    if gen.get("image_upper_bound"):
        old = (out / "comparison.md").read_text()
        md += old[old.index("\n**Upper bound"):] if "\n**Upper bound" in old else ""
    (out / "comparison.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
