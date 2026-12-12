#!/usr/bin/env python
"""Stage 6 — 验证集上的置信区间和两条路线的配对比较（只用 CPU，读仓库里的结果文件即可）.

Bootstrap over the validation conditions, from the val_captions.csv files of a stage-6 tag. Writes
paired_stats.json and paired_stats.md next to them. Works on the copy in the repository:

    python scripts/stage6_stats.py results/stage6/sub-01/v1_qwen25_7b
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from b2l.adapter_report import paired_stats, paired_stats_markdown  # noqa: E402
from b2l.utils import save_json  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tag_dir", help="directory that holds adapters.json")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=2023)
    args = ap.parse_args()
    st = paired_stats(Path(args.tag_dir), args.n_boot, args.seed)
    save_json(st, Path(args.tag_dir) / "paired_stats.json")
    md = paired_stats_markdown(st)
    (Path(args.tag_dir) / "paired_stats.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
