#!/usr/bin/env python
"""图片与参考描述对照页（自带图片的单个 HTML 文件）.

One self-contained HTML page per split with every picture next to its reference caption (searchable; grid or
picture-left / text-right view). Reads the captions from metadata/captions/ and the pictures from $B2L_ROOT.

    python scripts/make_caption_gallery.py                      # test (200) and val (740) -> $B2L_ROOT/annotation/
    python scripts/make_caption_gallery.py --splits train --train-sample 1000
    python scripts/make_caption_gallery.py --fake-images --out /tmp/x      # layout test without the pictures

The pages contain dataset pictures: keep them out of public places.
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from probe_make_annotation_page import _thumb  # noqa: E402

from b2l.utils import now_str  # noqa: E402

LABEL = {"test": "测试集", "val": "验证集", "train": "训练集抽样"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", nargs="*", default=["test", "val"], choices=["test", "val", "train"])
    ap.add_argument("--captions-name", default="qwen25vl7b")
    ap.add_argument("--compare-name", default=None, help="another caption set shown on demand under each caption")
    ap.add_argument("--split-file", default=str(REPO / "splits" / "train_val_seed2023_condition.json"))
    ap.add_argument("--train-sample", type=int, default=1000, help="number of training pictures (evenly spaced)")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--quality", type=int, default=80)
    ap.add_argument("--out", default=None)
    ap.add_argument("--fake-images", action="store_true")
    args = ap.parse_args()

    pdirs, out_dir = {}, (Path(args.out) if args.out else None)
    if not args.fake_images or out_dir is None:
        from b2l.config import load_config
        from b2l.data.things_eeg2 import find_partition_dir

        cfg = load_config(str(REPO / "configs" / "data.yaml"))
        if not args.fake_images:
            pdirs = {p: find_partition_dir(cfg["paths"]["images_root"], p) for p in ("training_images", "test_images")}
        out_dir = out_dir or Path(cfg["paths"]["processed_dir"]).parents[2] / "annotation"
    out_dir.mkdir(parents=True, exist_ok=True)
    template = (REPO / "scripts" / "caption_gallery_template.html").read_text(encoding="utf-8")
    cap_dir = REPO / "metadata" / "captions"
    split = json.loads(Path(args.split_file).read_text())

    for name in args.splits:
        df = pd.read_csv(cap_dir / f"{args.captions_name}_{'test' if name == 'test' else 'train'}.csv", keep_default_na=False)
        df = df.sort_values("cond_idx").reset_index(drop=True)
        df["other"] = ""
        if args.compare_name and args.compare_name != args.captions_name:
            other = pd.read_csv(cap_dir / f"{args.compare_name}_{'test' if name == 'test' else 'train'}.csv", keep_default_na=False)
            other = other.sort_values("cond_idx").reset_index(drop=True)
            if other["img_relpath"].tolist() != df["img_relpath"].tolist():
                raise ValueError(f"{args.compare_name}: picture order differs from {args.captions_name}")
            df["other"] = other["caption"].to_numpy()
        if name == "val":
            df = df[df["cond_idx"].isin(set(split["val_idx"]))]
        elif name == "train":
            keep = np.asarray(split["train_idx"])
            keep = keep[np.unique(np.linspace(0, len(keep) - 1, min(args.train_sample, len(keep))).astype(int))]
            df = df[df["cond_idx"].isin(set(keep.tolist()))]
        samples = []
        for r in df.itertuples():
            path = None if args.fake_images else pdirs[r.img_relpath.split("/", 1)[0]].parent / r.img_relpath
            samples.append({"cond_idx": int(r.cond_idx), "concept": r.concept, "caption": r.caption,
                            "mentions": int(r.mentions_concept), "other": r.other, "img": _thumb(path, args.size, args.quality, r.img_relpath)})
        payload = json.dumps({"meta": {"split": name, "label": LABEL[name], "built": now_str(), "captions": args.captions_name,
                                       "compare": args.compare_name or ""},
                              "samples": samples}, ensure_ascii=False).replace("</", "<\\/")
        suffix = "" if args.captions_name == "qwen25vl7b" else "_" + args.captions_name.split("_", 1)[-1]
        dst = out_dir / f"captions_{name}{suffix}.html"
        dst.write_text(template.replace("/*__DATA__*/null", payload).replace("__SPLIT__", name), encoding="utf-8")
        print(f"[gallery] {name}: {len(samples)} pictures -> {dst} ({dst.stat().st_size / 2**20:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
