#!/usr/bin/env python
"""属性/关系探查 — 生成人工标注页面（自带图片的单个 HTML 文件）.

Builds one self-contained HTML page per split (test: 200 pictures, val: 740 pictures). In the page a person
  1. picks pictures whose attributes or relations are clear,
  2. writes, for each picked picture, pairs of short English phrases: the correct one and a wrong version
     ("a red apple" / "a green apple", "a man riding a horse" / "a horse riding a man"),
  3. judges the captions already generated from EEG for that picture (shown without saying which model wrote them):
     object right? each annotated item said correctly / wrongly / not mentioned? anything made up?
The page keeps its state in the browser and exports one JSON file; that file is the input of the three checks
(picture CLIP vector, EEG vector, generated caption). Rules for annotators: docs/probe_annotation.md.

Reads the generated captions from the repository's results/ and the pictures from $B2L_ROOT; no GPU.

    python scripts/probe_make_annotation_page.py                       # -> $B2L_ROOT/annotation/annotate_{test,val}.html
    python scripts/probe_make_annotation_page.py --fake-images --out /tmp/x   # layout test without the pictures
"""
import argparse
import base64
import hashlib
import io
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from b2l.utils import git_info, now_str  # noqa: E402


def _thumb(path: Path | None, size: int, quality: int, label: str = "") -> str:
    if path is None:                                       # placeholder for layout tests
        h = int(hashlib.sha256(label.encode()).hexdigest()[:6], 16)
        img = Image.new("RGB", (size, size), ((h >> 16) & 255, (h >> 8) & 255, h & 255))
    else:
        img = Image.open(path).convert("RGB")
        img.thumbnail((size, size), Image.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def collect(results: Path, subject: str, tags: list[str], split: str, captions_dir: Path, captions_name: str) -> list[dict]:
    """One record per picture of the split: concept, path, reference caption, generated captions by system."""
    samples: dict[int, dict] = {}
    for tag in tags:
        short = tag.split("_")[0]
        if split == "test":
            base, fname = results / "stage7" / subject / tag, "test_captions.csv"
        else:
            base, fname = results / "stage6" / subject / tag, "val_captions.csv"
        if not base.exists():
            continue
        for run in sorted(p for p in base.iterdir() if (p / fname).exists()):
            route = run.name.split("_")[0]
            system = f"{short}:image_vector" if route == "image" else f"{short}:{route}"
            df = pd.read_csv(run / fname, keep_default_na=False)
            for r in df.itertuples():
                s = samples.setdefault(int(r.cond_idx), {"cond_idx": int(r.cond_idx), "concept": r.concept,
                                                         "img_relpath": r.img_relpath, "reference": "", "gen": {}})
                s["gen"][system] = r.generated
                if split == "val" and not s["reference"]:
                    s["reference"] = r.reference
    if split == "test":
        ref = captions_dir / f"{captions_name}_test.csv"
        if ref.exists():
            for r in pd.read_csv(ref, keep_default_na=False).itertuples():
                if int(r.cond_idx) in samples:
                    samples[int(r.cond_idx)]["reference"] = r.caption
    out = []
    for cond in sorted(samples):
        s = samples[cond]
        caps: dict[str, list[str]] = {}
        for system, text in sorted(s.pop("gen").items()):
            caps.setdefault(text, []).append(system)
        order = sorted(caps, key=lambda t: hashlib.sha256(f"{cond}|{t}".encode()).hexdigest())   # fixed, blind order
        s["captions"] = [{"text": t, "systems": caps[t]} for t in order]
        out.append(s)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(REPO / "results"))
    ap.add_argument("--subject", default="sub-01")
    ap.add_argument("--tags", nargs="*", default=["v1_qwen25_7b", "v2_imgpre_qwen25_7b"])
    ap.add_argument("--splits", nargs="*", default=["test", "val"], choices=["test", "val"])
    ap.add_argument("--captions-name", default="qwen25vl7b")
    ap.add_argument("--size", type=int, default=320, help="longest side of the embedded pictures, pixels")
    ap.add_argument("--quality", type=int, default=80)
    ap.add_argument("--out", default=None, help="output directory (default $B2L_ROOT/annotation)")
    ap.add_argument("--fake-images", action="store_true", help="coloured placeholders instead of the pictures")
    args = ap.parse_args()

    pdirs = {}
    out_dir = Path(args.out) if args.out else None
    if not args.fake_images or out_dir is None:
        from b2l.config import load_config
        from b2l.data.things_eeg2 import find_partition_dir

        cfg = load_config(str(REPO / "configs" / "data.yaml"))
        if not args.fake_images:
            pdirs = {p: find_partition_dir(cfg["paths"]["images_root"], p) for p in ("training_images", "test_images")}
        out_dir = out_dir or Path(cfg["paths"]["processed_dir"]).parents[2] / "annotation"
    out_dir.mkdir(parents=True, exist_ok=True)
    template = (REPO / "scripts" / "probe_annotation_template.html").read_text(encoding="utf-8")

    for split in args.splits:
        samples = collect(Path(args.results), args.subject, args.tags, split, REPO / "metadata" / "captions", args.captions_name)
        if not samples:
            print(f"[annotate] {split}: no generated captions found under {args.results}")
            continue
        for s in samples:
            path = None if args.fake_images else pdirs[s["img_relpath"].split("/", 1)[0]].parent / s["img_relpath"]
            s["img"] = _thumb(path, args.size, args.quality, s["img_relpath"])
        systems = sorted({x for s in samples for c in s["captions"] for x in c["systems"]})
        meta = {"format": "b2l-probe-annotation-v1", "split": split, "subject": args.subject, "tags": args.tags,
                "systems": systems, "n_candidates": len(samples), "built": now_str(), "git": git_info().get("commit", ""),
                "data_id": hashlib.sha256(json.dumps([[s["cond_idx"], [c["text"] for c in s["captions"]]] for s in samples]
                                                     ).encode()).hexdigest()[:12]}
        payload = json.dumps({"meta": meta, "samples": samples}, ensure_ascii=False).replace("</", "<\\/")
        html = template.replace("/*__DATA__*/null", payload).replace("__SPLIT__", split)
        dst = out_dir / f"annotate_{split}.html"
        dst.write_text(html, encoding="utf-8")
        n_caps = sum(len(s["captions"]) for s in samples)
        print(f"[annotate] {split}: {len(samples)} pictures, {n_caps} distinct captions from {systems} -> {dst} "
              f"({dst.stat().st_size / 2**20:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
