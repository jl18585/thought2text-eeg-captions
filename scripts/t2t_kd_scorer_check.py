#!/usr/bin/env python
"""Positive and negative controls for the paired RGB forced-choice scorer (no EEG, no generation).

Uses the same scorer, target pictures and same-class foils as the group comparison, but scores the dataset's
own reference captions:
* `reference`       the target picture's reference caption  -> should be far above 50
* `foil_reference`  the foil picture's reference caption    -> should be far below 50
If these do not separate, the forced choice cannot detect picture-specific captions at all and a chance-level
result for the EEG systems says nothing.

    python scripts/t2t_kd_scorer_check.py --controls <any full control file> --out scorer_check.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from b2l.t2t.kd_score import model_commit, score  # noqa: E402


def boot(values: np.ndarray, reps: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    means = np.array([values[rng.integers(0, len(values), len(values))].mean() for _ in range(reps)])
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {"mean": float(values.mean()), "ci95": [float(lo), float(hi)], "images": int(len(values))}


def main() -> None:
    from transformers import CLIPModel, CLIPProcessor
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--controls", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="openai/clip-vit-large-patch14")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--reps", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=2023)
    args = ap.parse_args()
    rows = [json.loads(l) for l in Path(args.controls).read_text().splitlines()]
    caption = {r["image_id"]: r["caption"] for r in rows}
    per_image = {}
    for r in rows:                                   # one row per target picture; trials share picture, foil, caption
        per_image.setdefault(r["image_id"], r)
    items = [{"record_idx": r["record_idx"], "image_id": i, "foil_id": r["foil_id"], "image_path": r["image_path"],
              "foil_path": r["foil_path"], "label_string": r["label_string"],
              "matched": r["caption"], "swapped": caption[r["foil_id"]]}
             for i, r in sorted(per_image.items()) if r["foil_id"] in caption]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(args.model, revision=args.revision).eval().to(dev)
    processor = CLIPProcessor.from_pretrained(args.model, revision=args.revision)
    scored = score(items, model, processor, dev)
    ref = np.array([s["matched_score"] for s in scored])
    foil = np.array([s["swapped_score"] for s in scored])
    out = {"model": args.model, "model_commit": model_commit(model, args.model, args.revision),
           "controls": args.controls, "pictures": len(scored), "pictures_without_foil_caption": len(per_image) - len(items),
           "reference": boot(ref, args.reps, args.seed), "foil_reference": boot(foil, args.reps, args.seed),
           "note": "reference = the target picture's own caption; foil_reference = the foil picture's caption; chance is 0.5"}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True))
    for k in ("reference", "foil_reference"):
        d = out[k]
        print(f"{k}: {100 * d['mean']:.1f} [{100 * d['ci95'][0]:.1f}, {100 * d['ci95'][1]:.1f}] over {d['images']} pictures")


if __name__ == "__main__":
    main()
