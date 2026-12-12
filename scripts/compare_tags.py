#!/usr/bin/env python
"""比较两组 Adapter（两个 tag）：同一批条件上的配对差值（只用 CPU，读仓库里的结果文件即可）.

Paired comparison of two adapter tags on the same conditions, new - old, with 95% bootstrap intervals:
validation caption loss (stage 6, val_captions.csv) and the test caption scores (stage 8, per_caption.csv).
Writes compare_<old>_vs_<new>.md / .json into the stage-8 directory of the new tag.

    python scripts/compare_tags.py results sub-01 v1_qwen25_7b v2_imgpre_qwen25_7b
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from b2l.text_eval import paired_difference  # noqa: E402
from b2l.utils import save_json  # noqa: E402

METRICS = [("rouge1", 100, "ROUGE-1"), ("rouge2", 100, "ROUGE-2"), ("rougeL", 100, "ROUGE-L"), ("bleu1", 100, "BLEU-1"),
           ("bleu4", 100, "BLEU-4"), ("meteor", 100, "METEOR"), ("bertscore_f1", 1, "BERTScore"),
           ("fluency", 1, "Fluency"), ("adequacy", 1, "Adequacy"), ("clipscore", 1, "CLIPScore")]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results")
    ap.add_argument("subject")
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=2023)
    a = ap.parse_args()
    root = Path(a.results)
    out = {"old": a.old, "new": a.new, "n_boot": a.n_boot, "seed": a.seed, "validation": {}, "test": {}}
    L = [f"# `{a.new}` − `{a.old}` ({a.subject})", "",
         f"Same conditions in both tags; mean difference with a 95% bootstrap interval ({a.n_boot} resamples, seed {a.seed}). "
         "\\* = the interval does not contain 0.", "", "## Validation (stage 6): caption loss per token, lower is better", "",
         "| route | old | new | new − old | object named, old → new (of 740) |", "|---|---|---|---|---|"]
    def adapters(tag):                                   # a tag trained on picture vectors only has just the image adapter
        ad = json.loads((root / "stage6" / a.subject / tag / "adapters.json").read_text())
        return ad["adapters"] or ({"image": ad["image_adapter"]} if ad.get("image_adapter") else {})

    ad_old, ad_new = adapters(a.old), adapters(a.new)
    for route in ad_new:
        o = pd.read_csv(root / "stage6" / a.subject / a.old / ad_old[route]["name"] / "val_captions.csv")
        n = pd.read_csv(root / "stage6" / a.subject / a.new / ad_new[route]["name"] / "val_captions.csv")
        assert o["cond_idx"].tolist() == n["cond_idx"].tolist()
        tok = o["n_tok"].to_numpy(dtype=float)
        idx = np.random.default_rng(a.seed).integers(0, len(o), size=(a.n_boot, len(o)))
        d = (n["nll_per_tok"] - o["nll_per_tok"]).to_numpy() * tok
        boot = d[idx].sum(1) / tok[idx].sum(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        lo_, ln_ = float((o["nll_per_tok"] * tok).sum() / tok.sum()), float((n["nll_per_tok"] * tok).sum() / tok.sum())
        out["validation"][route] = {"old": lo_, "new": ln_, "diff": float(d.sum() / tok.sum()), "ci95": [float(lo), float(hi)],
                                    "object_named": [int(o["object_hit"].sum()), int(n["object_hit"].sum())]}
        star = "" if lo <= 0 <= hi else " \\*"
        L.append(f"| {route} | {lo_:.4f} | {ln_:.4f} | {d.sum() / tok.sum():+.4f} [{lo:+.4f}, {hi:+.4f}]{star} | "
                 f"{int(o['object_hit'].sum())} → {int(n['object_hit'].sum())} |")
    po = pd.read_csv(root / "stage8" / a.subject / a.old / "per_caption.csv", keep_default_na=False, na_values=[""])
    pn = pd.read_csv(root / "stage8" / a.subject / a.new / "per_caption.csv", keep_default_na=False, na_values=[""])
    nt = po["cond_idx"].nunique()
    idx = np.random.default_rng(a.seed).integers(0, nt, size=(a.n_boot, nt))
    L += ["", f"## Test (stage 8): captions from the real input vectors, new − old, {nt} conditions", "",
          "| route | " + " | ".join(h for _, _, h in METRICS) + " | object named, old → new |", "|---|" + "---|" * (len(METRICS) + 1)]
    for system in [s for s in pn["system"].unique() if s.endswith(":real") and s in set(po["system"])]:
        o = po[po["system"] == system].sort_values("cond_idx").reset_index(drop=True)
        n = pn[pn["system"] == system].sort_values("cond_idx").reset_index(drop=True)
        cells, out["test"][system] = [], {}
        for m, k, _ in METRICS:
            d = paired_difference(n[m], o[m], idx)
            out["test"][system][m] = d
            star = "" if d["ci95"][0] <= 0 <= d["ci95"][1] else " \\*"
            p = 1 if k == 100 else (3 if m == "bertscore_f1" else 2)
            cells.append(f"{k * d['value']:+.{p}f} [{k * d['ci95'][0]:+.{p}f}, {k * d['ci95'][1]:+.{p}f}]{star}")
        L.append(f"| {system.split(':')[0]} | " + " | ".join(cells) + f" | {int(o['object_hit'].sum())} → {int(n['object_hit'].sum())} |")
    dst = root / "stage8" / a.subject / a.new
    (dst / f"compare_{a.old}_vs_{a.new}.md").write_text("\n".join(L) + "\n")
    save_json(out, dst / f"compare_{a.old}_vs_{a.new}.json")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
