#!/usr/bin/env python
"""Norms of the Stage-1 EEG vectors and of the CLIP image vectors on the validation split (no training).

For each group in the frozen manifest: run the selected Stage-1 encoder (eval mode) over every validation
trial and record ||z||, the norm of that trial's sketch CLIP vector ||v|| (the Stage-1 regression target) and
their ratio. Reports median and quartiles.

    python scripts/t2t_kd_norms.py --manifest results/t2t_kd/seed42/manifest.json --out results/t2t_kd/seed42/val_scoring/norms.json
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
from b2l.t2t.dataset import (CVPR2017TrialDataset, extract_or_load_clip_embeddings,  # noqa: E402
                             load_raw_cvpr2017, load_split_indices)
from b2l.t2t.kd_controls import load_encoder  # noqa: E402


def quartiles(x: np.ndarray) -> dict:
    q1, med, q3 = np.quantile(x, [0.25, 0.5, 0.75])
    return {"q1": float(q1), "median": float(med), "q3": float(q3), "mean": float(x.mean()), "n": int(x.size)}


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()
    man = json.loads(Path(args.manifest).read_text())
    d = man["shared"]["data"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw = load_raw_cvpr2017(d["eeg_dataset"], subject=0)
    idx, _ = load_split_indices(raw, d["splits_all_path"], args.split, d["split_num"], d["len_min"], d["len_max"])
    clip = extract_or_load_clip_embeddings(raw.images, d["image_dir"], d["clip_model"], d["image_variant"],
                                           d["clip_cache_path"], device=dev)
    ds = CVPR2017TrialDataset(raw, idx, d["image_dir"], clip, d["time_low"], d["time_high"])
    eeg = torch.stack([ds[i]["eeg"] for i in range(len(ds))])
    v = torch.stack([ds[i]["clip_embed"] for i in range(len(ds))]).float()
    image_ids = np.array([ds[i]["image_id"] for i in range(len(ds))])
    v_norm = v.norm(dim=-1).numpy()
    _, first = np.unique(image_ids, return_index=True)
    out = {"split": args.split, "trials": int(len(ds)), "unique_images": int(first.size),
           "image_vector": {"what": f"CLIP {d['clip_model']} image_embeds of the {d['image_variant']} picture, not L2-normalised",
                            "norm_per_unique_image": quartiles(v_norm[first]), "norm_per_trial": quartiles(v_norm)},
           "groups": {}}
    for g, run in sorted(man["runs"].items()):
        enc, _ = load_encoder(Path(run["stage1"]["checkpoint_dir"]) / "best.pt", dev)
        z = torch.cat([enc(eeg[s:s + args.batch].to(dev))[0].float().cpu() for s in range(0, len(eeg), args.batch)])
        z_norm = z.norm(dim=-1).numpy()
        cos = torch.nn.functional.cosine_similarity(z, v, dim=-1).numpy()
        out["groups"][g] = {"eeg_vector_norm": quartiles(z_norm), "ratio_eeg_over_image": quartiles(z_norm / v_norm),
                            "cosine_to_image_vector": quartiles(cos),
                            "mse_to_image_vector": float(((z - v) ** 2).mean())}
        r = out["groups"][g]["ratio_eeg_over_image"]
        print(f"{g}: ||z|| median {out['groups'][g]['eeg_vector_norm']['median']:.2f}  "
              f"ratio median {r['median']:.3f} [{r['q1']:.3f}, {r['q3']:.3f}]", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, sort_keys=True))
    print(f"image ||v|| median {out['image_vector']['norm_per_unique_image']['median']:.2f}; wrote {args.out}")


if __name__ == "__main__":
    main()
