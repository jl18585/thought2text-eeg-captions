"""Two-image forced choice, paired image-cluster intervals, and blinded review sheets."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random

import numpy as np
import pandas as pd
from PIL import Image
import torch

from ..utils import save_json, sha256_file


def interval(values, seed, repeats=10000):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Need finite image-level observations")
    parts = [rng.choice(values, (min(128, repeats-i), len(values))).mean(axis=1)
             for i in range(0, repeats, 128)]
    return {"mean": float(values.mean()), "ci95": np.quantile(np.concatenate(parts), [.025, .975]).tolist()}


@torch.inference_mode()
def score(rows, model, processor, dev):
    scored = []
    for (image, foil), chunk in pd.DataFrame(rows).groupby(["image_path", "foil_path"], sort=True):
        with Image.open(image) as a, Image.open(foil) as b:
            pictures = [a.convert("RGB"), b.convert("RGB")]
        conditions = ["matched", "swapped"] + (["standard"] if "standard" in chunk else [])
        texts = [text for condition in conditions for text in chunk[condition]]
        inputs = processor(text=texts, images=pictures, return_tensors="pt", padding=True, truncation=True)
        sims = model(**inputs.to(dev)).logits_per_text.float().cpu().numpy()
        wins = (1 + np.sign(sims[:, 0] - sims[:, 1])) / 2
        if not np.isfinite(wins).all():
            raise ValueError("Non-finite scorer output")
        for j, row in enumerate(chunk.to_dict("records")):
            scored.append({**row, **{cond + "_score": float(wins[j+k*len(chunk)])
                                   for k, cond in enumerate(conditions)}})
    return scored


def write_review(groups, output, seed):
    """Sample up to 100 images across classes, then one common trial per image."""
    rng = random.Random(seed)
    base = pd.DataFrame(groups[0]).sort_values(["image_id", "record_idx"])
    buckets = {}
    for label, chunk in base.groupby("label_string"):
        ids = list(chunk.image_id.unique())
        rng.shuffle(ids)
        buckets[label] = ids
    image_ids = []
    while any(buckets.values()) and len(image_ids) < 100:
        for label in sorted(buckets):
            if buckets[label] and len(image_ids) < 100:
                image_ids.append(buckets[label].pop())
    selected = [rng.choice(base[base.image_id == image].record_idx.tolist()) for image in image_ids]
    key = []
    for j, group in enumerate(groups):
        by_id = {r["record_idx"]: r for r in group}
        for idx in selected:
            r = by_id[idx]
            key.append({"record_idx": idx, "image_path": r["image_path"], "text": r.get("standard", r["matched"]), "system": j})
    rng.shuffle(key)
    for i, row in enumerate(key):
        row["review_id"] = i+1
    df = pd.DataFrame(key)
    df[["review_id", "system", "record_idx"]].to_csv(output/"blind_key.csv", index=False)
    sheet = df[["review_id", "image_path", "text"]].copy()
    for col in ("object_correct", "correct_extra_detail", "detail_count", "hallucination_count", "notes"):
        sheet[col] = ""
    sheet.to_csv(output/"blind_review.csv", index=False, quoting=csv.QUOTE_ALL)


def model_commit(model, name: str, revision: str) -> str | None:
    """Hub commit of the scorer weights; newer transformers no longer keep it on the config."""
    commit = getattr(model.config, "_commit_hash", None)
    if commit:
        return commit
    try:
        from huggingface_hub import try_to_load_from_cache
        cached = try_to_load_from_cache(name, "config.json", revision=revision)
        return Path(cached).parent.name if isinstance(cached, str) else None   # .../snapshots/<commit>/config.json
    except Exception:  # noqa: BLE001
        return None


def main():
    from transformers import CLIPModel, CLIPProcessor
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="Baseline first; remaining groups compared to baseline")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--model", default="openai/clip-vit-large-patch14")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--seed", default=2023, type=int)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(args.model, revision=args.revision).eval().to(dev)
    processor = CLIPProcessor.from_pretrained(args.model, revision=args.revision)
    summary = {"model": args.model, "revision": args.revision, "model_commit": model_commit(model, args.model, args.revision),
               "files": [], "metrics": []}
    groups = []
    baseline = None
    reference_keys = None
    for idx, path in enumerate(args.inputs):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        key = sorted((r["record_idx"], r["image_id"], r["foil_id"], r["subject"], r["donor_id"], r["fixed_label"])
                     for r in rows)
        if not key or len({k[0] for k in key}) != len(key) or (idx and key != reference_keys):
            raise ValueError("Compared systems must contain identical, unique paired trials, donors and fixed labels")
        reference_keys = key
        results = score(rows, model, processor, dev)
        groups.append(results)
        df = pd.DataFrame(results)
        df["gap"] = df.matched_score - df.swapped_score
        df.to_csv(args.out/f"system_{idx}.csv", index=False)
        metrics_cols = [c for c in ("standard_score", "matched_score", "swapped_score", "gap") if c in df]
        images = df.groupby("image_id")[metrics_cols].mean()
        if baseline is None:
            baseline = images
        paired = images - baseline
        metrics = {k: interval(images[k], args.seed) for k in images}
        metrics["versus_first"] = {k: interval(paired[k], args.seed) for k in paired}
        if "matched_logp" in df:
            metrics["teacher_delta_logp"] = interval(
                [np.mean(a)-np.mean(b) for a,b in zip(df.matched_logp, df.swapped_logp)], args.seed)
        summary["metrics"].append(dict(trials=len(df), images=len(images), **metrics))
        summary["files"].append({"path": str(path), "sha256": sha256_file(path)})
    write_review(groups, args.out, args.seed)
    save_json(summary, args.out/"summary.json")


if __name__ == "__main__":
    main()
