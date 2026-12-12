#!/usr/bin/env python
"""Paired generation report of two pilot arms on the validation split (baseline arm first).

    python scripts/t2t_ic_generation_report.py --names R0 R2 --controls <R0.jsonl> <R2.jsonl> \
        --score-dir $B2L_ROOT/results/t2t/ic_seed42/generation/kd_score --out results/t2t_instance_contrastive/seed42/generation

Reads the per-trial forced-choice scores written by `b2l.t2t.kd_score` (target RGB against a same-class foil:
the instance-specificity measure) and adds measures of what the captions say in general: the class named in the
caption, a cross-class forced choice with the same frozen scorer, and overlap with the reference caption
(BLEU, ROUGE, METEOR, BERTScore). Repeated trials of a picture are averaged first; intervals come from 10,000
resamples of target pictures, the same resamples for both arms.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from b2l.t2t.constants import mentions_object  # noqa: E402
from b2l.t2t.instance_contrastive import bootstrap_means, image_means, interval  # noqa: E402
from b2l.utils import now_str, sha256_file  # noqa: E402

REPEATS, SEED = 10000, 2023


def summarise(values: dict[str, np.ndarray], image_ids: np.ndarray, keys) -> tuple[np.ndarray, np.ndarray]:
    _, table = image_means(values, image_ids, keys)
    return table, bootstrap_means(table, REPEATS, SEED)


def block(table, draws, keys):
    return {k: interval(float(np.nanmean(table[:, j])), draws[:, j]) for j, k in enumerate(keys)}


def cross_class_foils(rows: list[dict], seed: int) -> dict[int, str]:
    """One fixed RGB picture of another class per target picture."""
    path_of, class_of = {}, {}
    for r in rows:
        path_of[r["image_id"]] = r["image_path"]
        class_of[r["image_id"]] = r["label_string"]
    rng = random.Random(seed)
    ids = sorted(path_of)
    return {i: path_of[rng.choice([j for j in ids if class_of[j] != class_of[i]])] for i in ids}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--names", nargs=2, required=True)
    ap.add_argument("--controls", nargs=2, required=True, type=Path)
    ap.add_argument("--score-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--model", default="openai/clip-vit-large-patch14")
    ap.add_argument("--no-bert", action="store_true")
    ap.add_argument("--no-cross-class", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    files = [[json.loads(x) for x in p.read_text().splitlines()] for p in args.controls]
    key = lambda rows: [(r["record_idx"], r["image_id"], r["foil_id"], r["donor_id"], r["fixed_label"]) for r in rows]
    if key(files[0]) != key(files[1]):
        raise SystemExit("the two arms do not hold the same trials, foils, donors and prompts")
    scored = [pd.read_csv(args.score_dir / f"system_{i}.csv").sort_values("record_idx").reset_index(drop=True) for i in range(2)]
    order = [pd.DataFrame(f).sort_values("record_idx").reset_index(drop=True) for f in files]
    image_ids = order[0]["image_id"].to_numpy()
    if not (scored[0]["record_idx"].tolist() == order[0]["record_idx"].tolist() == scored[1]["record_idx"].tolist()):
        raise SystemExit("score files and caption files do not match")
    kd_summary = json.loads((args.score_dir / "summary.json").read_text())
    report = {"created": now_str(), "arms": args.names, "trials": int(len(image_ids)),
              "target_pictures": int(len(set(image_ids.tolist()))), "scorer": {k: kd_summary[k] for k in ("model", "revision", "model_commit")},
              "files": [{"arm": n, "path": str(p), "sha256": sha256_file(p)} for n, p in zip(args.names, args.controls)],
              "aggregation": f"trials of a target picture averaged first; {REPEATS} resamples of target pictures (seed {SEED}), "
                             "shared by both arms; intervals describe validation-picture sampling for this training seed only",
              "instance_specificity": {}, "general": {}, "captions": {}}
    donors_differ = bool((order[0]["donor_id"] != order[0]["foil_id"]).all() and (order[0]["donor_id"] != order[0]["image_id"]).all())
    report["target_donor_foil_all_different"] = donors_differ

    # 1. instance specificity: same-class forced choice
    keys = ("standard_score", "matched_score", "swapped_score", "gap")
    tables, draws = [], []
    for df in scored:
        vals = {k: df[k].to_numpy(dtype=float) for k in keys[:3]}
        vals["gap"] = vals["matched_score"] - vals["swapped_score"]
        t, d = summarise(vals, image_ids, keys)
        tables.append(t); draws.append(d)
    for i, n in enumerate(args.names):
        report["instance_specificity"][n] = block(tables[i], draws[i], keys)
        for j, k in enumerate(keys[:3]):      # agreement with the scorer's own summary
            if abs(report["instance_specificity"][n][k]["mean"] - kd_summary["metrics"][i][k]["mean"]) > 1e-9:
                raise SystemExit(f"{n} {k}: picture mean differs from kd_score summary")
    report["instance_specificity"][f"{args.names[1]}-{args.names[0]}"] = block(tables[1] - tables[0], draws[1] - draws[0], keys)
    report["instance_specificity"]["own_label_right_share"] = {
        n: float((o["native_label"] == o["label_string"]).mean()) for n, o in zip(args.names, order)}
    report["instance_specificity"]["fixed_label_right_share"] = float((order[0]["fixed_label"] == order[0]["label_string"]).mean())

    # 2. what the captions say in general
    gen_vals = [dict() for _ in range(2)]
    for i, o in enumerate(order):
        for cond in ("standard", "matched", "swapped"):
            gen_vals[i][f"true_class_named_{cond}"] = np.array(
                [float(mentions_object(c, l)) for c, l in zip(o[cond], o["label_string"])])
        gen_vals[i]["own_label_right"] = (o["native_label"] == o["label_string"]).to_numpy(dtype=float)
        gen_vals[i]["words_standard"] = np.array([float(len(str(c).split())) for c in o["standard"]])
    if not args.no_cross_class:
        import torch
        from transformers import CLIPModel, CLIPProcessor
        from b2l.t2t.kd_score import score

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model = CLIPModel.from_pretrained(args.model).eval().to(dev)
        proc = CLIPProcessor.from_pretrained(args.model)
        other = cross_class_foils(files[0], SEED)
        for i, rows in enumerate(files):
            swapped = [{**r, "foil_path": other[r["image_id"]]} for r in rows]
            res = pd.DataFrame(score(swapped, model, proc, dev)).sort_values("record_idx").reset_index(drop=True)
            for cond in ("standard", "matched", "swapped"):
                gen_vals[i][f"cross_class_choice_{cond}"] = res[f"{cond}_score"].to_numpy(dtype=float)
        report["general"]["cross_class_choice"] = "target RGB against one fixed RGB picture of another class (seed " \
                                                  f"{SEED}), scorer {args.model}; chance 50%"
        del model
    frames = [pd.DataFrame({"Expected Caption": o["caption"], "Generated Caption": o["standard"],
                            "Expected object": o["label_string"], "Predicted object": o["native_label"]}) for o in order]
    try:      # n-gram overlap with the reference caption (needs nltk / rouge data)
        from b2l.t2t.evaluate import score_prediction_df

        for i, df in enumerate(frames):
            _, per_row = score_prediction_df(df, compute_bert=False, judge_mode="none")
            for col in ("bleu1", "bleu4", "rougeL", "meteor", "refuse", "prompt_leak"):
                gen_vals[i][f"{col}_standard"] = per_row[col].to_numpy(dtype=float)
        report["general"]["text_overlap"] = "standard captions against the reference caption of the target picture"
    except Exception as err:  # noqa: BLE001 - optional packages; say so instead of failing the whole report
        report["general"]["text_overlap_error"] = f"{type(err).__name__}: {err}"
    if not args.no_bert:
        try:
            import torch
            from b2l.text_eval import bertscore_f1, clean_caption_t2t

            infos = []
            for i, df in enumerate(frames):
                refs = [str(x).replace("<s>", "").replace("</s>", "").strip() for x in df["Expected Caption"]]
                cands = [clean_caption_t2t(str(x)) for x in df["Generated Caption"]]
                f1, info = bertscore_f1(refs, cands, device="cuda" if torch.cuda.is_available() else "cpu")
                gen_vals[i]["bertscore_f1_standard"] = np.asarray(f1, dtype=float)
                infos.append(info)
            report["general"]["bertscore"] = infos
        except Exception as err:  # noqa: BLE001
            report["general"]["bertscore_error"] = f"{type(err).__name__}: {err}"
    gkeys = tuple(sorted(set(gen_vals[0]) & set(gen_vals[1])))
    gt, gd = zip(*(summarise(v, image_ids, gkeys) for v in gen_vals))
    for i, n in enumerate(args.names):
        report["general"][n] = block(gt[i], gd[i], gkeys)
    report["general"][f"{args.names[1]}-{args.names[0]}"] = block(gt[1] - gt[0], gd[1] - gd[0], gkeys)

    # 3. plain caption statistics
    for n, o in zip(args.names, order):
        report["captions"][n] = {
            "matched_equals_swapped_share": float((o["matched"] == o["swapped"]).mean()),
            "distinct_standard_captions": int(o["standard"].nunique()),
            "distinct_matched_captions": int(o["matched"].nunique()),
            "standard_equals_other_arm_share": float((o["standard"] == order[1 - args.names.index(n)]["standard"]).mean()),
        }
    (args.out / "generation_report.json").write_text(json.dumps(report, indent=2, sort_keys=True))

    # 4. blinded human review sheet (unscored); the key stays next to the scores on the cluster
    review = args.score_dir / "blind_review.csv"
    if review.exists():
        label_of = {r["image_path"]: r["label_string"] for r in files[0]}
        rows = list(csv.DictReader(open(review, newline="")))
        with open(args.out / "human_review_sheet.csv", "w", newline="") as f:
            cols = ["review_id", "class", "image_file", "image_path_on_cluster", "caption_to_judge", "object_correct",
                    "color_correct", "pose_or_action_correct", "count_correct", "background_correct",
                    "object_attributes_correct", "hallucinated_details", "notes", "status"]
            w = csv.DictWriter(f, fieldnames=cols, quoting=csv.QUOTE_ALL)
            w.writeheader()
            for r in rows:
                p = r["image_path"]
                w.writerow({"review_id": r["review_id"], "class": label_of[p], "image_file": "/".join(p.split("/")[-2:]),
                            "image_path_on_cluster": p, "caption_to_judge": r["text"], "status": "NOT SCORED",
                            **{c: "" for c in cols[5:13]}})
        report["human_review"] = {"rows": len(rows), "pictures": len({r["image_path"] for r in rows}), "status": "NOT SCORED",
                                  "blind_key_sha256": sha256_file(args.score_dir / "blind_key.csv"),
                                  "blind_key": str(args.score_dir / "blind_key.csv")}
        (args.out / "generation_report.json").write_text(json.dumps(report, indent=2, sort_keys=True))

    def f(d, scale=100.0, digits=1, signed=False):
        s = "+" if signed else ""
        return f"{d['mean'] * scale:{s}.{digits}f} [{d['ci95'][0] * scale:{s}.{digits}f}, {d['ci95'][1] * scale:{s}.{digits}f}]"

    a, b = args.names
    diff = f"{b}-{a}"
    inst = report["instance_specificity"]
    lines = [f"# Paired generation report, validation split: {a} and {b} ({report['created']})", "",
             f"{report['trials']} trials, {report['target_pictures']} target pictures. {report['aggregation']}.", "",
             "## Instance specificity: target RGB against a same-class foil (chance 50%)", "",
             f"| | {a} | {b} | {diff} (pp) |", "|---|---:|---:|---:|"]
    for k, name in (("standard_score", "own predicted class as prompt"), ("matched_score", f"fixed prompt ({a}'s prediction), own EEG"),
                    ("swapped_score", "fixed prompt, swapped EEG"), ("gap", "own EEG - swapped EEG (pp)")):
        lines.append(f"| {name} | {f(inst[a][k], signed=k == 'gap')} | {f(inst[b][k], signed=k == 'gap')} | {f(inst[diff][k], signed=True)} |")
    lines += ["", "## General description quality (not picture-specific)", "", f"| | {a} | {b} | {diff} |", "|---|---:|---:|---:|"]
    for k in gkeys:
        unit = 1.0 if k.startswith("words") else 100.0
        lines.append(f"| {k} | {f(report['general'][a][k], unit)} | {f(report['general'][b][k], unit)} | {f(report['general'][diff][k], unit, signed=True)} |")
    lines += ["", "## Caption statistics", "", "| arm | matched = swapped text % | distinct standard captions | same standard caption as the other arm % |", "|---|---:|---:|---:|"]
    for n in args.names:
        c = report["captions"][n]
        lines.append(f"| {n} | {c['matched_equals_swapped_share'] * 100:.1f} | {c['distinct_standard_captions']} | {c['standard_equals_other_arm_share'] * 100:.1f} |")
    if "human_review" in report:
        lines += ["", f"Human review sheet: {report['human_review']['rows']} rows, {report['human_review']['pictures']} pictures, **not scored**."]
    (args.out / "generation_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
