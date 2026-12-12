#!/usr/bin/env python3
"""Audit the two CVPR2017 split files against each other (CPU only, a few seconds).

Questions answered:
  A. How are the records ordered (by subject? same picture order for every subject?).
  B. Is `block_splits_by_image_all.pth` a split by picture (no picture in two of train/val/test)?
  C. What does `block_splits_by_image_single.pth` contain (sizes, index range, coverage)?
  D. Used the way the pipeline (and the authors' code) uses it - indices applied to the record list of ONE
     subject - where do the resulting trials sit in the all-subject split? The Stage-1 encoder is trained on the
     all-subject train split and reused for every subject-wise run, so a subject-wise test trial that is in the
     all-subject train split has been seen in training.
  E. The same question if the single-split indices are read as indices into the full record list.

    python scripts/t2t_audit_splits.py --config configs/t2t/base.yaml [--out split_audit.json]
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import torch

from b2l.config import load_config

NAMES = ("train", "val", "test")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/t2t/base.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config, overrides=a.set)
    d = cfg["data"]
    len_min, len_max, split_num = int(d.get("len_min", 450)), int(d.get("len_max", 600)), int(d.get("split_num", 0))

    loaded = torch.load(d["eeg_dataset"], map_location="cpu", weights_only=False)
    ds = loaded["dataset"]
    n = len(ds)
    subj = [int(r["subject"]) for r in ds]
    img = [int(r["image"]) for r in ds]
    lab = [int(r["label"]) for r in ds]
    ok_len = [len_min <= int(r["eeg"].size(1)) <= len_max for r in ds]
    subjects = sorted(set(subj))
    rep: dict = {"n_records": n, "n_images": len(set(img)), "subjects": subjects}

    # ---- A. record order
    runs = 1 + sum(1 for i in range(1, n) if subj[i] != subj[i - 1])
    per_subj = {s: [i for i in range(n) if subj[i] == s] for s in subjects}
    rep["A"] = {
        "subject_runs": runs,
        "records_per_subject": {s: len(v) for s, v in per_subj.items()},
        "global_index_range_per_subject": {s: [v[0], v[-1]] for s, v in per_subj.items()},
        "duplicate_subject_image_pairs": n - len(set(zip(subj, img))),
        "bad_length_per_subject": {s: sum(1 for i in v if not ok_len[i]) for s, v in per_subj.items()},
    }
    ref = per_subj[subjects[0]]
    same_pos = {}
    for s in subjects:
        v = per_subj[s]
        m = min(len(v), len(ref))
        same_pos[s] = sum(1 for p in range(m) if img[v[p]] == img[ref[p]])
    rep["A"]["positions_with_same_image_as_first_subject"] = same_pos
    print(f"A. records={n} images={rep['n_images']} subjects={subjects} | subject runs in file order: {runs}")
    print(f"   records per subject: {rep['A']['records_per_subject']}")
    print(f"   global index range per subject: {rep['A']['global_index_range_per_subject']}")
    print(f"   duplicate (subject, image) pairs: {rep['A']['duplicate_subject_image_pairs']} | "
          f"bad-length records per subject: {rep['A']['bad_length_per_subject']}")
    print(f"   positions p where subject s shows the same picture as subject {subjects[0]} at p: {same_pos}")

    def load_split(path):
        sp = torch.load(path, map_location="cpu", weights_only=False)
        splits = sp["splits"]
        return splits, {k: [int(i) for i in splits[split_num][k]] for k in NAMES}

    def describe(tag, splits, S):
        allidx = [i for k in NAMES for i in S[k]]
        info = {
            "n_split_variants": len(splits),
            "sizes": {k: len(S[k]) for k in NAMES},
            "index_min": min(allidx), "index_max": max(allidx),
            "indices_in_two_parts": len(allidx) - len(set(allidx)),
            "distinct_indices": len(set(allidx)),
        }
        print(f"{tag} split variants in file: {len(splits)} | sizes {info['sizes']} | index range "
              f"[{info['index_min']}, {info['index_max']}] | distinct {info['distinct_indices']} | "
              f"index in two parts: {info['indices_in_two_parts']}")
        return info

    # ---- B. all-subject split
    splits_all, A = load_split(d["splits_all_path"])
    rep["B"] = describe("B. all-split:", splits_all, A)
    where_all = {}
    for k in NAMES:
        for g in A[k]:
            where_all[g] = k
    img_sets = {k: {img[g] for g in A[k]} for k in NAMES}
    rep["B"]["images"] = {k: len(v) for k, v in img_sets.items()}
    rep["B"]["image_overlap"] = {f"{x}&{y}": len(img_sets[x] & img_sets[y]) for x in NAMES for y in NAMES if x < y}
    rep["B"]["records_not_in_any_part"] = n - len(where_all)
    rep["B"]["per_subject"] = {s: dict(Counter(where_all.get(g, "none") for g in per_subj[s])) for s in subjects}
    rep["B"]["classes_per_part"] = {k: len({lab[g] for g in A[k]}) for k in NAMES}
    print(f"   pictures per part {rep['B']['images']} | pictures in two parts {rep['B']['image_overlap']} | "
          f"records in no part: {rep['B']['records_not_in_any_part']} | classes per part {rep['B']['classes_per_part']}")
    print(f"   per subject: {rep['B']['per_subject']}")
    img_part = {}
    for k in NAMES:
        for im in img_sets[k]:
            img_part.setdefault(im, set()).add(k)

    # ---- C. single-subject split file
    splits_single, S = load_split(d["splits_single_path"])
    rep["C"] = describe("C. single-split:", splits_single, S)
    rep["C"]["max_index_vs_smallest_subject"] = [rep["C"]["index_max"], min(len(v) for v in per_subj.values())]
    used = sorted({i for k in NAMES for i in S[k]})
    gaps = sum(1 for x, y in zip(used, used[1:]) if y != x + 1)
    rep["C"]["index_gaps"] = gaps
    rep["C"]["first_indices"] = used[:12]
    print(f"   smallest subject has {rep['C']['max_index_vs_smallest_subject'][1]} records | gaps between used "
          f"indices: {gaps} | first used indices: {used[:12]} | parity of used indices: "
          f"{dict(Counter(i % 2 for i in used))}")

    # ---- D. the way the pipeline uses it: index into ONE subject's record list
    print("D. single-split indices applied to one subject's record list (pipeline and authors' code):")
    rep["D"] = {}
    for s in subjects:
        L = per_subj[s]
        out_of_range = sum(1 for k in NAMES for i in S[k] if i >= len(L))
        g = {k: [L[i] for i in S[k] if i < len(L) and ok_len[L[i]]] for k in NAMES}
        im = {k: {img[x] for x in g[k]} for k in NAMES}
        cross = {k: dict(Counter(where_all.get(x, "none") if ok_len[x] else "bad_len" for x in g[k])) for k in NAMES}
        within = {f"{x}&{y}": len(im[x] & im[y]) for x in NAMES for y in NAMES if x < y}
        test_img_part = dict(Counter("+".join(sorted(img_part.get(i, {"none"}))) for i in im["test"]))
        rep["D"][s] = {
            "kept": {k: len(g[k]) for k in NAMES}, "out_of_range": out_of_range,
            "picture_overlap_within_subject": within, "where_in_all_split": cross,
            "test_pictures_by_all_split_part": test_img_part,
            "classes_in_test": len({lab[x] for x in g["test"]}),
        }
        seen = cross["test"].get("train", 0)
        print(f"   subject {s}: kept {rep['D'][s]['kept']} | subject-wise TEST trials sit in all-split "
              f"{cross['test']} -> seen by Stage-1 training: {seen}/{len(g['test'])} | subject-wise TRAIN in "
              f"all-split {cross['train']} | pictures shared between this subject's parts {within}")

    # ---- F. picture-aligned reading (splits.single_split_align=picture; default of the clean protocol)
    print("F. single-split indices read as pictures (indices into the full list -> picture -> this subject's trial):")
    rep["F"] = {}
    if all(i < n for k in NAMES for i in S[k]):
        for s in subjects:
            L = per_subj[s]
            pos_of_pic = {}
            for pos, gidx in enumerate(L):
                pos_of_pic.setdefault(img[gidx], pos)
            g = {k: [L[pos_of_pic[img[i]]] for i in S[k] if img[i] in pos_of_pic] for k in NAMES}
            g = {k: [x for x in v if ok_len[x]] for k, v in g.items()}
            g_pos = {k: [L[i] for i in S[k] if i < len(L) and ok_len[L[i]]] for k in NAMES}
            cross = {k: dict(Counter(where_all.get(x, "none") for x in g[k])) for k in NAMES}
            same = {k: set(g[k]) == set(g_pos[k]) for k in NAMES}
            im = {k: {img[x] for x in g[k]} for k in NAMES}
            rep["F"][s] = {
                "kept": {k: len(g[k]) for k in NAMES}, "where_in_all_split": cross,
                "same_trials_as_positional_reading": same,
                "picture_overlap_within_subject": {f"{x}&{y}": len(im[x] & im[y]) for x in NAMES for y in NAMES if x < y},
            }
            print(f"   subject {s}: kept {rep['F'][s]['kept']} | TEST in all-split {cross['test']} | TRAIN in all-split "
                  f"{cross['train']} | VAL in all-split {cross['val']} | same trials as positional reading: {same}")

    # ---- E. the other reading: indices into the full record list
    inside = all(i < n for k in NAMES for i in S[k])
    rep["E"] = {"all_indices_valid": inside}
    if inside:
        rep["E"]["subjects"] = {k: dict(Counter(subj[i] for i in S[k])) for k in NAMES}
        rep["E"]["where_in_all_split"] = {k: dict(Counter(where_all.get(i, "none") for i in S[k])) for k in NAMES}
        print(f"E. single-split indices read as indices into the full list: subjects {rep['E']['subjects']} | "
              f"position in all-split {rep['E']['where_in_all_split']}")

    out = Path(a.out) if a.out else Path(cfg["experiment"]["output_root"]) / "results" / "t2t" / "split_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
