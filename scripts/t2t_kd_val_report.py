#!/usr/bin/env python
"""Validation-set report for the token-KD groups from the paired RGB forced-choice scores.

Input: the per-trial score files written by `python -m b2l.t2t.kd_score` (one directory per phase, systems
in the order of --groups). Each caption was scored by a frozen image-text model against the target RGB
picture and a different RGB picture of the same class: 1 if the target scores higher, 0.5 on a tie, else 0.

What is computed (all in percentage points, image-clustered):
* main metric    stage3 `standard`  = the group's own predicted class in the prompt, own EEG
* fixed prompt   stage3 `matched`   = group A's predicted class in the prompt, own EEG
* EEG swap       stage3 `swapped`   = same prompt, EEG of another picture of the same class and subject
* drop           matched - swapped, and each group's drop minus group A's drop
* the same for stage2 (frozen image projector read directly, before adaptation) and the stage3 - stage2 change

Uncertainty: scores are averaged over the trials of a target picture first, then pictures are resampled with
replacement (--reps times, the same resampled pictures for every group and contrast). The intervals describe
sampling of validation pictures for this one training seed; they say nothing about seed-to-seed variation.

    python scripts/t2t_kd_val_report.py --score-dir $B2L_ROOT/results/t2t/kd_score_val_seed42 \
        --groups ABCDE --out results/t2t_kd/seed42/val_scoring
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

MAIN_CONTRASTS = [("D", "A"), ("D", "B"), ("D", "E"), ("C", "A"), ("E", "A")]
CONDS = ("standard", "matched", "swapped")


def image_means(df: pd.DataFrame, cols) -> pd.DataFrame:
    return df.groupby("image_id")[list(cols)].mean().sort_index()


class Boot:
    """Shared image resamples: every quantity is evaluated on the same resampled pictures."""

    def __init__(self, n: int, reps: int, seed: int):
        rng = np.random.default_rng(seed)
        self.n, self.reps = n, reps
        self.counts = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(reps)]).astype(np.float32)

    def ci(self, values: np.ndarray, weights: np.ndarray | None = None) -> dict:
        """values: one number per picture (NaN allowed when the picture has no trial in a stratum)."""
        v = np.asarray(values, dtype=np.float64)
        ok = np.isfinite(v)
        if not ok.any():
            return {"mean": None, "ci95": [None, None], "images": 0}
        w = self.counts[:, ok]
        tot = w.sum(1)
        means = (w * v[ok]).sum(1) / np.where(tot > 0, tot, np.nan)
        lo, hi = np.nanquantile(means, [0.025, 0.975])
        return {"mean": float(np.nanmean(v)), "ci95": [float(lo), float(hi)], "images": int(ok.sum())}


def pp(d: dict) -> str:
    if d["mean"] is None:
        return "—"
    return f"{100 * d['mean']:.1f} [{100 * d['ci95'][0]:.1f}, {100 * d['ci95'][1]:.1f}]"


def spp(d: dict) -> str:
    if d["mean"] is None:
        return "—"
    return f"{100 * d['mean']:+.1f} [{100 * d['ci95'][0]:+.1f}, {100 * d['ci95'][1]:+.1f}]"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--score-dir", required=True, help="has stage2/ and stage3/ with system_<i>.csv")
    ap.add_argument("--groups", default="ABCDE")
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=2023)
    ap.add_argument("--norms", default=None)
    ap.add_argument("--rgb-audit", default=None)
    ap.add_argument("--title", default="Token-KD groups: validation-set paired RGB scoring")
    args = ap.parse_args()
    sd, out = Path(args.score_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    groups = list(args.groups)

    data, score_meta = {}, {}
    for phase in ("stage2", "stage3"):
        if not (sd / phase / "system_0.csv").is_file():
            continue
        score_meta[phase] = json.loads((sd / phase / "summary.json").read_text())
        for i, g in enumerate(groups):
            df = pd.read_csv(sd / phase / f"system_{i}.csv")
            df["fixed_right"] = df.fixed_label == df.label_string
            df["native_right"] = df.native_label == df.label_string
            data[(phase, g)] = df.sort_values("record_idx").reset_index(drop=True)
    phases = [p for p in ("stage2", "stage3") if (p, groups[0]) in data]
    ref = data[(phases[0], groups[0])]
    for key, df in data.items():
        if not (df.record_idx.values == ref.record_idx.values).all() or not (df.image_id.values == ref.image_id.values).all():
            raise SystemExit(f"{key}: trials differ from the reference system")
        if not (df.foil_id.values == ref.foil_id.values).all() or not (df.donor_id.values == ref.donor_id.values).all():
            raise SystemExit(f"{key}: foils or donors differ from the reference system")
        if not (df.fixed_label.values == ref.fixed_label.values).all():
            raise SystemExit(f"{key}: fixed prompt labels differ from the reference system")
    images = np.sort(ref.image_id.unique())
    boot = Boot(len(images), args.reps, args.seed)

    def per_image(df, col, mask=None):
        d = df if mask is None else df[mask]
        return d.groupby("image_id")[col].mean().reindex(images).values

    res = {"groups": groups, "phases": phases, "trials": int(len(ref)), "images": int(len(images)),
           "classes": int(ref.label_string.nunique()), "subjects": int(ref.subject.nunique()),
           "bootstrap": {"reps": args.reps, "seed": args.seed, "unit": "target image_id",
                         "note": "validation-picture sampling for one training seed only"},
           "scorer": {p: {k: score_meta[p].get(k) for k in ("model", "revision", "model_commit")} for p in phases},
           "score_files": {p: score_meta[p].get("files") for p in phases},
           "absolute": {}, "main_contrasts": {}, "swap": {}, "swap_donor_not_foil": {}, "adaptation_change": {}, "strata": {}, "ties": {},
           "classifier_on_scored_trials": {}}

    vec = {}
    for (phase, g), df in data.items():
        df["gap"] = df.matched_score - df.swapped_score
        for c in CONDS + ("gap",):
            col = c if c == "gap" else f"{c}_score"
            vec[(phase, g, c)] = per_image(df, col)
        res["absolute"].setdefault(phase, {})[g] = {c: boot.ci(vec[(phase, g, c)]) for c in CONDS}
        res["ties"].setdefault(phase, {})[g] = {c: float((df[f"{c}_score"] == 0.5).mean()) for c in CONDS}
    for g in groups:
        df = data[(phases[-1], g)]
        res["classifier_on_scored_trials"][g] = {"native_label_right": float(df.native_right.mean()),
                                                 "prompt_differs_from_fixed": float((df.native_label != df.fixed_label).mean())}
    res["fixed_label_right"] = float(ref.fixed_right.mean())
    res["donor_is_foil_trials"] = int((ref.donor_id == ref.foil_id).sum())

    for phase in phases:
        res["main_contrasts"][phase] = {
            f"{a}-{b}": boot.ci(vec[(phase, a, "standard")] - vec[(phase, b, "standard")])
            for a, b in MAIN_CONTRASTS if a in groups and b in groups}
        sw = {}
        for g in groups:
            sw[g] = {"drop": boot.ci(vec[(phase, g, "gap")])}
            if g != "A" and "A" in groups:
                sw[g]["drop_minus_A"] = boot.ci(vec[(phase, g, "gap")] - vec[(phase, "A", "gap")])
                sw[g]["matched_minus_A"] = boot.ci(vec[(phase, g, "matched")] - vec[(phase, "A", "matched")])
        res["swap"][phase] = sw
        # The donor picture can coincide with the foil picture (both are "another picture of the class").
        # Then a swapped EEG that carries picture information is pushed below chance, so report the rest too.
        sub = {}
        for g in groups:
            df = data[(phase, g)]
            keep = df.donor_id != df.foil_id
            gv = per_image(df, "gap", keep)
            sub[g] = {"matched": boot.ci(per_image(df, "matched_score", keep)),
                      "swapped": boot.ci(per_image(df, "swapped_score", keep)), "drop": boot.ci(gv),
                      "swapped_when_donor_is_foil": boot.ci(per_image(df, "swapped_score", ~keep)),
                      "trials": int(keep.sum())}
            if g != "A" and "A" in groups:
                da = data[(phase, "A")]
                sub[g]["drop_minus_A"] = boot.ci(gv - per_image(da, "gap", da.donor_id != da.foil_id))
        res["swap_donor_not_foil"][phase] = sub
    if len(phases) == 2:
        for g in groups:
            res["adaptation_change"][g] = {c: boot.ci(vec[("stage3", g, c)] - vec[("stage2", g, c)])
                                           for c in CONDS + ("gap",)}

    # strata on the adapted system: is the class in the prompt right or wrong?
    last = phases[-1]
    for g in groups:
        df = data[(last, g)]
        st = {}
        for name, mask, col in (("standard | own label right", df.native_right, "standard_score"),
                                ("standard | own label wrong", ~df.native_right, "standard_score"),
                                ("matched | fixed label right", df.fixed_right, "matched_score"),
                                ("matched | fixed label wrong", ~df.fixed_right, "matched_score"),
                                ("drop | fixed label right", df.fixed_right, "gap"),
                                ("drop | fixed label wrong", ~df.fixed_right, "gap")):
            d = boot.ci(per_image(df, col, mask))
            d["trials"] = int(mask.sum())
            st[name] = d
        res["strata"][g] = st

    if args.norms and Path(args.norms).is_file():
        res["norms"] = json.loads(Path(args.norms).read_text())
    if args.rgb_audit and Path(args.rgb_audit).is_file():
        res["rgb_audit"] = json.loads(Path(args.rgb_audit).read_text())
    (out / "val_report.json").write_text(json.dumps(res, indent=2, sort_keys=True))

    # ---------------- markdown ----------------
    L = [f"# {args.title}", "",
         f"{res['trials']} validation trials, {res['images']} target pictures, {res['classes']} classes, "
         f"{res['subjects']} subjects. Scorer: `{res['scorer'][last]['model']}` "
         f"(commit `{res['scorer'][last]['model_commit']}`), raw RGB pictures. "
         f"Score per caption: 1 if the target picture beats a different picture of the same class, 0.5 on a tie, 0 otherwise; "
         f"chance is 50.", "",
         f"Intervals: 95% percentile intervals from {args.reps:,} resamples of target pictures "
         f"(trials of a picture averaged first; the same resampled pictures for every group). "
         f"They describe validation-picture sampling for training seed 42 only, not seed-to-seed variation.", ""]
    L += ["## Main metric: adapted system (Stage 3), own predicted class in the prompt", "",
          "| group | score, % | own class prediction right on these trials, % |", "|---|---:|---:|"]
    for g in groups:
        L.append(f"| {g} | {pp(res['absolute'][last][g]['standard'])} | "
                 f"{100 * res['classifier_on_scored_trials'][g]['native_label_right']:.1f} |")
    L += ["", "| contrast | difference, percentage points |", "|---|---:|"]
    L += [f"| {k.replace('-', ' − ')} | {spp(v)} |" for k, v in res["main_contrasts"][last].items()]
    L += ["", f"## Mechanism control: group A's predicted class in every prompt (right on "
              f"{100 * res['fixed_label_right']:.1f}% of trials)", "",
          "`own EEG` and `swapped EEG` use the same prompt, target picture and foil; the swapped EEG comes from "
          "another picture of the same true class seen by the same subject.", ""]
    for phase in phases:
        name = "before adaptation (Stage 2 projector read directly)" if phase == "stage2" else "after adaptation (Stage 3)"
        L += [f"### {name}", "",
              "| group | own EEG, % | swapped EEG, % | drop (own − swapped), pp | drop minus A's drop, pp | own EEG minus A, pp |",
              "|---|---:|---:|---:|---:|---:|"]
        for g in groups:
            a, s = res["absolute"][phase][g], res["swap"][phase][g]
            L.append(f"| {g} | {pp(a['matched'])} | {pp(a['swapped'])} | {spp(s['drop'])} | "
                     f"{spp(s['drop_minus_A']) if 'drop_minus_A' in s else '—'} | "
                     f"{spp(s['matched_minus_A']) if 'matched_minus_A' in s else '—'} |")
        L.append("")
        sub = res["swap_donor_not_foil"][phase]
        L += [f"Trials whose swapped EEG does not come from the foil picture itself "
              f"({sub[groups[0]]['trials']} of {res['trials']}; in the other {res['donor_is_foil_trials']} the donor picture is the foil):", "",
              "| group | own EEG, % | swapped EEG, % | drop, pp | drop minus A's drop, pp | swapped EEG when the donor is the foil, % |",
              "|---|---:|---:|---:|---:|---:|"]
        for g in groups:
            s = sub[g]
            L.append(f"| {g} | {pp(s['matched'])} | {pp(s['swapped'])} | {spp(s['drop'])} | "
                     f"{spp(s['drop_minus_A']) if 'drop_minus_A' in s else '—'} | {pp(s['swapped_when_donor_is_foil'])} |")
        L.append("")
    if res["adaptation_change"]:
        L += ["### Change from before to after adaptation (Stage 3 − Stage 2), pp", "",
              "| group | own label prompt | fixed prompt, own EEG | fixed prompt, swapped EEG | drop |", "|---|---:|---:|---:|---:|"]
        for g in groups:
            c = res["adaptation_change"][g]
            L.append(f"| {g} | {spp(c['standard'])} | {spp(c['matched'])} | {spp(c['swapped'])} | {spp(c['gap'])} |")
        L.append("")
    L += ["## Strata on the adapted system (class in the prompt right / wrong)", "",
          "| group | own label right: score % (trials) | own label wrong: score % (trials) | "
          "fixed label right: drop pp | fixed label wrong: drop pp |", "|---|---:|---:|---:|---:|"]
    for g in groups:
        s = res["strata"][g]
        L.append(f"| {g} | {pp(s['standard | own label right'])} ({s['standard | own label right']['trials']}) | "
                 f"{pp(s['standard | own label wrong'])} ({s['standard | own label wrong']['trials']}) | "
                 f"{spp(s['drop | fixed label right'])} | {spp(s['drop | fixed label wrong'])} |")
    L += ["", "Tie rate (score 0.5) on the adapted system: " +
          ", ".join(f"{g} {100 * res['ties'][last][g]['standard']:.1f}%" for g in groups) + ".", ""]
    if "norms" in res:
        n = res["norms"]
        iv = n["image_vector"]["norm_per_unique_image"]
        L += ["## Vector norms on the validation split", "",
              f"CLIP image vector (regression target, {n['unique_images']} pictures): median {iv['median']:.2f} "
              f"[quartiles {iv['q1']:.2f}, {iv['q3']:.2f}].", "",
              "| group | EEG vector norm, median [Q1, Q3] | EEG norm / image norm, median [Q1, Q3] | cosine to image vector, median |",
              "|---|---:|---:|---:|"]
        for g, v in sorted(n["groups"].items()):
            e, r = v["eeg_vector_norm"], v["ratio_eeg_over_image"]
            L.append(f"| {g} | {e['median']:.2f} [{e['q1']:.2f}, {e['q3']:.2f}] | "
                     f"{r['median']:.3f} [{r['q1']:.3f}, {r['q3']:.3f}] | {v['cosine_to_image_vector']['median']:.3f} |")
        L.append("")
    if "rgb_audit" in res:
        a = res["rgb_audit"]
        L += ["## Coverage", "", f"- RGB pictures: {a.get('summary', '')}"]
        for k in ("candidates", "eligible", "selected"):
            if k in a:
                L.append(f"- control pairing, {k}: {a[k]}")
        L.append("")
    (out / "val_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
