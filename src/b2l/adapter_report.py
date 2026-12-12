"""Stage 6 report (torch-free): comparison table, and re-scoring of stored validation captions.

The text measures (object named, word overlap) are computed from val_captions.csv, so they can be recomputed
on a CPU without the LLM whenever the scoring rules change.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .caption_utils import caption_stats, mentions_concept, unigram_f1
from .utils import git_info, now_str, save_json


def comparison_markdown(tag: str, subject: str, summaries: dict, no_eeg: dict) -> str:
    L = [f"# Stage 6 — adapters `{tag}` ({subject})", "",
         "Validation split (740 conditions never used to train the EEG models or the adapters). "
         "Loss = mean cross-entropy per caption token (lower is better). The test split is not used here.", "",
         "| route | run | best step | val loss | shuffled EEG | mean vector | no EEG position | gap (shuffled − real) | "
         "samples where real < shuffled | token acc | object named (real / shuffled) | word F1 (real / shuffled) | "
         "distinct captions | stop |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, s in summaries.items():
        v, gr, gs = s["validation_best"], s["generation_best"]["real"], s["generation_best"]["shuffled_eeg"]
        n = gr["n"]
        L.append(f"| {s['route']} | `{name}` | {s['best_step']} / {s['train']['steps_run']} | {v['loss']:.4f} | "
                 f"{v['loss_shuffled_eeg']:.4f} | {v['loss_mean_vector']:.4f} | {no_eeg['loss']:.4f} | {v['gap_shuffled']:+.4f} | "
                 f"{v['frac_samples_real_better_than_shuffled']:.1%} | {v['tok_acc']:.3f} | "
                 f"{round(gr['object_rate'] * n)} / {round(gs['object_rate'] * n)} of {n} | "
                 f"{gr['f1_mean']:.3f} / {gs['f1_mean']:.3f} | {gr['n_distinct']} / {n} | {s['train']['stop_reason']} |")
    L += ["", "- **shuffled EEG**: every sample gets the EEG vector of a sample showing a different object. If the loss "
              "does not get worse, the soft prompt carries no sample-specific information.",
          "- **mean vector**: every sample gets the same average training EEG vector.",
          "- **no EEG position**: the frozen LLM with the instruction only (no adapter).",
          "- **object named**: number of generated captions that contain the object name as a whole word; "
          "**word F1**: bag-of-words overlap with the reference caption. Both are quick checks on validation; "
          "stage 8 does the full evaluation on test.", ""]
    return "\n".join(L)


def rescore_route(route_dir: Path) -> dict:
    """Recompute object hits and word overlap of one route from its val_captions.csv; update summary.json."""
    route_dir = Path(route_dir)
    df = pd.read_csv(route_dir / "val_captions.csv", keep_default_na=False)
    summary = json.loads((route_dir / "summary.json").read_text())
    concepts, refs = df["concept"].tolist(), df["reference"].tolist()
    for col, hit, f1 in (("generated", "object_hit", "f1"), ("generated_shuffled", "object_hit_shuffled", "f1_shuffled")):
        df[hit] = [int(mentions_concept(g, c)) for g, c in zip(df[col], concepts)]
        df[f1] = [unigram_f1(g, r) for g, r in zip(df[col], refs)]
    df.to_csv(route_dir / "val_captions.csv", index=False)
    g = summary["generation_best"]
    g["real"] = {**caption_stats(df["generated"].tolist(), concepts), "f1_mean": float(df["f1"].mean())}
    g["shuffled_eeg"] = {**caption_stats(df["generated_shuffled"].tolist(), concepts),
                         "f1_mean": float(df["f1_shuffled"].mean())}
    g["reference"] = caption_stats(refs, concepts)
    summary["rescored"] = {"time": now_str(), "git": git_info(),
                           "note": "text measures recomputed from val_captions.csv; losses and captions unchanged"}
    save_json(summary, route_dir / "summary.json")
    return summary


def rebuild_report(out_root: Path) -> str:
    """Re-score every route listed in adapters.json and rewrite comparison.md."""
    out_root = Path(out_root)
    ad = json.loads((out_root / "adapters.json").read_text())
    runs = ([ad["image_adapter"]] if ad.get("image_adapter") else []) + list(ad["adapters"].values())
    summaries = {a["name"]: rescore_route(out_root / a["name"]) for a in runs}
    md = comparison_markdown(ad["tag"], ad["subject"], summaries, ad["baseline_no_eeg_prompt"])
    (out_root / "comparison.md").write_text(md)
    return md


def paired_stats(out_root: Path, n_boot: int = 10000, seed: int = 2023) -> dict:
    """Bootstrap over validation conditions (same resamples for every quantity): control gaps per route and the
    paired difference between routes. Reads the val_captions.csv files; needs no GPU.

    Loss differences are token-weighted, like the reported losses: sum of per-sample summed nll / sum of tokens.
    """
    import numpy as np

    out_root = Path(out_root)
    ad = json.loads((out_root / "adapters.json").read_text())
    dfs = {r: pd.read_csv(out_root / a["name"] / "val_captions.csv", keep_default_na=False) for r, a in ad["adapters"].items()}
    first = next(iter(dfs.values()))
    n, tok = len(first), first["n_tok"].to_numpy(dtype=float)
    for d in dfs.values():
        if d["cond_idx"].tolist() != first["cond_idx"].tolist():
            raise ValueError("routes have different validation rows")
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))

    def ratio(num):                       # token-weighted mean with a 95% percentile interval
        b = num[idx].sum(1) / tok[idx].sum(1)
        return {"value": float(num.sum() / tok.sum()), "ci95": [float(x) for x in np.percentile(b, [2.5, 97.5])]}

    def mean(x):
        b = x[idx].mean(1)
        return {"value": float(x.mean()), "ci95": [float(v) for v in np.percentile(b, [2.5, 97.5])]}

    nll = {r: {k: d[c].to_numpy(dtype=float) * tok for k, c in (("real", "nll_per_tok"), ("shuf", "nll_per_tok_shuffled"),
                                                                ("mean", "nll_per_tok_meanvec"))} for r, d in dfs.items()}
    out = {"tag": ad["tag"], "subject": ad["subject"], "n_val": n, "n_boot": n_boot, "seed": seed, "routes": {}, "pairs": {}}
    for r, d in dfs.items():
        out["routes"][r] = {
            "name": ad["adapters"][r]["name"],
            "val_loss": ratio(nll[r]["real"]),
            "gap_shuffled": ratio(nll[r]["shuf"] - nll[r]["real"]),
            "gap_mean_vector": ratio(nll[r]["mean"] - nll[r]["real"]),
            "frac_samples_real_better_than_shuffled": float((nll[r]["real"] < nll[r]["shuf"]).mean()),
            "f1_real_minus_shuffled": mean(d["f1"].to_numpy(dtype=float) - d["f1_shuffled"].to_numpy(dtype=float)),
            "object_named": {"real": int(d["object_hit"].sum()), "shuffled": int(d["object_hit_shuffled"].sum()), "n": n},
            "distinct_captions": int(d["generated"].nunique()),
            "most_common_caption": {"text": d["generated"].value_counts().index[0],
                                    "count": int(d["generated"].value_counts().iloc[0])},
        }
    rs = list(dfs)
    for i, a in enumerate(rs):
        for b in rs[i + 1:]:
            out["pairs"][f"{a}_minus_{b}"] = {
                "val_loss": ratio(nll[a]["real"] - nll[b]["real"]),
                "gap_shuffled": ratio((nll[a]["shuf"] - nll[a]["real"]) - (nll[b]["shuf"] - nll[b]["real"])),
                f"frac_samples_{b}_lower_loss": float((nll[b]["real"] < nll[a]["real"]).mean()),
            }
    out["created"] = now_str()
    return out


def paired_stats_markdown(st: dict) -> str:
    def f(x, sign=False):
        s = "+" if sign else ""
        return f"{x['value']:{s}.4f} [{x['ci95'][0]:{s}.4f}, {x['ci95'][1]:{s}.4f}]"

    L = [f"# Stage 6 — validation statistics `{st['tag']}` ({st['subject']})", "",
         f"{st['n_val']} validation conditions, bootstrap with {st['n_boot']} resamples of the conditions (seed {st['seed']}); "
         "square brackets are 95% intervals. Losses are per caption token.", "",
         "| route | val loss | gap: shuffled − real | gap: mean vector − real | samples where real < shuffled | "
         "word F1: real − shuffled | object named (real / shuffled) | distinct captions | most common caption |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r, v in st["routes"].items():
        o, mc = v["object_named"], v["most_common_caption"]
        L.append(f"| {r} | {f(v['val_loss'])} | {f(v['gap_shuffled'], True)} | {f(v['gap_mean_vector'], True)} | "
                 f"{v['frac_samples_real_better_than_shuffled']:.1%} | {f(v['f1_real_minus_shuffled'], True)} | "
                 f"{o['real']} / {o['shuffled']} of {o['n']} | {v['distinct_captions']} | “{mc['text']}” × {mc['count']} |")
    L.append("")
    for k, v in st["pairs"].items():
        a, b = k.split("_minus_")
        frac = v[f"frac_samples_{b}_lower_loss"]
        L += [f"**{a} − {b}** (same validation conditions): val loss {f(v['val_loss'], True)}; "
              f"shuffle gap {f(v['gap_shuffled'], True)}; {b} has the lower loss on {frac:.1%} of the conditions.", ""]
    return "\n".join(L)
