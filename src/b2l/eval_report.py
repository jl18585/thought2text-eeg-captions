"""Stage 5 analysis and report writing (NumPy / pandas only, no torch).

Input: unit-normalised EEG embeddings z (N x D) and candidate image vectors y (N x D), where image i is the
correct one for EEG i, plus the test manifest. Output: metrics with confidence intervals, null controls,
per-condition ranks with the top wrong candidates, and a model-vs-model comparison.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .retrieval_stats import (bootstrap_ci, chance_levels, mcnemar_exact, null_summary, paired_bootstrap_diff,
                              permutation_null, rank_matrix, rank_metrics, shift_curve)
from .utils import save_json


def _contrastive_np(sim: np.ndarray, tau: float) -> float:
    logits = sim.astype(np.float64) / tau

    def ce(a: np.ndarray) -> float:
        m = a.max(axis=1, keepdims=True)
        lse = m[:, 0] + np.log(np.exp(a - m).sum(axis=1))
        return float((lse - np.diag(a)).mean())

    return 0.5 * (ce(logits) + ce(logits.T))


def analyze_run(z: np.ndarray, y: np.ndarray, man: pd.DataFrame, ks=(1, 3, 5, 10), n_boot: int = 10000,
                n_perm: int = 10000, seed: int = 2023, tau: float = 0.07, n_pred: int = 5):
    """Returns (summary_part, ranks_df, sim). `man` rows must be in the same order as z / y."""
    z = np.asarray(z, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = z.shape[0]
    ks = tuple(int(k) for k in ks)
    sim = z @ y.T                                   # rows = EEG conditions, columns = candidate images
    R = rank_matrix(sim)
    ar = np.arange(n)
    rank = R[ar, ar]

    metrics = rank_metrics(rank, ks)
    s = z.sum(axis=0)
    off = sim.copy()
    off[ar, ar] = -np.inf
    best_other = off.max(axis=1)
    order = np.argsort(-sim, axis=1, kind="stable")
    n_pred = min(n_pred, n)
    C = y @ y.T                                     # image-image cosine: how alike two candidates are
    pred1 = order[:, 0]
    clip_pred1_true = C[pred1, ar]
    wrong = pred1 != ar
    c_off = (C.sum() - np.trace(C)) / (n * (n - 1))
    metrics.update({
        "test_cos": float(np.diag(sim).mean()),
        "test_mse": float(((z - y) ** 2).mean()),
        "test_contrastive": _contrastive_np(sim, tau),
        "emb_mean_norm": float(np.linalg.norm(s) / n),
        "pair_cos": float((s @ s - n) / (n * (n - 1))),
        "mean_sim_true": float(np.diag(sim).mean()),
        "mean_sim_pred1": float(sim[ar, pred1].mean()),
        "mean_margin": float((np.diag(sim) - best_other).mean()),
        # when the top pick is wrong, how similar (image-to-image, in CLIP space) is it to the right picture?
        "clip_sim_pred1_true_when_wrong": float(clip_pred1_true[wrong].mean()) if wrong.any() else float("nan"),
    })

    ci = {f"top{k}": bootstrap_ci((rank <= k).astype(float), n_boot, seed) for k in ks}
    ci["mrr"] = bootstrap_ci(1.0 / rank, n_boot, seed)

    null = permutation_null(R, ks, n_perm, seed)
    perm = {key: null_summary(null[key], metrics[key]) for key in null}
    perm["n_perm"] = n_perm
    shifts = {}
    for k in (1, 5):
        if k in ks:
            curve = shift_curve(R, k)
            others = curve[1:]
            shifts[f"top{k}"] = {
                "observed": float(curve[0]), "other_shifts_max": float(others.max()) if n > 1 else float("nan"),
                "other_shifts_mean": float(others.mean()) if n > 1 else float("nan"),
                "observed_is_strict_max": bool(n > 1 and curve[0] > others.max()),
                "curve": [float(v) for v in curve],
            }

    summary = {
        "n_test": n, "n_candidates": n, "ks": list(ks),
        "metrics": metrics, "ci95": ci, "chance": chance_levels(n, ks),
        "controls": {"shuffled_pairing": perm, "cyclic_shift": shifts},
        "baselines": {"mean_image_image_cos": float(c_off)},
    }

    rows = {
        "test_pos": ar, "cond_idx": man["cond_idx"].to_numpy(), "concept": man["concept_name"].to_numpy(),
        "img_relpath": man["img_relpath"].to_numpy(), "rank": rank,
        "sim_true": np.round(np.diag(sim), 5), "margin": np.round(np.diag(sim) - best_other, 5),
        "clip_sim_pred1_true": np.round(clip_pred1_true, 5),
    }
    for k in ks:
        rows[f"correct_top{k}"] = (rank <= k).astype(int)
    names = man["concept_name"].to_numpy()
    for j in range(n_pred):
        rows[f"pred{j + 1}_concept"] = names[order[:, j]]
        rows[f"pred{j + 1}_sim"] = np.round(sim[ar, order[:, j]], 5)
    return summary, pd.DataFrame(rows), sim


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def errors_markdown(name: str, df: pd.DataFrame, n_cases: int = 25) -> str:
    hits = df[df["rank"] == 1]
    miss = df[df["rank"] > 1].copy()
    miss["gap"] = miss["pred1_sim"] - miss["sim_true"]
    worst = miss.sort_values("gap", ascending=False).head(n_cases)
    near = miss.sort_values("rank").head(n_cases)
    lines = [f"# Test retrieval cases — {name}", "",
             f"{len(hits)} of {len(df)} conditions have the correct picture ranked first.", "",
             "## Correct at rank 1", "", ", ".join(sorted(hits["concept"])) or "(none)", ""]

    def table(d: pd.DataFrame) -> list[str]:
        out = ["| true picture | rank | score(true) | 1st pick (score) | 2nd pick | 3rd pick | image similarity 1st pick ↔ true |",
               "|---|---|---|---|---|---|---|"]
        for r in d.itertuples():
            p2 = getattr(r, "pred2_concept", "")
            p3 = getattr(r, "pred3_concept", "")
            out.append(f"| {r.concept} | {r.rank} | {r.sim_true:.3f} | {r.pred1_concept} ({r.pred1_sim:.3f}) "
                       f"| {p2} | {p3} | {r.clip_sim_pred1_true:.3f} |")
        return out

    lines += ["## Most confident errors (largest score gap between the wrong 1st pick and the true picture)", ""]
    lines += table(worst) + ["", "## Near misses (true picture ranked 2nd, 3rd, ...)", ""] + table(near) + [""]
    return "\n".join(lines)


def write_run_files(out_dir: Path, name: str, summary: dict, df: pd.DataFrame, sim: np.ndarray,
                    n_error_cases: int = 25) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(summary, out_dir / "test_summary.json")
    df.to_csv(out_dir / "test_ranks.csv", index=False)
    names = df["concept"].to_numpy()
    pd.DataFrame(sim, index=pd.Index(names, name="eeg_condition"), columns=names).to_csv(
        out_dir / "test_similarity.csv", float_format="%.4f")
    (out_dir / "test_errors.md").write_text(errors_markdown(name, df, n_error_cases))


def compare_runs(runs: dict[str, dict], n_boot: int = 10000, seed: int = 2023) -> dict:
    """runs: name -> {"summary": ..., "df": ranks DataFrame}. Pairwise paired tests on the same test conditions."""
    names = list(runs)
    out = {"runs": names, "pairs": []}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = runs[names[i]]["df"], runs[names[j]]["df"]
            if not np.array_equal(a["cond_idx"].to_numpy(), b["cond_idx"].to_numpy()):
                raise ValueError("runs were evaluated on different test conditions")
            pair = {"a": names[i], "b": names[j]}
            for k in runs[names[i]]["summary"]["ks"]:
                ca, cb = a[f"correct_top{k}"].to_numpy(), b[f"correct_top{k}"].to_numpy()
                pair[f"top{k}"] = {"mcnemar": mcnemar_exact(ca, cb), **paired_bootstrap_diff(ca, cb, n_boot, seed)}
            pair["mrr"] = paired_bootstrap_diff(1.0 / a["rank"].to_numpy(), 1.0 / b["rank"].to_numpy(), n_boot, seed)
            out["pairs"].append(pair)
    return out


def comparison_markdown(tag: str, subject: str, runs: dict[str, dict], comp: dict, reference: str = "") -> str:
    first = next(iter(runs.values()))["summary"]
    ks, ch = first["ks"], first["chance"]
    head = ["run", "val epoch"] + [f"Top-{k}" for k in ks] + ["MRR", "median rank", "cos(EEG, true image)"]
    lines = [f"# Stage 5 — test retrieval, {subject}, tag `{tag}`", "",
             f"{first['n_test']} test conditions (EEG averaged over repetitions), {first['n_candidates']} candidate "
             "images, evaluated once with the checkpoints chosen on the validation split. "
             "Brackets: 95% bootstrap confidence interval over test conditions.", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, r in runs.items():
        s = r["summary"]
        m, ci = s["metrics"], s["ci95"]
        cells = [name, str(s.get("checkpoint_epoch", ""))]
        cells += [f"{_pct(m[f'top{k}'])} [{_pct(ci[f'top{k}'][0])}, {_pct(ci[f'top{k}'][1])}]" for k in ks]
        cells += [f"{m['mrr']:.3f} [{ci['mrr'][0]:.3f}, {ci['mrr'][1]:.3f}]", f"{m['median_rank']:.0f}", f"{m['test_cos']:.3f}"]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("| chance | | " + " | ".join(_pct(ch[f"top{k}"]) for k in ks)
                 + f" | {ch['mrr']:.3f} | {ch['median_rank']:.0f} | |")
    lines += ["", "## Controls", "",
              "| run | shuffled pairing: Top-1 mean / 95th pct / p | shifted pairing: best other shift Top-1 "
              "| real pairing is the strict maximum | untrained network Top-1 / Top-5 |", "|---|---|---|---|---|"]
    for name, r in runs.items():
        c = r["summary"]["controls"]
        sp, sh = c["shuffled_pairing"]["top1"], c["cyclic_shift"].get("top1", {})
        un = c.get("untrained_model", {})
        lines.append(f"| {name} | {_pct(sp['mean'])} / {_pct(sp['p95'])} / {sp['p_value']:.4f} "
                     f"| {_pct(sh.get('other_shifts_max', float('nan')))} | {sh.get('observed_is_strict_max', '')} "
                     f"| {_pct(un.get('top1', float('nan')))} / {_pct(un.get('top5', float('nan')))} |")
    if comp["pairs"]:
        lines += ["", "## Paired comparison (same test conditions)", "",
                  "| A vs B | metric | A − B | 95% CI | only A right | only B right | McNemar p |", "|---|---|---|---|---|---|---|"]
        for p in comp["pairs"]:
            for k in ks:
                d = p[f"top{k}"]
                mc = d["mcnemar"]
                lines.append(f"| {p['a']} vs {p['b']} | Top-{k} | {100 * d['mean_diff']:+.1f} pts "
                             f"| [{100 * d['ci95'][0]:+.1f}, {100 * d['ci95'][1]:+.1f}] | {mc['a_only_correct']} "
                             f"| {mc['b_only_correct']} | {mc['p_value']:.4f} |")
            d = p["mrr"]
            lines.append(f"| {p['a']} vs {p['b']} | MRR | {d['mean_diff']:+.3f} | [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] | | | |")
    if reference:
        lines += ["", reference]
    lines += ["", "These numbers are the fixed test result for this tag. They are not to be used for choosing "
                  "training settings; every evaluation of the test split is logged in `test_evaluations.jsonl`.", ""]
    return "\n".join(lines)
