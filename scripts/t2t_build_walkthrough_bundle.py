#!/usr/bin/env python3
"""Build the complete Brain-to-Text (Thought2Text) engineering walkthrough data bundle & figures.

Reads the committed experimental artifacts under `results/t2t/` and deterministically produces:
  1. `results/t2t/walkthrough/all_predictions_unified.csv`
     (19,870 rows: 2 LLMs x 5 variants x 1,987 test samples, standardized schema)
  2. `results/t2t/walkthrough/subject_predictions_unified.csv`
     (2 LLMs x 6 subjects x 2 variants, standardized schema)
  3. `results/t2t/walkthrough/diagnostics_summary.json`
     (conditional cls_correct=1/0 metrics, refusal & prompt-leak stats, 3 trace samples)
  4. `results/t2t/walkthrough/author_zip_anchor.{md,json}` (when `--author-zip` is provided)
  5. `results/t2t/walkthrough/figures/*.png` (4 publication-ready diagnostic plots)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from b2l.t2t.constants import VARIANT_NAMES
from b2l.t2t.evaluate import evaluate_author_predictions_zip
from b2l.utils import git_info, now_str, save_json

LLMS: list[tuple[str, str]] = [
    ("Mistral-7B-Instruct-v0.3", "mistralai/Mistral-7B-Instruct-v0.3"),
    ("Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-7B-Instruct"),
]
TRACE_SAMPLE_IDS: tuple[int, ...] = (476, 5, 48)

# Official Table 2 values from Thought2Text (Mishra et al., NAACL Findings 2025, arXiv:2410.07507v2).
PAPER_TABLE2: dict[str, dict[str, dict[str, float]]] = {
    "Mistral-7B-Instruct-v0.3": {
        "ALL": {"rouge1": 30.6, "rouge2": 8.8, "rougeL": 28.0, "bleu1": 26.0, "bleu4": 6.1, "meteor": 26.2, "bert": 0.89, "flu": 4.79, "ade": 1.65},
        "NO_STAGE2": {"rouge1": 29.2, "rouge2": 7.3, "rougeL": 26.5, "bleu1": 24.1, "bleu4": 5.0, "meteor": 24.0, "bert": 0.89, "flu": 4.77, "ade": 1.60},
        "ONLY_EEG": {"rouge1": 26.7, "rouge2": 5.3, "rougeL": 23.5, "bleu1": 23.3, "bleu4": 4.2, "meteor": 22.0, "bert": 0.88, "flu": 4.82, "ade": 1.25},
        "ONLY_OBJ": {"rouge1": 17.6, "rouge2": 3.4, "rougeL": 14.8, "bleu1": 14.5, "bleu4": 2.5, "meteor": 23.2, "bert": 0.86, "flu": 4.46, "ade": 1.52},
        "OBJ+RAND_EMB": {"rouge1": 17.9, "rouge2": 3.6, "rougeL": 15.1, "bleu1": 15.7, "bleu4": 2.9, "meteor": 22.8, "bert": 0.87, "flu": 4.89, "ade": 1.55},
    },
    "Qwen2.5-7B-Instruct": {
        "ALL": {"rouge1": 26.4, "rouge2": 4.6, "rougeL": 22.8, "bleu1": 22.7, "bleu4": 3.7, "meteor": 21.1, "bert": 0.88, "flu": 4.75, "ade": 1.28},
        "NO_STAGE2": {"rouge1": 24.4, "rouge2": 4.1, "rougeL": 20.9, "bleu1": 20.7, "bleu4": 3.3, "meteor": 20.2, "bert": 0.88, "flu": 4.66, "ade": 1.24},
        "ONLY_EEG": {"rouge1": 25.2, "rouge2": 3.6, "rougeL": 21.5, "bleu1": 21.9, "bleu4": 3.2, "meteor": 20.2, "bert": 0.88, "flu": 4.77, "ade": 1.10},
        "ONLY_OBJ": {"rouge1": 17.6, "rouge2": 2.8, "rougeL": 14.5, "bleu1": 14.8, "bleu4": 2.4, "meteor": 21.0, "bert": 0.85, "flu": 3.91, "ade": 1.47},
        "OBJ+RAND_EMB": {"rouge1": 1.7, "rouge2": 0.1, "rougeL": 1.6, "bleu1": 1.3, "bleu4": 0.3, "meteor": 6.4, "bert": 0.84, "flu": 4.73, "ade": 1.01},
    },
}


# Subject-wise scopes taken from another run tag. Subject 1 uses the picture-aligned single-subject split
# (tag t2t_v1_picsplit): with the authors' positional reading 106 of its 163 test trials were Stage-1 train or
# val trials (results/t2t/split_audit.json). The positional results stay under t2t_v1 and are not used here.
SUBJECT_TAG = {"subject-1": "t2t_v1_picsplit"}


def _scope_tag(t2t_root: Path, slug: str, scope: str) -> str:
    tag = SUBJECT_TAG.get(scope, "t2t_v1")
    return tag if (t2t_root / tag / slug / "author" / scope).exists() else "t2t_v1"


def _merge_infer_eval(
    base_dir: Path,
    *,
    model_id: str,
    variant: str,
    protocol: str,
    scope: str,
    judge_model: str = "microsoft/phi-4",
) -> pd.DataFrame:
    inf_p = base_dir / "infer" / f"{variant}.csv"
    ev_p = base_dir / "eval" / f"per_sample_{variant}.csv"
    inf = pd.read_csv(inf_p)
    ev = pd.read_csv(ev_p)
    if len(inf) != len(ev):
        raise ValueError(f"Row mismatch between {inf_p} ({len(inf)}) and {ev_p} ({len(ev)})")

    ref_inf = inf["Expected Caption"].fillna("").astype(str).str.replace("<s>", "", regex=False).str.replace("</s>", "", regex=False).str.strip()
    ref_ev = ev["reference"].fillna("").astype(str).str.strip()
    if not (ref_inf == ref_ev).all():
        raise ValueError(f"Reference mismatch between {inf_p} and {ev_p}")
    if not (inf["Expected object"].astype(str) == ev["expected_object"].astype(str)).all():
        raise ValueError(f"Expected object mismatch between {inf_p} and {ev_p}")
    if not (inf["Predicted object"].astype(str) == ev["predicted_object"].astype(str)).all():
        raise ValueError(f"Predicted object mismatch between {inf_p} and {ev_p}")

    image_ids = [Path(str(p)).stem for p in inf["Ground Truth Image"]]
    synsets = [img_id.split("_")[0] for img_id in image_ids]

    return pd.DataFrame(
        {
            "sample_id": np.arange(len(inf), dtype=np.int64),
            "subject_id": inf["subject"].astype(int),
            "image_id": image_ids,
            "synset": synsets,
            "model": model_id,
            "variant": variant,
            "protocol": protocol,
            "scope": scope,
            "true_label": ev["expected_object"].astype(str),
            "pred_label": ev["predicted_object"].astype(str),
            "cls_correct": ev["cls_correct"].astype(int),
            "reference": ev["reference"].astype(str),
            "prediction": ev["candidate_raw"].fillna("").astype(str),
            "prediction_clean": ev["candidate"].fillna("").astype(str),
            "judge_model": judge_model,
            "fluency": ev["phi4_fluency"].astype(float),
            "adequacy": ev["phi4_adequacy"].astype(float),
            "rouge1": ev["rouge1"].astype(float),
            "rouge2": ev["rouge2"].astype(float),
            "rougeL": ev["rougeL"].astype(float),
            "bleu1": ev["bleu1"].astype(float),
            "bleu4": ev["bleu4"].astype(float),
            "meteor": ev["meteor"].astype(float),
            "bertscore_f1": ev["bertscore_f1"].astype(float),
            "exp_hit": ev["exp_hit"].astype(int),
            "pred_hit": ev["pred_hit"].astype(int),
            "refuse": ev["refuse"].astype(int),
            "prompt_leak": ev["prompt_leak"].astype(int),
            "n_tokens": inf["n_tokens"].astype(int),
        }
    )


def _group_stats(df: pd.DataFrame) -> dict[str, Any]:
    return {
        "n": int(len(df)),
        "rouge1": round(float(df["rouge1"].mean() * 100), 2) if len(df) else None,
        "rouge2": round(float(df["rouge2"].mean() * 100), 2) if len(df) else None,
        "rougeL": round(float(df["rougeL"].mean() * 100), 2) if len(df) else None,
        "bleu1": round(float(df["bleu1"].mean() * 100), 2) if len(df) else None,
        "bleu4": round(float(df["bleu4"].mean() * 100), 2) if len(df) else None,
        "meteor": round(float(df["meteor"].mean() * 100), 2) if len(df) else None,
        "bertscore_f1": round(float(df["bertscore_f1"].mean()), 4) if len(df) else None,
        "fluency": round(float(df["fluency"].mean()), 3) if len(df) else None,
        "adequacy": round(float(df["adequacy"].mean()), 3) if len(df) else None,
        "exp_hit_pct": round(float(df["exp_hit"].mean() * 100), 2) if len(df) else None,
        "pred_hit_pct": round(float(df["pred_hit"].mean() * 100), 2) if len(df) else None,
        "refuse_pct": round(float(df["refuse"].mean() * 100), 2) if len(df) else None,
        "prompt_leak_pct": round(float(df["prompt_leak"].mean() * 100), 2) if len(df) else None,
    }


def _plot_figures(
    t2t_root: Path,
    out_fig_dir: Path,
    all_df: pd.DataFrame,
    sub_df: pd.DataFrame,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 160,
        }
    )

    # ---- Figure 1: Stage 1 training curves ----
    s1_metrics = pd.read_csv(t2t_root / "stage1" / "channelnet_author_seed42" / "metrics.csv")
    s1_sum = json.loads((t2t_root / "stage1" / "channelnet_author_seed42" / "summary.json").read_text())
    best_ep = int(s1_sum["best_epoch"])

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9))
    ep = s1_metrics["epoch"]

    axes[0].plot(ep, s1_metrics["train_loss"], label="Train total (CE+MSE)", color="#1f77b4", lw=1.8)
    axes[0].plot(ep, s1_metrics["val_loss"], label="Val total (CE+MSE)", color="#d62728", lw=1.8)
    axes[0].plot(ep, s1_metrics["val_ce"], label="Val CE", color="#ff7f0e", ls="--", lw=1.3)
    axes[0].axvline(best_ep, color="gray", ls=":", lw=1.2)
    axes[0].set_title("Stage 1: Loss Convergence")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend(frameon=False, fontsize=8.5)
    axes[0].grid(alpha=0.25)

    axes[1].plot(ep, s1_metrics["train_acc"] * 100, label="Train 40-class Acc", color="#1f77b4", lw=1.8)
    axes[1].plot(ep, s1_metrics["val_acc"] * 100, label="Val 40-class Acc", color="#2ca02c", lw=1.8)
    axes[1].axvline(best_ep, color="gray", ls=":", lw=1.2, label=f"Best epoch={best_ep} (val {s1_sum['best_val']['acc']*100:.1f}%)")
    axes[1].axhline(s1_sum["test"]["acc"] * 100, color="#9467bd", ls="--", lw=1.3, label=f"Test Acc={s1_sum['test']['acc']*100:.1f}%")
    axes[1].set_title("Stage 1: Object Classification Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend(frameon=False, fontsize=8.5)
    axes[1].grid(alpha=0.25)

    axes[2].plot(ep, s1_metrics["val_cos_sim"], label="Val Cosine(EEG, CLIP)", color="#17becf", lw=1.8)
    ax2r = axes[2].twinx()
    ax2r.spines["top"].set_visible(False)
    ax2r.plot(ep, s1_metrics["val_mse"], label="Val MSE(EEG, CLIP)", color="#e377c2", ls="--", lw=1.5)
    axes[2].axvline(best_ep, color="gray", ls=":", lw=1.2)
    axes[2].set_title("Stage 1: CLIP Embedding Alignment")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Cosine Similarity", color="#17becf")
    ax2r.set_ylabel("MSE", color="#e377c2")
    axes[2].grid(alpha=0.25)
    h1, l1 = axes[2].get_legend_handles_labels()
    h2, l2 = ax2r.get_legend_handles_labels()
    axes[2].legend(h1 + h2, l1 + l2, frameon=True, facecolor="white", framealpha=0.85, edgecolor="none", fontsize=8.5, loc="lower right")

    fig.suptitle("Stage 1 (ChannelNet + CLIP ViT-B/32 MSE + 40-class CE, protocol=author)", fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(out_fig_dir / "stage1_curves.png", bbox_inches="tight")
    plt.close(fig)

    # ---- Figure 2: Stage 2 & Stage 3 loss curves ----
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), sharey=True)
    for ax, (slug, _) in zip(axes, LLMS):
        s_all = json.loads((t2t_root / "t2t_v1" / slug / "author" / "all" / "all" / "summary.json").read_text())
        s_no2 = json.loads((t2t_root / "t2t_v1" / slug / "author" / "all" / "no_stage2" / "summary.json").read_text())
        s_sub1_no2 = json.loads((t2t_root / _scope_tag(t2t_root, slug, "subject-1") / slug / "author" / "subject-1" / "no_stage2" / "summary.json").read_text())

        h2 = pd.DataFrame(s_all["stage2"]["history"])
        h3 = pd.DataFrame(s_all["stage3"]["history"])
        hn = pd.DataFrame(s_no2["stage3"]["history"])
        hs = pd.DataFrame(s_sub1_no2["stage3"]["history"])

        ax.plot(h2["epoch"], h2["val_loss"], marker="o", label="Stage 2 (CLIP image, all)", color="#1f77b4", lw=2.0)
        ax.plot(h3["epoch"], h3["val_loss"], marker="s", label="Stage 3 ALL (EEG after S2)", color="#2ca02c", lw=2.0)
        ax.plot(hn["epoch"], hn["val_loss"], marker="^", label="Stage 3 NO_STAGE2 (EEG only, all)", color="#ff7f0e", lw=2.0)
        ax.plot(hs["epoch"], hs["val_loss"], marker="x", ls="--", label="Stage 3 NO_STAGE2 (subject-1 only)", color="#d62728", lw=1.6)
        ax.set_title(slug)
        ax.set_xlabel("Epoch within stage")
        ax.set_xticks(range(0, 6))
        ax.set_ylim(2.4, 6.2)
        ax.grid(alpha=0.25)
        ax.legend(frameon=True, facecolor="white", framealpha=0.88, edgecolor="none", fontsize=8.3, loc="center right", bbox_to_anchor=(0.99, 0.60))
    axes[0].set_ylabel("Validation Cross-Entropy Loss")
    fig.suptitle("Stage 2 & Stage 3 Projector Convergence (ALL vs NO_STAGE2)", fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(out_fig_dir / "stage23_curves.png", bbox_inches="tight")
    plt.close(fig)

    # ---- Figure 3: All-subjects 5-variant comparison (with paper Table 2 markers) ----
    variants = list(VARIANT_NAMES)
    x = np.arange(len(variants))
    width = 0.35

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.8))
    panels = [
        ("rouge1", "ROUGE-1 (%)", 100.0, "rouge1"),
        ("bleu1", "BLEU-1 (%)", 100.0, "bleu1"),
        ("adequacy", "Adequacy (1-5; Phi-4 vs Paper GPT-4o)", 1.0, "ade"),
        ("exp_hit", "True Object Mentioned — ExpHit (%)", 100.0, None),
    ]
    colors = {"Mistral-7B-Instruct-v0.3": "#2b6cb0", "Qwen2.5-7B-Instruct": "#dd6b20"}

    for ax, (col, ylabel, scale, paper_k) in zip(axes.flat, panels):
        for i, (slug, model_id) in enumerate(LLMS):
            offset = (i - 0.5) * width
            vals = [all_df[(all_df["model"] == model_id) & (all_df["variant"] == v)][col].mean() * scale for v in variants]
            pvals = [PAPER_TABLE2[slug][v][paper_k] for v in variants] if paper_k is not None else [None] * len(variants)
            bars = ax.bar(x + offset, vals, width=width * 0.92, label=f"{slug} (Ours)", color=colors[slug], alpha=0.88)
            for b, val, pv in zip(bars, vals, pvals):
                fmt = f"{val:.2f}" if scale == 1.0 else f"{val:.1f}"
                top_y = max(val, pv) if pv is not None else val
                pad = 0.055 if scale == 1.0 else 0.9
                ax.text(b.get_x() + b.get_width() / 2, top_y + pad, fmt, ha="center", va="bottom", fontsize=7.5)
            if paper_k is not None:
                ax.scatter(
                    x + offset,
                    pvals,
                    marker="D",
                    s=34,
                    color="black",
                    zorder=5,
                    label="Paper Table 2" if i == 0 else None,
                )
        ax.set_xticks(x)
        ax.set_xticklabels(variants, rotation=15, ha="right")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
        if col == "adequacy":
            ax.set_ylim(0.8, 2.25)
        elif col == "rouge1":
            ax.set_ylim(0, 38)
        elif col == "bleu1":
            ax.set_ylim(0, 31)
        elif col == "exp_hit":
            ax.set_ylim(0, 58)
    axes[0, 0].legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.suptitle("All-Subjects Evaluation (N = 1,987, protocol=author) vs Paper Table 2", fontsize=12.5, y=1.01)
    fig.tight_layout()
    fig.savefig(out_fig_dir / "all_variants_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # ---- Figure 4: 6-subject subject-wise stability ----
    subs = [f"subject-{i}" for i in range(1, 7)]
    sx = np.arange(len(subs))
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.0))

    for ax, (slug, model_id) in zip(axes[:2], LLMS):
        b_all = [sub_df[(sub_df["model"] == model_id) & (sub_df["scope"] == s) & (sub_df["variant"] == "ALL")]["bleu1"].mean() * 100 for s in subs]
        b_no2 = [sub_df[(sub_df["model"] == model_id) & (sub_df["scope"] == s) & (sub_df["variant"] == "NO_STAGE2")]["bleu1"].mean() * 100 for s in subs]
        ax.bar(sx - 0.18, b_all, width=0.34, label="ALL", color="#2b6cb0")
        ax.bar(sx + 0.18, b_no2, width=0.34, label="NO_STAGE2", color="#e53e3e")
        ax.set_title(f"{slug}: BLEU-1 across Subjects")
        ax.set_xticks(sx)
        ax.set_xticklabels([f"S{i}" for i in range(1, 7)])
        ax.set_ylabel("BLEU-1 (%)")
        ax.set_ylim(0, 30)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False, fontsize=8.5)

    # Panel 3: Stage-1 ClsAcc & Qwen NO_STAGE2 Refusal rate across subjects
    cls_acc = [sub_df[(sub_df["model"] == LLMS[0][1]) & (sub_df["scope"] == s) & (sub_df["variant"] == "ALL")]["cls_correct"].mean() * 100 for s in subs]
    q_ref_all = [sub_df[(sub_df["model"] == LLMS[1][1]) & (sub_df["scope"] == s) & (sub_df["variant"] == "ALL")]["refuse"].mean() * 100 for s in subs]
    q_ref_no2 = [sub_df[(sub_df["model"] == LLMS[1][1]) & (sub_df["scope"] == s) & (sub_df["variant"] == "NO_STAGE2")]["refuse"].mean() * 100 for s in subs]
    axes[2].plot(sx, cls_acc, marker="o", lw=2.0, color="#2ca02c", label="Stage-1 ClsAcc (%)")
    axes[2].plot(sx, q_ref_all, marker="s", lw=1.8, color="#dd6b20", label="Qwen ALL Refuse (%)")
    axes[2].plot(sx, q_ref_no2, marker="^", lw=1.8, ls="--", color="#d62728", label="Qwen NO_STAGE2 Refuse (%)")
    axes[2].set_title("Per-Subject ClsAcc & Qwen Refusal Rate")
    axes[2].set_xticks(sx)
    axes[2].set_xticklabels([f"S{i}" for i in range(1, 7)])
    axes[2].set_ylabel("Percentage (%)")
    axes[2].set_ylim(0, 100)
    axes[2].grid(alpha=0.25)
    axes[2].legend(frameon=False, fontsize=8.5)

    fig.suptitle("Subject-Wise Stability (Subjects 1–6, N = 161–164 per subject, protocol=author)", fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(out_fig_dir / "subject_wise_stability.png", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Thought2Text walkthrough bundle and figures")
    ap.add_argument("--t2t-root", default=str(REPO / "results" / "t2t"))
    ap.add_argument("--out-dir", default=str(REPO / "results" / "t2t" / "walkthrough"))
    ap.add_argument("--author-zip", default=None, help="Optional Thought2Text official eval/predictions.zip")
    args = ap.parse_args()

    t2t_root = Path(args.t2t_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build unified all-subjects per-sample CSV (2 LLMs x 5 variants x 1,987)
    all_parts: list[pd.DataFrame] = []
    for slug, model_id in LLMS:
        base_dir = t2t_root / "t2t_v1" / slug / "author" / "all"
        for v in VARIANT_NAMES:
            all_parts.append(_merge_infer_eval(base_dir, model_id=model_id, variant=v, protocol="author", scope="all"))
    all_df = pd.concat(all_parts, ignore_index=True)

    # Verify cross-model sample_id alignment on ALL
    m_all = all_df[(all_df["model"] == LLMS[0][1]) & (all_df["variant"] == "ALL")].reset_index(drop=True)
    q_all = all_df[(all_df["model"] == LLMS[1][1]) & (all_df["variant"] == "ALL")].reset_index(drop=True)
    assert (m_all["image_id"] == q_all["image_id"]).all(), "Cross-model image_id alignment failed!"
    assert (m_all["subject_id"] == q_all["subject_id"]).all(), "Cross-model subject_id alignment failed!"
    assert (m_all["pred_label"] == q_all["pred_label"]).all(), "Cross-model pred_label alignment failed!"

    all_csv = out_dir / "all_predictions_unified.csv"
    all_df.to_csv(all_csv, index=False)
    print(f"Wrote {all_csv} ({len(all_df)} rows)")

    # 2. Build unified subject-wise per-sample CSV (2 LLMs x 6 subjects x 2 variants)
    sub_parts: list[pd.DataFrame] = []
    for slug, model_id in LLMS:
        for s in range(1, 7):
            scope = f"subject-{s}"
            run_tag = _scope_tag(t2t_root, slug, scope)
            base_dir = t2t_root / run_tag / slug / "author" / scope
            for v in ("ALL", "NO_STAGE2"):
                part = _merge_infer_eval(base_dir, model_id=model_id, variant=v, protocol="author", scope=scope)
                part["run_tag"] = run_tag
                sub_parts.append(part)
    sub_df = pd.concat(sub_parts, ignore_index=True)
    sub_csv = out_dir / "subject_predictions_unified.csv"
    sub_df.to_csv(sub_csv, index=False)
    print(f"Wrote {sub_csv} ({len(sub_df)} rows)")

    # 3. Diagnostics summary JSON (conditional cls_correct=1/0, refusal, prompt leak, 3 trace samples)
    cond_breakdown: dict[str, dict[str, Any]] = {}
    for slug, model_id in LLMS:
        cond_breakdown[slug] = {}
        for v in VARIANT_NAMES:
            sub = all_df[(all_df["model"] == model_id) & (all_df["variant"] == v)]
            cond_breakdown[slug][v] = {
                "overall": _group_stats(sub),
                "cls_correct_1": _group_stats(sub[sub["cls_correct"] == 1]),
                "cls_correct_0": _group_stats(sub[sub["cls_correct"] == 0]),
            }

    traces: dict[str, Any] = {}
    for sid in TRACE_SAMPLE_IDS:
        ref_row = m_all.loc[sid]
        rec: dict[str, Any] = {
            "sample_id": int(sid),
            "subject_id": int(ref_row["subject_id"]),
            "image_id": str(ref_row["image_id"]),
            "synset": str(ref_row["synset"]),
            "true_label": str(ref_row["true_label"]),
            "pred_label": str(ref_row["pred_label"]),
            "cls_correct": int(ref_row["cls_correct"]),
            "reference": str(ref_row["reference"]),
            "models": {},
        }
        for slug, model_id in LLMS:
            rec["models"][slug] = {}
            for v in VARIANT_NAMES:
                row = all_df[(all_df["model"] == model_id) & (all_df["variant"] == v) & (all_df["sample_id"] == sid)].iloc[0]
                rec["models"][slug][v] = {
                    "prediction": str(row["prediction"]),
                    "prediction_clean": str(row["prediction_clean"]),
                    "fluency": float(row["fluency"]),
                    "adequacy": float(row["adequacy"]),
                    "rouge1": round(float(row["rouge1"] * 100), 1),
                    "bleu1": round(float(row["bleu1"] * 100), 1),
                    "meteor": round(float(row["meteor"] * 100), 1),
                    "bertscore_f1": round(float(row["bertscore_f1"]), 3),
                    "exp_hit": int(row["exp_hit"]),
                    "pred_hit": int(row["pred_hit"]),
                    "refuse": int(row["refuse"]),
                    "prompt_leak": int(row["prompt_leak"]),
                    "n_tokens": int(row["n_tokens"]),
                }
        traces[str(sid)] = rec

    diag = {
        "created": now_str(),
        "git": git_info(),
        "n_all_rows": int(len(all_df)),
        "n_subject_rows": int(len(sub_df)),
        "subject_run_tags": {sc: tg for sc, tg in sorted(set(zip(sub_df["scope"], sub_df["run_tag"])))},
        "conditional_breakdown": cond_breakdown,
        "trace_samples": traces,
    }
    save_json(diag, out_dir / "diagnostics_summary.json")
    print(f"Wrote {out_dir / 'diagnostics_summary.json'}")

    # 4. Optional author predictions.zip re-evaluation anchor
    if args.author_zip:
        anchor_tmp = out_dir / "_author_zip_tmp"
        ev_sum = evaluate_author_predictions_zip(
            zip_path=args.author_zip,
            eval_dir=anchor_tmp,
            compute_bert=False,
            judge_mode="none",
        )
        (out_dir / "author_zip_anchor.md").write_text((anchor_tmp / "comparison.md").read_text(encoding="utf-8"), encoding="utf-8")
        save_json(ev_sum, out_dir / "author_zip_anchor.json")
        # Remove heavy per-sample author CSVs to keep repo compact
        for p in anchor_tmp.glob("*"):
            p.unlink()
        anchor_tmp.rmdir()
        print(f"Wrote {out_dir / 'author_zip_anchor.md'} and author_zip_anchor.json")

    # 5. Figures
    _plot_figures(t2t_root, out_dir / "figures", all_df, sub_df)
    print(f"Wrote figures under {out_dir / 'figures'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
