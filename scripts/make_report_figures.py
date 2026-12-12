#!/usr/bin/env python
"""Generate all publication-grade figures for `report/brain_to_text_report.pdf` directly from real repo results.

Produces (both vector PDF and 300-DPI PNG under `report/figures/`):
  1. fig1_architecture.{pdf,png}         End-to-end architecture diagram (main -> feat/temporal-nvol-flow)
  2. fig2_evolution_and_t2t.{pdf,png}    200-test retrieval leap & zero-shot captioning evolution vs Thought2Text
  3. fig3_qualitative_table.{pdf,png}    5-case qualitative caption comparison table with real stimulus images
  4. fig4_mechanism_temporal.{pdf,png}   Gate 1 (3x8 time x layer) heatmap + Learned Soft Temporal Gate curves
  5. fig5_gate4_causal.{pdf,png}         Gate 4 causal token masking & paired bootstrap 95% CI extended analysis
"""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
FIG_DIR = REPO / "report" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

C_NAVY = "#1B365D"
C_BLUE = "#2B6CB0"
C_TEAL = "#0D9488"
C_AMBER = "#D97706"
C_RED = "#C53030"
C_PURPLE = "#6B46C1"
C_GRAY = "#4A5568"
C_BORDER = "#CBD5E0"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def _save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] saved {FIG_DIR / stem}.{{pdf,png}}")


# ----------------------------------------------------------------------------------------------------------
# Figure 1: Overall System Architecture Diagram (main -> feat/temporal-nvol-flow)
# ----------------------------------------------------------------------------------------------------------
def make_fig1_architecture() -> None:
    fig, ax = plt.subplots(figsize=(13.8, 6.7))
    ax.set_xlim(0, 13.8)
    ax.set_ylim(0, 6.7)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#FFFFFF", ec=C_NAVY, title_color=C_NAVY, lw=1.4,
            badge=None, badge_c=C_BLUE, title_fs=8.3, body_fs=7.0):
        p = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.11",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2
        )
        ax.add_patch(p)
        top_pad = 0.25 if badge else 0.14
        ax.text(x + w / 2, y + h - top_pad, title, ha="center", va="top",
                fontsize=title_fs, fontweight="bold", color=title_color, zorder=3)
        body_center_y = y + (h - top_pad - 0.24) / 2
        ax.text(x + w / 2, body_center_y, body, ha="center", va="center",
                fontsize=body_fs, color="#1A202C", linespacing=1.28, zorder=3)
        if badge:
            bw = 0.90
            bp = FancyBboxPatch(
                (x + w - bw - 0.04, y + h - 0.16), bw, 0.22,
                boxstyle="round,pad=0.02,rounding_size=0.06",
                facecolor=badge_c, edgecolor="none", zorder=4
            )
            ax.add_patch(bp)
            ax.text(x + w - bw / 2 - 0.04, y + h - 0.05, badge, ha="center", va="center",
                    fontsize=6.2, fontweight="bold", color="white", zorder=5)

    def arrow(x1, y1, x2, y2, label=None, color=C_GRAY, lw=1.4, dy=0.16):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=5.5,head_width=3.3",
            color=color, linewidth=lw, zorder=4
        )
        ax.add_patch(arr)
        if label:
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2 + dy
            ax.text(mx, my, label, ha="center", va="center", fontsize=6.6,
                    color=color, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.90), zorder=5)

    ax.text(6.9, 6.48, "Temporal-Hierarchical NVOL-to-MLLM Architecture (feat/temporal-nvol-flow vs. main Baseline)",
            ha="center", va="center", fontsize=11.6, fontweight="bold", color=C_NAVY)

    # Top strip: main baseline context
    bg_main = FancyBboxPatch((0.15, 5.42), 13.5, 0.78, boxstyle="round,pad=0.04,rounding_size=0.10",
                             facecolor="#F7FAFC", edgecolor="#A0AEC0", linestyle="--", linewidth=1.0, zorder=1)
    ax.add_patch(bg_main)
    ax.text(0.32, 6.01, "main Baseline (NICE-EEG + Thought2Text Reproduction):", fontsize=8.1, fontweight="bold", color=C_GRAY, va="center")
    ax.text(
        0.32, 5.66,
        "Raw EEG (1,63,250)  ->  TSConv+Proj (final_768, Top-1 17.5%)  ->  LinearAdapter (k=1, EEG-finetuned)  ->  Frozen Qwen2.5-7B   [Bottleneck: cos=0.165 manifold gap & low final_768 NVOL]",
        fontsize=7.3, color="#2D3748", va="center"
    )

    # Stage background bands
    bands = [
        (0.15, 0.58, 1.85, 4.62, "#EDF2F7", "Stage 1-2\nInput & Prep"),
        (2.15, 0.58, 2.85, 4.62, "#EBF8FF", "Gate 1: Temporal-NVOL\nContrastive Alignment"),
        (5.15, 0.58, 3.30, 4.62, "#F0FFF4", "Gate 2: Manifold Bridge\n(Flow + VisualNVOLBridge)"),
        (8.60, 0.58, 2.45, 4.62, "#FAF5FF", "Gate 3: CapDec\nDual-Stream Adapter"),
        (11.20, 0.58, 2.45, 4.62, "#FFFBEB", "Frozen LLM &\nGate 4 Causal Probe"),
    ]
    for bx, by, bw, bh, bfc, blab in bands:
        bp = FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0.03,rounding_size=0.10",
                            facecolor=bfc, edgecolor=C_BORDER, linewidth=1.0, zorder=0)
        ax.add_patch(bp)
        ax.text(bx + bw / 2, by + bh - 0.10, blab, ha="center", va="top",
                fontsize=7.9, fontweight="bold", color=C_NAVY)

    # Col 1: Input
    box(0.28, 1.95, 1.59, 2.25, "THINGS-EEG2",
        "sub-01 (63 ch, 250 Hz)\nTrain: dynamic 1-4 rep\nTest: 80-rep average\nTrain-only ch z-score\nSlice 0-600 ms\nShape: (1, 1, 63, 150)",
        fc="white", ec=C_GRAY, body_fs=6.9)

    # Col 2: Gate 1
    box(2.30, 2.95, 2.55, 1.62, "Early Stream -> CLIP L10",
        "SoftTemporalGate (prior 48-220ms)\nTSConv (AdaptivePool 16) -> 640d\nProjector -> Unit Embed (1, 1024)\nSoftCLIP + learnable temp + CSLS\nTest: 53.0% Top-1 / 92.5% CSLS@5",
        fc="white", ec=C_BLUE, title_color=C_BLUE, badge="TRAIN G1", badge_c=C_BLUE, body_fs=6.8)
    box(2.30, 0.85, 2.55, 1.62, "Late Stream -> CLIP L14",
        "SoftTemporalGate (prior 200-560ms)\nTSConv (AdaptivePool 16) -> 640d\nProjector -> Unit Embed (1, 1024)\nSoftCLIP + learnable temp + CSLS\nTest: 40.5% Top-1 / 88.0% CSLS@5",
        fc="white", ec=C_TEAL, title_color=C_TEAL, badge="TRAIN G1", badge_c=C_TEAL, body_fs=6.8)

    # Col 3: Gate 2
    box(5.30, 2.95, 3.00, 1.62, "Rectified Flow (Early -> L10)",
        "4-Layer AdaLN-ResMLP (sqrt(D) scale)\n12-step Heun ODE, M=4 particles\nLoss: v-MSE + cos + Gram + ctr\nOutput: v_hat_mid (1, 1024) + unc\nTest cos: 0.269 -> 0.733",
        fc="white", ec=C_BLUE, title_color=C_BLUE, badge="TRAIN G2", badge_c=C_TEAL, body_fs=6.9)
    box(5.30, 1.42, 1.44, 1.24, "Flow (Late->L14)",
        "12-step Heun ODE\nM=4 particles\nv_hat_l14 (1,1024)\ncos: 0.214->0.801",
        fc="white", ec=C_TEAL, title_color=C_TEAL, title_fs=7.6, body_fs=6.7)
    box(6.92, 1.42, 1.38, 1.24, "VisualNVOLBridge",
        "2-Layer ResMLP\nNoisy img pairs\n1024 -> 768\nv_hat_final (1,768)",
        fc="#E6FFFA", ec=C_TEAL, title_color=C_TEAL, badge="IMG ONLY", badge_c=C_AMBER, title_fs=7.4, body_fs=6.6)
    ax.text(6.80, 0.96, "Two-Stage NVOL Bridge avoids direct low-visibility\nEEG -> final_768 decoding (Cap2Img@5 +7.5 pts)",
            ha="center", va="center", fontsize=6.8, color="#234E52", style="italic")

    # Col 4: Gate 3
    box(8.75, 2.02, 2.15, 2.45, "DualStreamAdapter",
        "Mid Linear: 1024 -> 8 x 3584\nHigh Linear: 768 -> 8 x 3584\nTotal: 16 soft tokens (51.4M)\n\nTrained ONLY on CLIP images:\n- Asymmetric CapDec noise\n  (mid 0.25-1.15, high 0.35-1.45)\n- Stream Dropout (0.25 / 0.15)\nZero EEG fine-tuning!",
        fc="white", ec=C_PURPLE, title_color=C_PURPLE, badge="FROZEN", badge_c=C_PURPLE, body_fs=6.7)
    box(8.75, 0.80, 2.15, 0.96, "Fixed Chat Prompt",
        "24 pre + [16 soft] + 12 post\n= 52 context tokens\ninputs_embeds: (1, 52, 3584)",
        fc="#FAF5FF", ec="#B794F4", title_color=C_PURPLE, title_fs=7.9, body_fs=6.8)

    # Col 5: Frozen LLM & Gate 4
    box(11.35, 2.68, 2.15, 1.80, "Qwen2.5-7B-Instruct",
        "7B parameters (bfloat16)\nAll weights frozen (0 grad)\nGreedy decoding (<=24 tok)\nOutput: short visual caption\nROUGE-1 29.1 | CLIP 0.28\nCap2Img@5 18.5% (7.4x chance)",
        fc="white", ec=C_AMBER, title_color="#975A16", badge="FROZEN", badge_c=C_GRAY, body_fs=6.8)
    box(11.35, 0.80, 2.15, 1.56, "Gate 4 Causal Masking",
        "Replace Mid or High stream\nwith training mean vector:\n- full vs mask_early_mid\n- full vs mask_late_high\n- mask_both_mean control\n10,000x Paired Bootstrap CI",
        fc="#FFFBEB", ec="#D69E2E", title_color="#975A16", title_fs=7.9, body_fs=6.7)

    # Arrows
    arrow(1.87, 3.35, 2.30, 3.72, color=C_BLUE)
    arrow(1.87, 2.70, 2.30, 1.66, color=C_TEAL)
    arrow(4.85, 3.72, 5.30, 3.72, label="z_early", color=C_BLUE, dy=0.17)
    arrow(4.85, 1.98, 5.30, 2.02, label="z_late", color=C_TEAL, dy=0.18)
    arrow(6.74, 2.02, 6.92, 2.02, color=C_TEAL)
    arrow(8.30, 3.72, 8.75, 3.45, label="1024d", color=C_BLUE, dy=0.19)
    arrow(8.30, 2.02, 8.75, 2.55, label="768d", color=C_TEAL, dy=-0.19)
    arrow(9.82, 1.76, 9.82, 2.02, color=C_PURPLE)
    arrow(10.90, 3.35, 11.35, 3.45, label="16x3584", color=C_PURPLE, dy=0.19)
    arrow(12.42, 2.68, 12.42, 2.36, color=C_AMBER)

    ax.text(0.20, 0.22,
            "Stage freezing protocol:  Gate 1 EEG encoders trained with SoftCLIP -> frozen for Gate 2 Flow Matching -> frozen for Gate 3.  "
            "Gate 3 DualStreamAdapter trained strictly on noisy CLIP images -> permanently frozen (zero EEG fine-tuning) -> evaluated once on 200 unseen test concepts.",
            fontsize=7.3, color=C_GRAY)

    _save(fig, "fig1_architecture")


# ----------------------------------------------------------------------------------------------------------
# Figure 2: 200-Test Retrieval Leap & Captioning Evolution vs Thought2Text
# ----------------------------------------------------------------------------------------------------------
def make_fig2_evolution() -> None:
    ret_df = pd.read_csv(REPO / "results/exp_nvol/sub-01/nvol_v3_method4/test_eval/test_retrieval.csv")
    test_sum = json.loads((REPO / "results/exp_nvol/sub-01/nvol_v3_method4/test_eval/summary.json").read_text())
    s5_cmp = json.loads((REPO / "results/stage5/sub-01/v2_40ep/comparison.json").read_text())
    s8_v1 = json.loads((REPO / "results/stage8/sub-01/v1_qwen25_7b/summary.json").read_text())
    s8_v2 = json.loads((REPO / "results/stage8/sub-01/v2_imgpre_qwen25_7b/summary.json").read_text())

    def _ret_row(stage, pair, method):
        return ret_df[(ret_df["stage"] == stage) & (ret_df["pair"] == pair) & (ret_df["method"] == method)].iloc[0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.7), gridspec_kw={"width_ratios": [1.0, 1.32]})

    # Panel A: 200-way Retrieval
    labels_a = [
        "main: Route B\n(MSE->final)",
        "main: Route A\n(NICE->final)",
        "feat: full\n->final_768",
        "feat: late\n->CLIP L14",
        "feat: early\n->CLIP L10",
    ]
    top1_a = [
        100 * s5_cmp["summaries"]["mse_seed2023_lr2.0e-4"]["metrics"]["top1"],
        100 * s5_cmp["summaries"]["contrastive_seed2023_lr2.0e-4"]["metrics"]["top1"],
        100 * _ret_row("gate1_raw", "full__final_768", "raw")["top1"],
        100 * _ret_row("gate1_raw", "late__l14", "raw")["top1"],
        100 * _ret_row("gate1_raw", "early__l10", "raw")["top1"],
    ]
    top5_a = [
        100 * s5_cmp["summaries"]["mse_seed2023_lr2.0e-4"]["metrics"]["top5"],
        100 * s5_cmp["summaries"]["contrastive_seed2023_lr2.0e-4"]["metrics"]["top5"],
        100 * _ret_row("gate1_raw", "full__final_768", "raw")["top5"],
        100 * _ret_row("gate1_raw", "late__l14", "raw")["top5"],
        100 * _ret_row("gate1_raw", "early__l10", "raw")["top5"],
    ]
    csls5_a = [
        np.nan, np.nan,
        100 * _ret_row("gate1_raw", "full__final_768", "raw")["csls_top5"],
        100 * _ret_row("gate1_raw", "late__l14", "raw")["csls_top5"],
        100 * _ret_row("gate1_raw", "early__l10", "raw")["csls_top5"],
    ]

    x = np.arange(len(labels_a))
    w = 0.26
    b1 = ax1.bar(x - w, top1_a, w, color=C_NAVY)
    b2 = ax1.bar(x, top5_a, w, color=C_BLUE)
    b3 = ax1.bar(x + w, np.nan_to_num(csls5_a, nan=0.0), w, color=C_TEAL)
    for idx_i, v in enumerate(csls5_a):
        if np.isnan(v):
            b3[idx_i].set_alpha(0.0)

    for bars, vals in ((b1, top1_a), (b2, top5_a), (b3, csls5_a)):
        for bar, v in zip(bars, vals):
            if np.isfinite(v):
                ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.3, f"{v:.1f}%",
                         ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#1A202C")

    ax1.axhline(2.5, color=C_RED, linestyle=":", linewidth=1.1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_a, fontsize=7.8)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("200-Way Retrieval Accuracy (%)")
    ax1.set_title("(a) 200-Way Unseen-Concept Retrieval (80-rep Test EEG)")

    handles_a = [
        mpatches.Patch(color=C_NAVY, label="Top-1 (Raw)"),
        mpatches.Patch(color=C_BLUE, label="Top-5 (Raw)"),
        mpatches.Patch(color=C_TEAL, label="Top-5 (CSLS)"),
        plt.Line2D([0], [0], color=C_RED, linestyle=":", lw=1.1, label="Chance Top-5 (2.5%)"),
    ]
    ax1.legend(handles=handles_a, loc="upper left", frameon=True, facecolor="white", framealpha=0.95)
    ax1.annotate("3.03x Top-1 vs main\n(NVOL Peak L10)", xy=(4 - w, 57.5), xytext=(1.38, 72.5),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.3, connectionstyle="arc3,rad=-0.12"),
                 fontsize=7.6, fontweight="bold", color=C_RED,
                 bbox=dict(boxstyle="round,pad=0.24", fc="#FFF5F5", ec=C_RED, lw=0.8))

    # Panel B: Captioning Evolution
    sm = test_sum["summary"]
    s8_v1_sm = s8_v1["metrics"]
    s8_v2_sm = s8_v2["metrics"]

    systems_b = [
        ("main v1\n(EEG k=1)", 100 * s8_v1_sm["contrastive:real"]["rouge1"]["mean"], s8_v1_sm["contrastive:real"]["clipscore"]["mean"], np.nan),
        ("main v2\n(imgpre)", 100 * s8_v2_sm["contrastive:real"]["rouge1"]["mean"], s8_v2_sm["contrastive:real"]["clipscore"]["mean"], np.nan),
        ("feat v3\nG3-6 shuf", 100 * sm["G3-6_shuffled_control"]["rouge1"]["mean"], sm["G3-6_shuffled_control"]["clipscore"]["mean"], 100 * sm["G3-6_shuffled_control"]["cap2img_top5_hit"]["mean"]),
        ("feat v3\nG3-1 final", 100 * sm["G3-1_single_final"]["rouge1"]["mean"], sm["G3-1_single_final"]["clipscore"]["mean"], 100 * sm["G3-1_single_final"]["cap2img_top5_hit"]["mean"]),
        ("feat v3\nG3-1 NVOL", 100 * sm["G3-1_final_via_nvol_dual"]["rouge1"]["mean"], sm["G3-1_final_via_nvol_dual"]["clipscore"]["mean"], 100 * sm["G3-1_final_via_nvol_dual"]["cap2img_top5_hit"]["mean"]),
        ("feat v3\nG3-4 Dual", 100 * sm["G3-4_disentangled_dual"]["rouge1"]["mean"], sm["G3-4_disentangled_dual"]["clipscore"]["mean"], 100 * sm["G3-4_disentangled_dual"]["cap2img_top5_hit"]["mean"]),
        ("feat v3\nG3-2 Mid", 100 * sm["G3-2_single_mid"]["rouge1"]["mean"], sm["G3-2_single_mid"]["clipscore"]["mean"], 100 * sm["G3-2_single_mid"]["cap2img_top5_hit"]["mean"]),
        ("feat v3\nG3-0 Img*", 100 * sm["G3-0_upper_image"]["rouge1"]["mean"], sm["G3-0_upper_image"]["clipscore"]["mean"], 100 * sm["G3-0_upper_image"]["cap2img_top5_hit"]["mean"]),
    ]

    xb = np.arange(len(systems_b))
    r1_vals = [r[1] for r in systems_b]
    cs_vals = [r[2] * 100.0 for r in systems_b]
    c2i_vals = [r[3] for r in systems_b]

    wb = 0.27
    bars_r1 = ax2.bar(xb - wb, r1_vals, wb, color=C_BLUE)
    bars_cs = ax2.bar(xb, cs_vals, wb, color=C_AMBER)
    bars_ci = ax2.bar(xb + wb, np.nan_to_num(c2i_vals, nan=0.0), wb, color=C_TEAL)
    for i_b, v in enumerate(c2i_vals):
        if np.isnan(v):
            bars_ci[i_b].set_alpha(0.0)

    for bar, v in zip(bars_r1, r1_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2 - 0.03, v + 1.4, f"{v:.1f}", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=C_NAVY)
    for bar, v in zip(bars_cs, cs_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2 + 0.03, v + 3.6 if v < 35 else v + 1.4, f"{v/100:.2f}", ha="center", va="bottom", fontsize=6.1, color="#975A16")
    for bar, v in zip(bars_ci, c2i_vals):
        if np.isfinite(v):
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color="#1D4044")

    ax2.axhline(26.7, color=C_PURPLE, linestyle="--", linewidth=1.1)
    ax2.axhline(30.6, color=C_RED, linestyle="-.", linewidth=1.1)

    handles_b = [
        mpatches.Patch(color=C_BLUE, label="ROUGE-1 (x100)"),
        mpatches.Patch(color=C_AMBER, label="CLIPScore (x100, ref-free)"),
        mpatches.Patch(color=C_TEAL, label="Cap2Img@5 (%, ref-free)"),
        plt.Line2D([0], [0], color=C_PURPLE, linestyle="--", lw=1.1, label="T2T ONLY_EEG ROUGE-1 (26.7, 40 seen)"),
        plt.Line2D([0], [0], color=C_RED, linestyle="-.", lw=1.1, label="T2T ALL ROUGE-1 (30.6, +obj label)"),
    ]
    ax2.set_xticks(xb)
    ax2.set_xticklabels([r[0] for r in systems_b], fontsize=7.4)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Score (ROUGE-1 / CLIPScore x100 / Cap2Img@5 %)")
    ax2.set_title("(b) 200-Test Zero-Shot Captioning Evolution (main -> feat v3)")
    ax2.legend(handles=handles_b, loc="upper left", ncol=2, fontsize=6.9, frameon=True, facecolor="white", framealpha=0.95)

    fig.tight_layout()
    _save(fig, "fig2_evolution_and_t2t")


# ----------------------------------------------------------------------------------------------------------
# Figure 3: Qualitative Caption Comparison Table (5 Test Cases with Real Stimulus Images)
# ----------------------------------------------------------------------------------------------------------
def make_fig3_qualitative() -> None:
    qm = json.loads((REPO / "results/exp_nvol/sub-01/nvol_v3_method4/report_assets/qual_manifest.json").read_text())
    entries = {e["cond_idx"]: e for e in qm["entries"] if e["split"] == "test"}

    cases = [
        (112, "Success", "#DEF7EC", "#03543F",
         "Exact object & scene match ('meatloaf on a plate'), matching image upper bound; Gate 1 Rank 1/200."),
        (21, "Success", "#DEF7EC", "#03543F",
         "Recovers exact concept ('bread') & food context, while single-stream G3-1 drifts to 'brownies'."),
        (35, "Partial", "#FEF3C7", "#92400E",
         "Exact scene ('lies on a wooden surface') & morphological neighbor ('keychain' vs 'chain'); fine metal detail lost."),
        (197, "Partial", "#FEF3C7", "#92400E",
         "Captures vehicle + glass ('car door with a window'), beating image upper CLIPScore (0.61 vs 0.57), misses 'windshield'."),
        (71, "Failure", "#FDE8E8", "#9B1C1C",
         "Image upper bound gets 5/5 exact match, whereas EEG drifts to another animal ('vulture') -> EEG semantic bottleneck."),
    ]

    fig = plt.figure(figsize=(13.4, 9.4))
    gs = fig.add_gridspec(len(cases) + 1, 5, height_ratios=[0.42] + [1.0] * len(cases),
                          width_ratios=[1.20, 1.55, 1.70, 2.25, 2.20], wspace=0.06, hspace=0.14)

    headers = [
        "Stimulus Image\n(Unseen Test)",
        "Reference Caption\n& Outcome",
        "Image-Feature Ceiling\n(G3-0_upper_image)",
        "EEG-Decoded Caption\n(G3-4 Dual vs G3-1 Final)",
        "Diagnostic Error Analysis",
    ]
    for c_i, htext in enumerate(headers):
        ax = fig.add_subplot(gs[0, c_i])
        ax.set_facecolor(C_NAVY)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.text(0.5, 0.5, htext, ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")

    assets_dir = REPO / "results/exp_nvol/sub-01/nvol_v3_method4/report_assets"
    for r_i, (cid, status, bg_c, fg_c, analysis) in enumerate(cases, start=1):
        e = entries[cid]
        im = Image.open(assets_dir / e["image_file"]).convert("RGB")

        ax0 = fig.add_subplot(gs[r_i, 0])
        ax0.imshow(im)
        ax0.set_xticks([]); ax0.set_yticks([])
        ax0.set_xlabel(f"#{cid}  {e['concept']}", fontsize=8.2, fontweight="bold", color=C_NAVY, labelpad=3)
        for sp in ax0.spines.values():
            sp.set_edgecolor(C_BORDER)
            sp.set_linewidth(1.0)

        def text_cell(col_idx, content, fc="#FFFFFF", badge=None, b_fc=bg_c, b_fg=fg_c):
            ax = fig.add_subplot(gs[r_i, col_idx])
            ax.set_facecolor(fc)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor(C_BORDER)
                sp.set_linewidth(0.8)
            if badge:
                ax.text(0.05, 0.90, badge, transform=ax.transAxes, ha="left", va="top",
                        fontsize=7.5, fontweight="bold", color=b_fg,
                        bbox=dict(boxstyle="round,pad=0.22", fc=b_fc, ec="none"))
                ax.text(0.05, 0.68, content, transform=ax.transAxes, ha="left", va="top",
                        fontsize=7.8, color="#1A202C", linespacing=1.30)
            else:
                ax.text(0.05, 0.92, content, transform=ax.transAxes, ha="left", va="top",
                        fontsize=7.7, color="#1A202C", linespacing=1.28)

        ref_wrap = "\n".join(textwrap.wrap(f'"{e["reference"]}"', width=25))
        text_cell(1, ref_wrap, fc="#F8FAFC", badge=status.upper())

        c_img = e["captions"]["G3-0_upper_image"]
        a_img = e["adequacy"]["G3-0_upper_image"]
        cs_img = e["clipscore"]["G3-0_upper_image"]
        img_txt = "\n".join(textwrap.wrap(f'"{c_img}"', width=27)) + f"\n\nAdequacy: {a_img:.0f}/5 | CLIP: {cs_img:.2f}"
        text_cell(2, img_txt, fc="#FFFFFF")

        c_g4 = e["captions"]["G3-4_disentangled_dual"]
        a_g4 = e["adequacy"]["G3-4_disentangled_dual"]
        cs_g4 = e["clipscore"]["G3-4_disentangled_dual"]
        c_g1 = e["captions"]["G3-1_single_final"]
        eeg_txt = (
            "G3-4 (Ours): " + "\n".join(textwrap.wrap(f'"{c_g4}"', width=30))
            + f"\n[Adeq: {a_g4:.0f}/5 | CLIP: {cs_g4:.2f}]\n\n"
            + "\n".join(textwrap.wrap(f'G3-1 (Final): "{c_g1}"', width=32))
        )
        text_cell(3, eeg_txt, fc="#F0F9FF" if status == "Success" else "#FFFFFF")

        ana_wrap = "\n".join(textwrap.wrap(analysis, width=34))
        text_cell(4, ana_wrap, fc="#FAFAFA")

    fig.suptitle("Qualitative Test-Set Caption Comparison (nvol_v3_method4, 200 Unseen Concepts, Zero EEG Adapter Fine-Tuning)",
                 fontsize=11.0, fontweight="bold", color=C_NAVY, y=0.982)
    _save(fig, "fig3_qualitative_table")


# ----------------------------------------------------------------------------------------------------------
# Figure 4: Core Mechanism Figure — Gate 1 (3x8) Heatmap + Learned Soft Temporal Gate Curves
# ----------------------------------------------------------------------------------------------------------
def make_fig4_mechanism() -> None:
    m1 = pd.read_csv(REPO / "results/exp_nvol/sub-01/nvol_v1/gate1/matrix.csv")
    g2_early_l10 = json.loads((REPO / "results/exp_nvol/sub-01/nvol_v2_soft_nvol/gate1/early__l10/summary.json").read_text())
    g2_late_l14 = json.loads((REPO / "results/exp_nvol/sub-01/nvol_v2_soft_nvol/gate1/late__l14/summary.json").read_text())
    g2_early_fin = json.loads((REPO / "results/exp_nvol/sub-01/nvol_v2_soft_nvol/gate1/early__final_768/summary.json").read_text())
    g2_full_l10 = json.loads((REPO / "results/exp_nvol/sub-01/nvol_v2_soft_nvol/gate1/full__l10/summary.json").read_text())
    g2_full_l14 = json.loads((REPO / "results/exp_nvol/sub-01/nvol_v2_soft_nvol/gate1/full__l14/summary.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), gridspec_kw={"width_ratios": [1.18, 1.0]})

    win_order = ["early", "late", "full"]
    win_labels = ["Early\n(48-220 ms)", "Late\n(200-560 ms)", "Full\n(0-600 ms)"]
    tgt_order = ["l4", "l8", "l10", "l12", "l14", "l18", "final_768", "clip_text"]
    tgt_labels = ["L4", "L8", "L10\n(Peak)", "L12", "L14", "L18", "final\n768", "CLIP\ntext"]

    mat_top5 = np.zeros((3, 8))
    mat_csls = np.zeros((3, 8))
    for i, w in enumerate(win_order):
        for j, t in enumerate(tgt_order):
            row = m1[(m1["window"] == w) & (m1["target"] == t)].iloc[0]
            mat_top5[i, j] = 100.0 * float(row["val_top5"])
            mat_csls[i, j] = 100.0 * float(row["val_csls_top5"])

    im = ax1.imshow(mat_top5, cmap="YlGnBu", aspect="auto", vmin=4.0, vmax=44.0)
    ax1.set_xticks(np.arange(len(tgt_order)))
    ax1.set_xticklabels(tgt_labels, fontsize=8.3)
    ax1.set_yticks(np.arange(len(win_order)))
    ax1.set_yticklabels(win_labels, fontsize=8.5, fontweight="bold")
    for i in range(3):
        for j in range(8):
            val, cval = mat_top5[i, j], mat_csls[i, j]
            txt_c = "white" if val > 27.0 else "#1A202C"
            ax1.text(j, i, f"{val:.1f}%\n({cval:.1f})", ha="center", va="center",
                     fontsize=7.3, fontweight="bold" if (j == 2 or j == 6) else "normal", color=txt_c)

    ax1.add_patch(mpatches.Rectangle((1.5, -0.5), 1.0, 3.0, fill=False, edgecolor=C_RED, linewidth=2.0))
    cbar = fig.colorbar(im, ax=ax1, fraction=0.042, pad=0.03)
    cbar.set_label("740-Way Unseen Val Top-5 (%)", fontsize=8.2)
    ax1.set_title("(a) Gate 1 Time x CLIP Layer Retrieval Heatmap (Raw% / CSLS%)")
    ax1.set_xlabel("CLIP ViT-L/14 Target Layer (NVOL Peak at L10: +21.9 pts vs final_768)")

    # Panel B: Learned Soft Temporal Gate curves
    t_ms = np.arange(150) * 4.0
    w_early_l10 = np.array(g2_early_l10["gate_weights"])
    w_late_l14 = np.array(g2_late_l14["gate_weights"])
    w_early_fin = np.array(g2_early_fin["gate_weights"])

    ax2.axvspan(48, 220, color=C_BLUE, alpha=0.09, label="Early prior (48-220 ms)")
    ax2.axvspan(200, 560, color=C_TEAL, alpha=0.09, label="Late prior (200-560 ms)")
    ax2.plot(t_ms, w_early_l10, color=C_BLUE, lw=2.2, label="Learned g(t): Early -> L10")
    ax2.plot(t_ms, w_late_l14, color=C_TEAL, lw=2.2, label="Learned g(t): Late -> L14")
    ax2.plot(t_ms, w_early_fin, color=C_AMBER, lw=1.4, linestyle="--", label="Learned g(t): Early -> final_768")

    for x_erp, lab in ((100, "P1"), (170, "N1/N170"), (400, "N400")):
        ax2.axvline(x_erp, color="#A0AEC0", linestyle=":", lw=0.9)
        ax2.text(x_erp + 4, 0.99, lab, fontsize=7.2, color=C_GRAY, va="top")

    ax2.set_xlim(0, 600)
    ax2.set_ylim(0.18, 1.03)
    ax2.set_xlabel("Time Post-Stimulus Onset (ms, 250 Hz)")
    ax2.set_ylabel("Learned Gate Amplitude g(t)")
    ax2.set_title("(b) Learned Soft Temporal Gate vs. Hard-Crop Recovery")
    ax2.legend(loc="lower right", fontsize=7.1, frameon=True, facecolor="white", framealpha=0.96)

    # Cleanly positioned inset in open whitespace (y=0.45..0.82)
    ins = ax2.inset_axes([0.50, 0.39, 0.46, 0.34])
    hard_e10 = float(m1[(m1["window"] == "early") & (m1["target"] == "l10")]["val_top5"].iloc[0]) * 100
    full_10 = float(g2_full_l10["val_top5"]) * 100
    soft_e10 = float(g2_early_l10["val_top5"]) * 100
    hard_l14 = float(m1[(m1["window"] == "late") & (m1["target"] == "l14")]["val_top5"].iloc[0]) * 100
    full_14 = float(g2_full_l14["val_top5"]) * 100
    soft_l14 = float(g2_late_l14["val_top5"]) * 100

    ix = np.array([0, 1])
    iw = 0.24
    ins.bar(ix - iw, [hard_e10, hard_l14], iw, color="#A0AEC0", label="Hard")
    ins.bar(ix, [full_10, full_14], iw, color=C_AMBER, label="Full")
    ins.bar(ix + iw, [soft_e10, soft_l14], iw, color=C_BLUE, label="Soft")
    for xp, vp in zip(ix + iw, [soft_e10, soft_l14]):
        ins.text(xp, vp + 1.2, f"{vp:.1f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C_NAVY)
    ins.set_xticks(ix)
    ins.set_xticklabels(["Early->L10", "Late->L14"], fontsize=6.8)
    ins.set_ylim(0, 56)
    ins.set_ylabel("Val Top-5%", fontsize=6.7)
    ins.set_title("Hard vs Full vs Soft", fontsize=7.1, fontweight="bold", pad=3)
    ins.legend(loc="upper center", fontsize=5.9, ncol=3, handlelength=0.9, columnspacing=0.5, frameon=False)
    ins.set_facecolor("#FFFFFF")
    for sp in ("top", "right", "left", "bottom"):
        ins.spines[sp].set_visible(True)
        ins.spines[sp].set_edgecolor(C_BORDER)

    fig.tight_layout()
    _save(fig, "fig4_mechanism_temporal")


# ----------------------------------------------------------------------------------------------------------
# Figure 5: Gate 4 Extended Causal Masking & Bootstrap Uncertainty Analysis
# ----------------------------------------------------------------------------------------------------------
def make_fig5_gate4() -> None:
    val_g4 = json.loads((REPO / "results/exp_nvol/sub-01/nvol_v3_method4/gate4/summary.json").read_text())
    tst_g4 = json.loads((REPO / "results/exp_nvol/sub-01/nvol_v3_method4/test_eval/gate4/summary.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.6))

    # Panel A: Val (N=740) Causal Effects with 95% Bootstrap CI
    v_pb = val_g4["paired_bootstrap"]
    metrics_a = [
        ("Visual Attr F1\n(x100)", "visual_attr_f1", 100.0),
        ("Rel/Scene F1\n(x100)", "relation_scene_f1", 100.0),
        ("CLIPScore\n(x100)", "clipscore", 100.0),
        ("Cap2Img@5\n(pts)", "cap2img_top5_hit", 100.0),
    ]
    xa = np.arange(len(metrics_a))
    w = 0.34
    for offset, key, lab, col in (
        (-w / 2, "full_minus_mask_early_mid", "Full - mask_early_mid (Early L10 effect)", C_BLUE),
        (w / 2, "full_minus_mask_late_high", "Full - mask_late_high (Late High effect)", C_TEAL),
    ):
        means, err_lo, err_hi, sigs = [], [], [], []
        for _, mkey, mult in metrics_a:
            d = v_pb[key][mkey]
            m = d["mean"] * mult
            lo, hi = d["ci95"][0] * mult, d["ci95"][1] * mult
            means.append(m)
            err_lo.append(max(0.0, m - lo))
            err_hi.append(max(0.0, hi - m))
            sigs.append(lo > 0 or hi < 0)
        ax1.bar(xa + offset, means, w, color=col, alpha=0.88, label=lab)
        ax1.errorbar(xa + offset, means, yerr=[err_lo, err_hi], fmt="none", ecolor="#1A202C", elinewidth=1.1, capsize=3)
        for xp, mv, eh, is_sig in zip(xa + offset, means, err_hi, sigs):
            if is_sig:
                ax1.text(xp, mv + eh + 0.16, "*", ha="center", va="bottom", fontsize=12, fontweight="bold", color=C_RED)

    ax1.axhline(0.0, color=C_GRAY, lw=1.0)
    ax1.set_xticks(xa)
    ax1.set_xticklabels([m[0] for m in metrics_a], fontsize=8.3)
    ax1.set_ylim(-3.0, 5.6)
    ax1.set_ylabel("Paired Effect Size (+ = Full Better, 95% CI)")
    ax1.set_title("(a) Gate 4 Causal Ablation on Val (N=740, * = 95% CI excl. 0)")
    ax1.legend(loc="upper center", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.95)

    # Panel B: Test (N=200) Cap2Img@5 vs Test NLL
    t_ext = tst_g4["extended_stats"]
    modes_b = ["full", "mask_early_mid", "mask_late_high", "mask_both_mean"]
    mlabs_b = ["Full\n(Dual)", "Mask\nEarly-Mid", "Mask\nLate-High", "Mask Both\n(Mean)"]
    xb = np.arange(len(modes_b))

    c2i_m = [100 * t_ext[m]["cap2img_top5_hit"]["mean"] for m in modes_b]
    c2i_lo = [c2i_m[i] - 100 * t_ext[m]["cap2img_top5_hit"]["ci95"][0] for i, m in enumerate(modes_b)]
    c2i_hi = [100 * t_ext[m]["cap2img_top5_hit"]["ci95"][1] - c2i_m[i] for i, m in enumerate(modes_b)]
    nll_m = [t_ext[m]["nll"]["mean"] for m in modes_b]
    dist_n = [t_ext[m]["n_distinct"] for m in modes_b]

    ax2.bar(xb, c2i_m, 0.48, color=[C_NAVY, C_BLUE, C_TEAL, "#A0AEC0"], alpha=0.90, label="Cap2Img@5 (%)")
    ax2.errorbar(xb, c2i_m, yerr=[c2i_lo, c2i_hi], fmt="none", ecolor="#1A202C", elinewidth=1.2, capsize=3.5)
    for i, (bv, dn) in enumerate(zip(c2i_m, dist_n)):
        ax2.text(i, bv + c2i_hi[i] + 0.9, f"{bv:.1f}%\n(dist={dn})", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=C_NAVY)

    ax2.set_xticks(xb)
    ax2.set_xticklabels(mlabs_b, fontsize=8.3)
    ax2.set_ylim(0, 32)
    ax2.set_ylabel("Semantic Image Retrieval Cap2Img@5 (%)", color=C_NAVY)

    ax2r = ax2.twinx()
    ax2r.spines["right"].set_visible(True)
    ax2r.plot(xb, nll_m, color=C_RED, marker="o", lw=2.1, markersize=6, label="Test NLL (lower = generic)")
    nll_offsets = [(0.14, 0.10), (0.06, 0.14), (0.08, -0.18), (0.00, 0.14)]
    for i, (nv, (dx, dy)) in enumerate(zip(nll_m, nll_offsets)):
        ax2r.text(i + dx, nv + dy, f"NLL {nv:.2f}", ha="center", va="center", fontsize=7.2,
                  color=C_RED, fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85))
    ax2r.set_ylim(1.4, 3.8)
    ax2r.set_ylabel("Test NLL per Token", color=C_RED)
    ax2.set_title("(b) Gate 4 on Test (N=200): Cap2Img@5 vs. NLL Collapse Paradox")

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=7.3, frameon=True, facecolor="white")

    fig.tight_layout()
    _save(fig, "fig5_gate4_causal")


if __name__ == "__main__":
    make_fig1_architecture()
    make_fig2_evolution()
    make_fig3_qualitative()
    make_fig4_mechanism()
    make_fig5_gate4()
    print("[all figures complete]")
