"""Gate 4 Extended Causal Intervention Analysis & Uncertainty Estimation.

Computes per-sample causal intervention effects, lexical visual-attribute vs. semantic/relation
breakdowns, optional CLIPScore / Cap2Img retrieval metrics, and paired bootstrap 95% CIs + p-values
for Gate 4 (`full`, `mask_early_mid`, `mask_late_high`, and optional `mask_both_mean`).

Works on both:
  - 740-sample unseen-concept validation `gate4/causal_captions.csv`
  - 200-sample independent test `test_eval/gate4/causal_captions.csv`
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .caption_utils import mentions_concept, unigram_f1
from .utils import now_str, save_json

# Curated visual-attribute lexicon (color, material, shape/texture, size, quantity)
VISUAL_ATTR_WORDS = {
    # colors
    "red", "blue", "green", "yellow", "orange", "purple", "pink", "brown", "black", "white",
    "gray", "grey", "silver", "gold", "golden", "beige", "tan", "cream", "teal", "turquoise",
    "maroon", "navy", "violet", "lavender", "pastel", "colorful", "bright", "dark", "light",
    "pale", "clear", "transparent", "shiny", "glossy", "matte",
    # materials / textures
    "wooden", "wood", "metal", "metallic", "steel", "iron", "brass", "copper", "chrome",
    "aluminum", "plastic", "glass", "ceramic", "porcelain", "clay", "stone", "marble", "concrete",
    "brick", "leather", "fabric", "cloth", "cotton", "wool", "silk", "velvet", "denim", "knit",
    "knitted", "woven", "wicker", "rattan", "straw", "paper", "cardboard", "rubber", "foam",
    "fur", "furry", "fluffy", "plush", "soft", "rough", "smooth", "striped", "spotted", "floral",
    "plaid", "checkered", "patterned", "textured", "rusty", "rustic", "vintage", "antique",
    # shapes / sizes / counts
    "round", "circular", "square", "rectangular", "oval", "flat", "curved", "pointed", "sharp",
    "long", "short", "tall", "wide", "narrow", "thin", "thick", "small", "tiny", "little",
    "miniature", "large", "big", "huge", "giant", "tall", "single", "one", "two", "three",
    "four", "five", "six", "pair", "couple", "several", "many", "multiple", "few", "stack",
    "pile", "bunch", "row", "group",
}

# Curated semantic scene / spatial-relation / action lexicon
RELATION_SCENE_WORDS = {
    # spatial relations
    "on", "in", "inside", "under", "underneath", "beneath", "above", "over", "beside", "near",
    "next", "behind", "front", "between", "against", "around", "across", "along", "through",
    "atop", "upon", "into", "onto",
    # actions / states
    "sitting", "sits", "standing", "stands", "resting", "rests", "lying", "lies", "hanging",
    "hangs", "holding", "holds", "held", "wearing", "wears", "playing", "eating", "drinking",
    "riding", "driving", "flying", "swimming", "walking", "running", "grazing", "sleeping",
    "parked", "docked", "floating", "leaning", "mounted", "attached", "stacked", "arranged",
    "scattered", "filled", "open", "closed", "lit", "burning", "pouring", "cutting", "cooking",
    # scene / context nouns
    "table", "counter", "countertop", "desk", "floor", "ground", "wall", "shelf", "surface",
    "grass", "field", "meadow", "road", "street", "sidewalk", "beach", "sand", "water", "lake",
    "ocean", "river", "sky", "tree", "trees", "forest", "garden", "park", "yard", "room",
    "kitchen", "bathroom", "bedroom", "office", "store", "shop", "garage", "plate", "bowl",
    "basket", "box", "tray", "stand", "bed", "chair", "bench", "couch", "sofa", "hand", "hands",
    "person", "man", "woman", "child", "boy", "girl", "people",
}

_TOKEN_RE = re.compile(r"[a-z]+")


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(str(text).lower())


def _set_f1(pred_set: set[str], ref_set: set[str]) -> float:
    if not ref_set:
        return float("nan")
    if not pred_set:
        return 0.0
    inter = len(pred_set & ref_set)
    if inter == 0:
        return 0.0
    p = inter / len(pred_set)
    r = inter / len(ref_set)
    return 2.0 * p * r / (p + r)


def _jaccard(a: set[str], b: set[str]) -> float:
    union = a | b
    return float(len(a & b) / len(union)) if union else 1.0


def paired_bootstrap_ci(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 10000,
    seed: int = 2023,
) -> dict:
    """Paired mean difference (a - b) with 95% percentile bootstrap CI and two-sided p-value."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    d = a - b
    ok = np.isfinite(d)
    if not ok.any():
        return {"mean": float("nan"), "ci95": [float("nan"), float("nan")], "p_two_sided": float("nan"), "n": 0}
    d_ok = d[ok]
    n = len(d_ok)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot = d_ok[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    # Two-sided bootstrap p-value against H0: mean(d) == 0
    p_pos = float(np.mean(boot <= 0.0))
    p_neg = float(np.mean(boot >= 0.0))
    p_val = min(1.0, 2.0 * min(p_pos, p_neg))
    return {
        "mean": float(d_ok.mean()),
        "ci95": [float(lo), float(hi)],
        "p_two_sided": float(p_val),
        "n": int(n),
    }


def _bootstrap_mean_ci(vals: np.ndarray, n_boot: int = 10000, seed: int = 2023) -> dict:
    v = np.asarray(vals, dtype=np.float64)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return {"mean": float("nan"), "ci95": [float("nan"), float("nan")], "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(int(n_boot), len(v)))
    boot = v[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"mean": float(v.mean()), "ci95": [float(lo), float(hi)], "n": int(len(v))}


def _compute_clip_for_modes(
    df: pd.DataFrame,
    modes: list[str],
    image_features: np.ndarray,
    model_name: str = "openai/clip-vit-large-patch14",
    batch_size: int = 64,
    csls_k: int = 10,
    clip_weight: float = 2.5,
) -> dict[str, dict[str, np.ndarray]]:
    """Compute per-sample CLIP cosine, CLIPScore (w*max(cos,0)), and Cap2Img Top-5 / RR for each mode."""
    import torch
    import torch.nn.functional as F

    from .dual_caption import _encode_captions_clip, score_captions_clip_from_embeddings
    from .hf_utils import pick_device

    dev = pick_device("auto")
    caps_by_mode = {m: df[f"gen_{m}"].astype(str).tolist() for m in modes}
    text_embs = _encode_captions_clip(caps_by_mode, model_name=model_name, dev=dev, batch_size=batch_size)
    if text_embs is None:
        return {}
    img_t = F.normalize(torch.from_numpy(np.ascontiguousarray(image_features, dtype=np.float32)), dim=-1)
    out: dict[str, dict[str, np.ndarray]] = {}
    for m in modes:
        _, per = score_captions_clip_from_embeddings(text_embs[m], img_t, csls_k=csls_k)
        cos = per["clip_cos"]
        out[m] = {
            "clip_cos": cos,
            "clipscore": clip_weight * np.clip(cos, 0.0, None),
            "cap2img_top5_hit": per["cap2img_top5_hit"],
            "cap2img_rr": per["cap2img_rr"],
        }
    return out


def analyze_gate4_captions(
    causal_csv: Path,
    out_dir: Path,
    tag: str,
    subject: str = "sub-01",
    split_label: str = "val_concept_740",
    image_features: np.ndarray | None = None,
    clip_model_name: str = "openai/clip-vit-large-patch14",
    probe_json: Path | None = None,
    n_boot: int = 10000,
    seed: int = 2023,
) -> dict:
    """Run extended causal intervention analysis with paired bootstrap uncertainty on a Gate 4 CSV."""
    df = pd.read_csv(causal_csv, keep_default_na=False)
    candidate_modes = ["full", "mask_early_mid", "mask_late_high", "mask_both_mean"]
    modes = [m for m in candidate_modes if f"gen_{m}" in df.columns]
    if "full" not in modes or "mask_early_mid" not in modes or "mask_late_high" not in modes:
        raise ValueError(f"Expected gen_full, gen_mask_early_mid, gen_mask_late_high in {causal_csv}; got {list(df.columns)}")

    n = len(df)
    concepts = df["concept"].astype(str).tolist()
    refs = df["reference"].astype(str).tolist()
    ref_toks = [set(_tokens(r)) for r in refs]
    ref_attr = [rt & VISUAL_ATTR_WORDS for rt in ref_toks]
    ref_rel = [rt & RELATION_SCENE_WORDS for rt in ref_toks]
    full_toks = [set(_tokens(g)) for g in df["gen_full"].astype(str).tolist()]

    # Optional CLIPScore + Cap2Img retrieval
    clip_per: dict[str, dict[str, np.ndarray]] = {}
    if image_features is not None:
        if len(image_features) != n:
            raise ValueError(f"image_features rows {len(image_features)} != causal_captions rows {n}")
        clip_per = _compute_clip_for_modes(df, modes, image_features, model_name=clip_model_name)

    per_df = pd.DataFrame({
        "cond_idx": df["cond_idx"],
        "concept": concepts,
        "reference": refs,
    })

    mode_metrics: dict[str, dict[str, np.ndarray]] = {}
    mode_summary: dict[str, dict] = {}
    for m in modes:
        gens = df[f"gen_{m}"].astype(str).tolist()
        gtoks = [set(_tokens(g)) for g in gens]
        obj = np.array([float(mentions_concept(g, c)) for g, c in zip(gens, concepts)], dtype=np.float64)
        uf1 = np.array([float(unigram_f1(g, r)) for g, r in zip(gens, refs)], dtype=np.float64)
        attr_f1 = np.array([_set_f1(gt & VISUAL_ATTR_WORDS, ra) for gt, ra in zip(gtoks, ref_attr)], dtype=np.float64)
        rel_f1 = np.array([_set_f1(gt & RELATION_SCENE_WORDS, rr) for gt, rr in zip(gtoks, ref_rel)], dtype=np.float64)
        attr_cnt = np.array([float(len(gt & VISUAL_ATTR_WORDS)) for gt in gtoks], dtype=np.float64)
        changed = np.array([float(g != gf) for g, gf in zip(gens, df["gen_full"].astype(str))], dtype=np.float64)
        jacc = np.array([_jaccard(gt, ft) for gt, ft in zip(gtoks, full_toks)], dtype=np.float64)

        m_dict: dict[str, np.ndarray] = {
            "object_hit": obj,
            "unigram_f1": uf1,
            "visual_attr_f1": attr_f1,
            "relation_scene_f1": rel_f1,
            "visual_attr_count": attr_cnt,
            "changed_vs_full": changed,
            "jaccard_vs_full": jacc,
        }
        if f"nll_{m}" in df.columns:
            m_dict["nll"] = pd.to_numeric(df[f"nll_{m}"], errors="coerce").to_numpy(dtype=np.float64)
        if m in clip_per:
            m_dict.update(clip_per[m])
        mode_metrics[m] = m_dict

        for k, arr in m_dict.items():
            per_df[f"{k}__{m}"] = arr

        st = {
            "object_named": int(obj.sum()),
            "object_rate": float(obj.mean()),
            "n_distinct": int(pd.Series(gens).nunique()),
            "changed_rate_vs_full": float(changed.mean()),
            "mean_jaccard_vs_full": float(jacc.mean()),
        }
        for k in ("object_hit", "unigram_f1", "visual_attr_f1", "relation_scene_f1", "visual_attr_count",
                  "nll", "clip_cos", "clipscore", "cap2img_top5_hit", "cap2img_rr"):
            if k in m_dict:
                st[k] = _bootstrap_mean_ci(m_dict[k], n_boot=n_boot, seed=seed)
        mode_summary[m] = st

    # Paired bootstrap contrasts
    pairs = [
        ("full_minus_mask_early_mid", "full", "mask_early_mid"),
        ("full_minus_mask_late_high", "full", "mask_late_high"),
        ("mask_early_mid_minus_mask_late_high", "mask_early_mid", "mask_late_high"),
    ]
    if "mask_both_mean" in modes:
        pairs.append(("full_minus_mask_both_mean", "full", "mask_both_mean"))

    metric_keys = [k for k in ("nll", "clipscore", "clip_cos", "cap2img_top5_hit", "cap2img_rr",
                               "object_hit", "unigram_f1", "visual_attr_f1", "relation_scene_f1", "visual_attr_count")
                   if k in mode_metrics["full"]]

    paired_stats: dict[str, dict] = {}
    for pname, a, b in pairs:
        paired_stats[pname] = {
            k: paired_bootstrap_ci(mode_metrics[a][k], mode_metrics[b][k], n_boot=n_boot, seed=seed)
            for k in metric_keys
        }
    # Direct intervention magnitude contrast: how much MORE does masking late_high change the caption vs masking early_mid?
    paired_stats["change_magnitude_late_minus_early"] = {
        "changed_vs_full": paired_bootstrap_ci(
            mode_metrics["mask_late_high"]["changed_vs_full"],
            mode_metrics["mask_early_mid"]["changed_vs_full"],
            n_boot=n_boot,
            seed=seed,
        ),
        "token_dissimilarity_1_minus_jacc": paired_bootstrap_ci(
            1.0 - mode_metrics["mask_late_high"]["jaccard_vs_full"],
            1.0 - mode_metrics["mask_early_mid"]["jaccard_vs_full"],
            n_boot=n_boot,
            seed=seed,
        ),
    }

    # Double-dissociation interaction test:
    # (drop_attr[early] - drop_attr[late]) - (drop_rel[early] - drop_rel[late])
    drop_attr_early = mode_metrics["full"]["visual_attr_f1"] - mode_metrics["mask_early_mid"]["visual_attr_f1"]
    drop_attr_late = mode_metrics["full"]["visual_attr_f1"] - mode_metrics["mask_late_high"]["visual_attr_f1"]
    drop_rel_early = mode_metrics["full"]["relation_scene_f1"] - mode_metrics["mask_early_mid"]["relation_scene_f1"]
    drop_rel_late = mode_metrics["full"]["relation_scene_f1"] - mode_metrics["mask_late_high"]["relation_scene_f1"]
    dd_attr_vs_rel = paired_bootstrap_ci(drop_attr_early - drop_attr_late, drop_rel_early - drop_rel_late, n_boot=n_boot, seed=seed)
    paired_stats["double_dissociation_visual_attr_vs_relation_scene"] = dd_attr_vs_rel

    # Optional human probe JSON breakdown
    probe_summary = None
    if probe_json is not None and probe_json.exists():
        attr_types = {"color", "material", "shape", "size", "count", "颜色", "材质", "形状/大小", "数量"}
        pdata = json.loads(probe_json.read_text())
        by_cond = {int(r["cond_idx"]): r for _, r in df.iterrows()}
        bucket = {m: {"attr_hit": 0, "attr_tot": 0, "sem_hit": 0, "sem_tot": 0} for m in modes}
        for s in pdata.get("samples", []):
            row = by_cond.get(int(s["cond_idx"]))
            if row is None:
                continue
            for item in s.get("items", []):
                if item.get("guessable", False):
                    continue
                is_attr = str(item.get("type", "")).lower() in attr_types
                phrase = str(item.get("correct", "")).strip().lower()
                for m in modes:
                    hit = int(phrase in str(row[f"gen_{m}"]).strip().lower())
                    if is_attr:
                        bucket[m]["attr_hit"] += hit
                        bucket[m]["attr_tot"] += 1
                    else:
                        bucket[m]["sem_hit"] += hit
                        bucket[m]["sem_tot"] += 1
        probe_summary = bucket

    out_dir.mkdir(parents=True, exist_ok=True)
    per_df.to_csv(out_dir / "per_sample_metrics.csv", index=False)
    save_json(paired_stats, out_dir / "paired_stats.json")

    # Build Markdown report
    has_clip = "clipscore" in mode_metrics["full"]
    has_nll = "nll" in mode_metrics["full"]
    lines = [
        f"# Gate 4 Extended — Causal Token Masking & Uncertainty Analysis (`{tag}`, `{subject}`, `{split_label}`)",
        "",
        f"Evaluated on N = {n} unseen-concept samples with 95% paired bootstrap intervals ({n_boot:,} resamples, seed {seed}).",
        "",
        "## 1. Per-Intervention Summary (Mean [95% CI])",
        "",
    ]
    hdr = ["Intervention", "Object Named", "Unigram F1", "Visual Attr F1", "Rel/Scene F1"]
    if has_nll:
        hdr.append("NLL ↓")
    if has_clip:
        hdr += ["CLIPScore", "Cap2Img Top-5"]
    hdr += ["Distinct", "Changed vs Full", "Jaccard vs Full"]
    lines.append("| " + " | ".join(hdr) + " |")
    lines.append("|" + "|".join(["---"] + ["---:"] * (len(hdr) - 1)) + "|")

    def _fmt_ci(d: dict, mult: float = 1.0, prec: int = 3) -> str:
        if not np.isfinite(d["mean"]):
            return "—"
        return f"{mult*d['mean']:.{prec}f} [{mult*d['ci95'][0]:.{prec}f}, {mult*d['ci95'][1]:.{prec}f}]"

    for m in modes:
        st = mode_summary[m]
        row = [
            f"`{m}`",
            f"{st['object_named']} / {n} ({100*st['object_rate']:.1f}%)",
            _fmt_ci(st["unigram_f1"], 1.0, 3),
            _fmt_ci(st["visual_attr_f1"], 1.0, 3),
            _fmt_ci(st["relation_scene_f1"], 1.0, 3),
        ]
        if has_nll:
            row.append(_fmt_ci(st["nll"], 1.0, 3))
        if has_clip:
            row.append(_fmt_ci(st["clipscore"], 1.0, 3))
            row.append(_fmt_ci(st["cap2img_top5_hit"], 100.0, 2) + "%")
        row += [
            str(st["n_distinct"]),
            f"{100*st['changed_rate_vs_full']:.1f}%",
            f"{st['mean_jaccard_vs_full']:.3f}",
        ]
        lines.append("| " + " | ".join(row) + " |")

    lines += [
        "",
        "## 2. Paired Bootstrap Contrasts (95% CI, `*` = CI excludes 0)",
        "",
    ]
    show_k = [k for k in ("nll", "clipscore", "cap2img_top5_hit", "object_hit", "unigram_f1", "visual_attr_f1", "relation_scene_f1")
              if k in metric_keys]
    lines.append("| Contrast | " + " | ".join(show_k) + " |")
    lines.append("|---|" + "---|" * len(show_k))
    for pname, _, _ in pairs:
        cells = []
        for k in show_k:
            d = paired_stats[pname][k]
            mult = 100.0 if k in ("object_hit", "cap2img_top5_hit") else 1.0
            prec = 2 if mult == 100.0 else 4
            sig = " \\*" if (np.isfinite(d["mean"]) and (d["ci95"][0] > 0 or d["ci95"][1] < 0)) else ""
            cells.append(f"{mult*d['mean']:+.{prec}f} [{mult*d['ci95'][0]:+.{prec}f}, {mult*d['ci95'][1]:+.{prec}f}]{sig}")
        lines.append(f"| `{pname}` | " + " | ".join(cells) + " |")

    cm = paired_stats["change_magnitude_late_minus_early"]
    lines += [
        "",
        "## 3. Causal Sensitivity & Double-Dissociation Check",
        "",
        f"- **Caption change rate (`mask_late_high` − `mask_early_mid`)**: "
        f"{100*cm['changed_vs_full']['mean']:+.2f} pts [{100*cm['changed_vs_full']['ci95'][0]:+.2f}, {100*cm['changed_vs_full']['ci95'][1]:+.2f}] "
        f"(p={cm['changed_vs_full']['p_two_sided']:.4f})",
        f"- **Token dissimilarity `1 − Jaccard` (`mask_late_high` − `mask_early_mid`)**: "
        f"{cm['token_dissimilarity_1_minus_jacc']['mean']:+.4f} "
        f"[{cm['token_dissimilarity_1_minus_jacc']['ci95'][0]:+.4f}, {cm['token_dissimilarity_1_minus_jacc']['ci95'][1]:+.4f}] "
        f"(p={cm['token_dissimilarity_1_minus_jacc']['p_two_sided']:.4f})",
        f"- **Double-dissociation interaction** `(ΔVisualAttr[early] − ΔVisualAttr[late]) − (ΔRelScene[early] − ΔRelScene[late])`: "
        f"{dd_attr_vs_rel['mean']:+.4f} [{dd_attr_vs_rel['ci95'][0]:+.4f}, {dd_attr_vs_rel['ci95'][1]:+.4f}] "
        f"(p={dd_attr_vs_rel['p_two_sided']:.4f}, n={dd_attr_vs_rel['n']})",
    ]
    if probe_summary:
        lines += ["", "## 4. Human Probe Phrase-Match Breakdown", ""]
        for m, b in probe_summary.items():
            lines.append(f"- `{m}`: visual attributes `{b['attr_hit']}/{b['attr_tot']}`, semantic/relations `{b['sem_hit']}/{b['sem_tot']}`")

    (out_dir / "gate4_extended_report.md").write_text("\n".join(lines) + "\n")

    # Merge into summary.json while preserving existing fields
    sum_path = out_dir / "summary.json"
    summary = json.loads(sum_path.read_text()) if sum_path.exists() else {"tag": tag, "subject": subject}
    summary.update({
        "split_label": split_label,
        "n_samples": int(n),
        "extended_stats": mode_summary,
        "paired_bootstrap": paired_stats,
        "probe_summary": probe_summary if probe_summary is not None else summary.get("probe_summary"),
        "extended_finished": now_str(),
    })
    save_json(summary, sum_path)
    return summary
