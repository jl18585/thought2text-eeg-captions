"""Earlier per-caption results in the unified tables (CPU only, reads the small files kept in results/).

What is recomputed here: BLEU / ROUGE / METEOR (cross-check against the stored values), object naming with
the unified definition, diversity, the CLIPScore scaling check and the paired comparisons with the unified
bootstrap. What is kept as stored: BERTScore, judge scores and CLIP cosines (they need the models).

Every source keeps the id of the protocol it was produced under. The blocks differ in data split, reference
captions, adapters or the whole recipe, so numbers of different blocks are not comparable with each other
and none of them is a result of protocol b2t_v2.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import unified_eval as U
from .config import repo_path
from .utils import git_info, now_str, save_json

SOURCES = [
    {"protocol": "main_v1", "tag": "v1_qwen25_7b", "file": "results/stage8/sub-01/v1_qwen25_7b/per_caption.csv"},
    {"protocol": "main_v1", "tag": "v2_imgpre_qwen25_7b", "file": "results/stage8/sub-01/v2_imgpre_qwen25_7b/per_caption.csv"},
    {"protocol": "main_v3s", "tag": "v3s_img_k1", "file": "results/stage8/sub-01/v3s_img_k1/per_caption.csv"},
    {"protocol": "main_v3s", "tag": "v3s_img_k16", "file": "results/stage8/sub-01/v3s_img_k16/per_caption.csv"},
    {"protocol": "nvol_v3", "tag": "nvol_v3_method4", "file": "results/exp_nvol/sub-01/nvol_v3_method4/test_eval/per_caption.csv"},
]
NOTES = {
    "main_v1": "Historical. Condition-level validation split, long reference captions (`qwen25vl7b`), 1 soft token, EEG adapters "
               "trained on EEG (v1) or picture-pretrained then EEG (v2). Test split looked at while designing later systems.",
    "main_v3s": "Historical. Picture vectors only (no EEG), short reference captions (`qwen25vl7b_simple`), condition-level split with "
                "100 held-out concepts. All rows are picture-feature references.",
    "nvol_v3": "Historical. Concept-level split, short captions, temporal gating / flow bridge / dual-stream adapter recipe of "
               "`feat/temporal-nvol-flow`; adapters trained on pictures only and frozen. G3-0 is the picture-feature reference.",
}
S = lambda tag, system: {"tag": tag, "system": system}        # noqa: E731
COMPARISONS = [
    ("main_v1: v1 contrastive, real − shuffled EEG", S("v1_qwen25_7b", "contrastive:real"), S("v1_qwen25_7b", "contrastive:shuffled")),
    ("main_v1: v1 contrastive, real − one constant caption", S("v1_qwen25_7b", "contrastive:real"), S("v1_qwen25_7b", "contrastive:constant")),
    ("main_v1: v1 MSE, real − shuffled EEG", S("v1_qwen25_7b", "mse:real"), S("v1_qwen25_7b", "mse:shuffled")),
    ("main_v1: picture pre-training, contrastive (v2 − v1, real EEG)", S("v2_imgpre_qwen25_7b", "contrastive:real"), S("v1_qwen25_7b", "contrastive:real")),
    ("main_v1: v2 picture feature − v2 contrastive real EEG (same reference captions)", S("v2_imgpre_qwen25_7b", "upper:image_vector"), S("v2_imgpre_qwen25_7b", "contrastive:real")),
    ("main_v3s: picture vectors, k = 16 − k = 1", S("v3s_img_k16", "image:real"), S("v3s_img_k1", "image:real")),
    ("nvol_v3: matched dual stream − shuffled EEG", S("nvol_v3_method4", "G3-4_disentangled_dual"), S("nvol_v3_method4", "G3-6_shuffled_control")),
    ("nvol_v3: matched dual stream − single stream, final layer", S("nvol_v3_method4", "G3-4_disentangled_dual"), S("nvol_v3_method4", "G3-1_single_final")),
    ("nvol_v3: matched dual stream − entangled dual stream", S("nvol_v3_method4", "G3-4_disentangled_dual"), S("nvol_v3_method4", "G3-3_entangled_dual")),
    ("nvol_v3: matched dual stream − swapped windows", S("nvol_v3_method4", "G3-4_disentangled_dual"), S("nvol_v3_method4", "G3-5_swapped_control")),
    ("nvol_v3: picture feature − matched dual stream", S("nvol_v3_method4", "G3-0_upper_image"), S("nvol_v3_method4", "G3-4_disentangled_dual")),
]


def run_rescore(out_dir: str = "results/unified/legacy", n_boot: int = 10000, seed: int = 2023) -> int:
    from .text_eval import bleu_scores, ensure_nltk_data, meteor_scores, rouge_scores

    out = repo_path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    aliases = U.load_aliases(repo_path("metadata/obj_aliases.json"))
    frames, missing = [], []
    for s in SOURCES:
        f = repo_path(s["file"])
        if not f.exists():
            missing.append(s["file"])
            continue
        frames.append(U.adapt_legacy(f, s["protocol"], s["tag"], aliases))
    if not frames:
        print("[rescore-legacy] no historical per-caption files found")
        return 1
    per = pd.concat(frames, ignore_index=True)

    # cross-check: the unified entry reproduces the stored text metrics from the stored captions
    ensure_nltk_data()
    refs, cands = per["reference"].tolist(), per["candidate"].tolist()
    new = {"bleu1": bleu_scores(refs, cands, unigram=True), "bleu4": bleu_scores(refs, cands), "meteor": meteor_scores(refs, cands),
           **rouge_scores(refs, cands)}
    recheck = {m: {"max_abs_diff": float(np.nanmax(np.abs(np.asarray(v, float) - per[m].to_numpy(float)))),
                   "n": int(per[m].notna().sum())} for m, v in new.items() if m in per}
    stored_obj = per["obj_named_stored"] if "obj_named_stored" in per else None
    obj_diff = int((stored_obj != per["obj_named"]).sum()) if stored_obj is not None else None

    summary = U.summarise(per)
    summary.to_csv(out / "summary.csv", index=False)
    scaling = {p: U.check_clipscore_scaling(g) for p, g in per.groupby("protocol")}
    metrics = [m for m in U.TABLE_ORDER if m in per and m not in ("obj_named_alias",)]
    md = ["# Earlier results in the unified tables (historical protocols)", "",
          "Produced by `python scripts/b2t.py rescore-legacy` from the per-caption files in `results/`. Each block is one "
          "historical protocol; blocks are **not comparable with each other** and none is a result of protocol `b2t_v2`. "
          "Scores are test-split scores of sub-01; that split had been evaluated repeatedly, so every block is exploratory.", "",
          U.tables_markdown(summary, NOTES), "## Paired comparisons (same test conditions, same references)", "",
          f"Mean difference with a 95% percentile bootstrap interval ({n_boot} resamples of test conditions, seed {seed}); "
          "\\* = the interval excludes 0. Intervals describe fixed models, not training-seed or subject variation.", ""]
    comps = {}
    for name, a, b in COMPARISONS:
        try:
            st = U.paired_compare(per, a, b, metrics, n_boot, seed)
        except (KeyError, ValueError) as err:
            md += [f"**{name}** — not computed: {err}", ""]
            continue
        comps[name] = st
        md.append(U.paired_markdown(name, st))
    md += ["## Checks", "",
           "- Text metrics recomputed from the stored captions vs stored values (max absolute difference): "
           + ", ".join(f"{m} {v['max_abs_diff']:.2e}" for m, v in recheck.items()),
           f"- Object naming: unified strict definition differs from the stored flag in {obj_diff} of {len(per)} rows",
           "- CLIPScore = 2.5 × max(cos, 0) applied exactly once: "
           + ", ".join(f"{p}: {'yes' if s.get('scaled_once') else 'NO'} (max error {s.get('max_abs_error_scaled_once', float('nan')):.1e})"
                       for p, s in scaling.items()),
           f"- Missing sources: {missing or 'none'}", ""]
    (out / "tables.md").write_text("\n".join(md))
    save_json({"sources": SOURCES, "missing": missing, "n_rows": int(len(per)), "recomputed_vs_stored": recheck,
               "obj_named_rows_differing_from_stored": obj_diff, "clipscore_scaling": scaling, "comparisons": comps,
               "n_boot": n_boot, "seed": seed, "git": git_info(), "created": now_str()}, out / "checks.json")
    print((out / "tables.md").read_text()[:6000])
    print(json.dumps(recheck, indent=1))
    return 0
