"""One test sample followed through the whole system, from stored outputs (no model is loaded).

    EEG condition -> EEG vector (vector cache) -> retrieval among the candidate pictures -> predicted label
    -> prompt -> caption of every system -> scores (if the tag has been evaluated)

Example selection is by rule, not by looking for a good one: `pick_by_percentile` takes the sample at a given
percentile of a fixed score of the main system (e.g. p90 / p50 / p10 of the caption-to-picture cosine).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .b2t_run import exp_dirs
from .vectors import VectorCache


def pick_by_percentile(per: pd.DataFrame, experiment: str, system: str, metric: str, pct: float) -> int:
    """sample_id whose `metric` is at the pct-th percentile for (experiment, system); ties -> smallest id."""
    g = per[(per["experiment"] == experiment) & (per["system"] == system)].sort_values([metric, "sample_id"])
    if g.empty:
        raise KeyError(f"no rows for {experiment} / {system}")
    return int(g["sample_id"].iloc[int(round((len(g) - 1) * pct / 100.0))])


def trace(cfg: dict, experiment: str, sample_id: int, results_root: str | Path | None = None) -> dict:
    cfg = {**cfg, "b2t": {**cfg["b2t"], "experiment": experiment}}
    out, _, tag_root = exp_dirs(cfg)
    if results_root:                                              # repository copy made by `collect`
        tag_root = Path(results_root) / "b2t" / cfg["subject"] / cfg["b2t"]["tag"]
        out = tag_root / experiment
    gen = json.loads((out / "generation.json").read_text())
    caps = pd.read_csv(out / "test_captions.csv", keep_default_na=False)
    rows = caps[caps["sample_id"] == sample_id]
    if rows.empty:
        raise KeyError(f"sample {sample_id} not in {out / 'test_captions.csv'}")
    t = {"experiment": experiment, "sample_id": sample_id, "concept (ground truth, for the reader)": rows["concept"].iloc[0],
         "M1 input": "test EEG condition, mean of 80 repetitions, 1 x 1 x 63 x 250 (0-996 ms, 250 Hz)",
         "M3 encoder": f"TSConv -> 1440 -> projector -> {gen['inputs']['dim']}-d unit vector (cache {gen['inputs']['cache']}, "
                       f"target {gen['inputs']['features']}, transform {gen['inputs']['transform']})"}
    try:
        c = VectorCache(cfg, gen["inputs"]["cache"])
        i = [int(x) for x in c.get("cond_test")].index(sample_id)
        z, img, names = c.get("z_test"), c.get("img_test"), [str(n) for n in c.get("concept_test")]
        sim = z[i] @ img.T
        top = np.argsort(-sim)[:5]
        t["M4 retrieval"] = {"candidates": f"{len(names)} test pictures", "rank_of_seen_picture": int((sim > sim[i]).sum() + 1),
                             "cos_to_seen_picture": float(sim[i]), "top5": [(names[j], round(float(sim[j]), 4)) for j in top],
                             "vector_norm": float(np.linalg.norm(z[i])), "cos_to_mean_picture": float(z[i] @ (img.mean(0) / np.linalg.norm(img.mean(0))))}
    except FileNotFoundError:
        t["M4 retrieval"] = "vector cache not available here (it stays on the server)"
    t["M5 prompt"] = gen["prompt"]["rendered"]
    sm = json.loads((out / "summary.json").read_text()) if (out / "summary.json").exists() else {}
    t["M5 soft tokens"] = (f"linear adapter {gen['inputs']['dim']} -> {sm.get('n_soft_tokens', '?')} soft tokens of the LLM's "
                           f"embedding width; decoding: {gen['decoding']['method']}, at most {gen['decoding']['max_new_tokens']} new tokens")
    t["M5 label"] = {"predicted": rows["label_pred"].iloc[0], "correct": rows["label_correct"].iloc[0],
                     "gallery": (gen.get("labels") or {}).get("gallery")}
    t["M5 captions"] = {r["system"]: {"caption": r["candidate"], "tokens": int(r["n_tokens"]), "stop": r["stop_reason"],
                                      "gen_nll": float(r["gen_nll"])} for _, r in rows.iterrows()}
    ev = tag_root / "eval" / "per_caption.csv"
    if ev.exists():
        per = pd.read_csv(ev, keep_default_na=False, na_values=[""])
        pr = per[(per["experiment"] == experiment) & (per["sample_id"] == sample_id)]
        keep = [m for m in ("rouge1", "bleu4", "meteor", "bertscore_f1", "fluency", "adequacy", "clipscore", "cap2img_rank",
                            "obj_named", "ref_nll") if m in pr]
        t["M6 reference"] = pr["reference"].iloc[0] if len(pr) else None
        t["M6 scores"] = {r["system"]: {m: (None if pd.isna(r[m]) else round(float(r[m]), 4)) for m in keep} for _, r in pr.iterrows()}
    else:
        t["M6 scores"] = "tag not evaluated yet"
    return t


def run_trace(cfg: dict, experiment: str, sample_id: int, results_root: str | None = None) -> int:
    print(json.dumps(trace(cfg, experiment, sample_id, results_root), indent=2, ensure_ascii=False,
                     default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    return 0
