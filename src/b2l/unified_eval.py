"""M6: one output schema, one set of metric definitions and one paired comparison for every caption system.

Torch-free. The heavy scorers (BLEU/ROUGE/METEOR, BERTScore, the judge LLM, CLIP text encoder) stay in
text_eval.py / evaluate_captions.py; this module fixes what the columns mean, checks them, compares systems
on identical sample ids and writes the tables.

Per-caption table (one row = one caption of one system for one sample):

    protocol     which frozen protocol produced the caption (historical runs keep their own protocol id)
    tag, experiment, system   where it came from
    sample_id    cond_idx of the evaluated split (test: 0..199)
    concept, reference, candidate_raw, candidate
    metric columns, see METRIC_INFO

Results from different protocols are never put in one comparison: `paired_compare` refuses, and the tables
are written one block per protocol.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .caption_utils import _same_word, _WORD_RE, mentions_concept

ID_COLUMNS = ["protocol", "tag", "experiment", "system", "sample_id", "concept", "reference", "candidate_raw", "candidate"]

# name -> (table header, kind, scale shown in tables, definition)
METRIC_INFO = {
    "rouge1": ("ROUGE-1", "reference", 100, "package `rouge`, F-score, per caption (Thought2Text eval notebook)"),
    "rouge2": ("ROUGE-2", "reference", 100, "as ROUGE-1"),
    "rougeL": ("ROUGE-L", "reference", 100, "as ROUGE-1"),
    "bleu1": ("BLEU-1", "reference", 100, "nltk corpus_bleu on one sentence pair, whitespace tokens, smoothing 4, unigram weights"),
    "bleu4": ("BLEU-4", "reference", 100, "nltk corpus_bleu on one sentence pair, whitespace tokens, smoothing 4"),
    "meteor": ("METEOR", "reference", 100, "nltk single_meteor_score on word_tokenize'd text"),
    "bertscore_f1": ("BERTScore", "reference", 1, "bert_score, lang=en (roberta-large), F1, no baseline rescaling"),
    "fluency": ("Fluency", "judge", 1, "1-5 by the judge LLM, candidate only"),
    "adequacy": ("Adequacy", "judge", 1, "1-5 by the judge LLM, candidate against the reference"),
    "clip_cos": ("CLIP cos", "image", 1, "cosine between CLIP text embedding of the caption and CLIP image embedding of the seen picture"),
    "clipscore": ("CLIPScore", "image", 1, "w * max(clip_cos, 0) with w = 2.5 (Hessel et al. 2021), applied exactly once; reference-free"),
    "cap2img_top1": ("Cap2Img@1", "image", 100, "caption text embedding ranks the seen picture first among the candidate pictures (raw cosine)"),
    "cap2img_top5": ("Cap2Img@5", "image", 100, "... within the first five (raw cosine)"),
    "cap2img_rr": ("Cap2Img MRR", "image", 1, "reciprocal rank of the seen picture (raw cosine)"),
    "cap2img_csls_top5": ("Cap2Img@5 CSLS", "image", 100, "as Cap2Img@5 after CSLS (k nearest over the evaluated batch; transductive)"),
    "obj_named": ("Obj named", "object", 100, "strict: every word of the concept name occurs as a whole word of the caption (plural tolerant)"),
    "obj_named_alias": ("Obj named (alias)", "object", 100, "strict OR one of the aliases listed for the concept in the alias file"),
    "gen_nll": ("Gen NLL", "model", 1, "mean negative log-probability of the tokens the model itself generated (greedy)"),
    "ref_nll": ("Ref NLL", "model", 1, "teacher-forced mean NLL of the reference caption given the same input"),
}
TABLE_ORDER = ["rouge1", "rougeL", "bleu1", "bleu4", "meteor", "bertscore_f1", "fluency", "adequacy", "clipscore",
               "cap2img_top5", "obj_named", "obj_named_alias", "gen_nll", "ref_nll"]


# ----------------------------------------------------------------------------------------------------------
# object naming
# ----------------------------------------------------------------------------------------------------------
def load_aliases(path: str | Path | None) -> dict[str, list[str]]:
    """{concept_name: [alias, ...]} from a JSON file; missing file = no aliases. Aliases are written by hand
    (near-synonyms such as "warship" for "aircraft_carrier"); nothing is inferred automatically."""
    if not path or not Path(path).exists():
        return {}
    raw = json.loads(Path(path).read_text())
    return {k: [str(a) for a in v] for k, v in raw.items() if not k.startswith("_")}


def obj_named(caption: str, concept: str, aliases: dict[str, list[str]] | None = None) -> tuple[bool, bool]:
    """(strict, alias). Tokenisation: lower-case runs of [a-z0-9]. Strict is caption_utils.mentions_concept.
    Alias additionally accepts a listed alias (same whole-word, plural-tolerant matching). Synonyms and
    hypernyms that are not listed count as NOT named."""
    strict = mentions_concept(caption, concept)
    if strict:
        return True, True
    cap = _WORD_RE.findall(str(caption).lower())
    for alias in (aliases or {}).get(concept, []):
        name = _WORD_RE.findall(alias.lower())
        if name and all(any(_same_word(n, w) for w in cap) for n in name):
            return False, True
    return False, False


# ----------------------------------------------------------------------------------------------------------
# diversity
# ----------------------------------------------------------------------------------------------------------
def distinct_n(captions: list[str], n: int) -> float:
    """Distinct-n: unique n-grams / all n-grams over the whole caption set."""
    grams, total = set(), 0
    for c in captions:
        w = _WORD_RE.findall(str(c).lower())
        for i in range(len(w) - n + 1):
            grams.add(tuple(w[i: i + n]))
            total += 1
    return len(grams) / total if total else 0.0


def diversity(captions: list[str]) -> dict:
    """Diversity says how varied the captions are, not whether they are right."""
    caps = [str(c) for c in captions]
    counts = pd.Series(caps).value_counts()
    return {"n": len(caps), "n_unique_captions": int(len(counts)), "distinct1": distinct_n(caps, 1),
            "distinct2": distinct_n(caps, 2), "most_common_share": float(counts.iloc[0] / len(caps)) if len(caps) else 0.0,
            "most_common": str(counts.index[0]) if len(caps) else "",
            "mean_words": float(np.mean([len(_WORD_RE.findall(c.lower())) for c in caps])) if caps else 0.0}


# ----------------------------------------------------------------------------------------------------------
# CLIPScore scaling and caption -> image retrieval
# ----------------------------------------------------------------------------------------------------------
def check_clipscore_scaling(df: pd.DataFrame, weight: float = 2.5, tol: float = 1e-6) -> dict:
    """clipscore must equal weight * max(clip_cos, 0), i.e. the weight applied exactly once."""
    if "clip_cos" not in df or "clipscore" not in df:
        return {"checked": False, "reason": "clip_cos / clipscore column missing"}
    cos, cs = df["clip_cos"].to_numpy(float), df["clipscore"].to_numpy(float)
    ok = np.isfinite(cos) & np.isfinite(cs)
    once = float(np.abs(cs[ok] - weight * np.clip(cos[ok], 0, None)).max()) if ok.any() else float("nan")
    twice = float(np.abs(cs[ok] - weight * weight * np.clip(cos[ok], 0, None)).max()) if ok.any() else float("nan")
    return {"checked": True, "weight": weight, "n": int(ok.sum()), "max_abs_error_scaled_once": once,
            "scaled_once": bool(once <= tol), "looks_scaled_twice": bool(twice <= tol < once),
            "cos_range": [float(cos[ok].min()), float(cos[ok].max())] if ok.any() else None}


def cap2img(text_feats: np.ndarray, img_feats: np.ndarray, own: np.ndarray, csls_k: int = 10) -> dict:
    """Rank of the seen picture when the caption embedding is compared with every candidate picture.

    text_feats (N, D), img_feats (M, D): unit length, the same CLIP space. own[i] = candidate row of the
    picture sample i saw. CSLS uses the N captions of this call as the query batch."""
    t = np.asarray(text_feats, dtype=np.float64)
    v = np.asarray(img_feats, dtype=np.float64)
    own = np.asarray(own, dtype=np.int64)
    sim = t @ v.T
    rows = np.arange(len(own))

    def ranks(s):
        return (s > s[rows, own][:, None]).sum(1) + 1

    r = ranks(sim)
    k_q, k_c = min(csls_k, sim.shape[1]), min(csls_k, sim.shape[0])
    csls = 2 * sim - (-np.sort(-sim, 1))[:, :k_q].mean(1, keepdims=True) - (-np.sort(-sim, 0))[:k_c].mean(0, keepdims=True)
    rc = ranks(csls)
    return {"clip_cos": sim[rows, own], "cap2img_top1": (r <= 1).astype(float), "cap2img_top5": (r <= 5).astype(float),
            "cap2img_rr": 1.0 / r, "cap2img_csls_top5": (rc <= 5).astype(float), "cap2img_rank": r}


def clip_table(base: pd.DataFrame, text_feats: dict, img_feats: np.ndarray, row_of: dict, weight: float = 2.5,
               csls_k: int = 10, group: str = "uid") -> pd.DataFrame:
    """CLIP columns for every row of `base`, in the row order of `base`. Each caption set (`group`) is one
    query batch against all candidate pictures. row_of: sample_id -> row of that sample's picture in img_feats."""
    cols = ["clip_cos", "cap2img_top1", "cap2img_top5", "cap2img_rr", "cap2img_csls_top5", "cap2img_rank"]
    out = pd.DataFrame(index=base.index, columns=cols, dtype=float)
    for _, g in base.groupby(group, sort=False):
        t = np.stack([text_feats[c] for c in g["candidate_raw"]])
        r = cap2img(t, img_feats, np.array([row_of[int(c)] for c in g["sample_id"]]), csls_k)
        for c in cols:
            out.loc[g.index, c] = np.asarray(r[c], dtype=float)
    out["clipscore"] = float(weight) * np.clip(out["clip_cos"].to_numpy(float), 0, None)
    out.insert(0, "cond_idx", base["sample_id"].to_numpy())
    out.insert(0, "system", base[group].to_numpy())
    return out.reset_index(drop=True)


# ----------------------------------------------------------------------------------------------------------
# paired comparison
# ----------------------------------------------------------------------------------------------------------
def aligned_pair(df: pd.DataFrame, a: dict, b: dict, metric: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Values of `metric` for two systems on the same sample ids, in the same order.

    a, b: {"experiment": ..., "system": ...} (experiment may be omitted when unique). Raises when the two
    systems belong to different protocols or do not cover the same samples."""
    def pick(sel):
        m = df["system"] == sel["system"]
        for k in ("experiment", "tag", "protocol"):
            if sel.get(k) is not None:
                m &= df[k] == sel[k]
        g = df[m]
        if g.empty:
            raise KeyError(f"no rows for {sel}")
        if g[["protocol", "tag", "experiment"]].drop_duplicates().shape[0] != 1:
            raise ValueError(f"{sel} matches more than one experiment; add experiment / tag")
        if g["sample_id"].duplicated().any():
            raise ValueError(f"{sel}: duplicate sample ids")
        return g.sort_values("sample_id")

    ga, gb = pick(a), pick(b)
    pa, pb = ga["protocol"].iloc[0], gb["protocol"].iloc[0]
    if pa != pb:
        raise ValueError(f"refusing to compare across protocols: {pa!r} vs {pb!r}")
    if ga["sample_id"].tolist() != gb["sample_id"].tolist():
        raise ValueError(f"{a} and {b} do not cover the same sample ids")
    if "reference" in ga and ga["reference"].tolist() != gb["reference"].tolist():
        raise ValueError(f"{a} and {b} were scored against different reference captions")
    return (ga[metric].to_numpy(float), gb[metric].to_numpy(float), ga["sample_id"].to_numpy(),
            ga["concept"].to_numpy())


def paired_bootstrap(a, b, n_boot: int = 10000, seed: int = 2023, clusters=None) -> dict:
    """Mean of a - b with a 95% percentile bootstrap interval, resampling the SAME units for both systems.

    clusters None: resample samples. clusters given (e.g. the concept of every sample): resample whole
    clusters, which is the right unit when a split holds several pictures per concept (validation: 10 per
    concept). With one picture per concept (test) both choices coincide.
    The interval describes sampling of test items for these fixed models. It says nothing about training-seed
    variance or other subjects.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        raise ValueError("paired comparison needs arrays of equal length")
    d = a - b
    ok = np.isfinite(d)
    rng = np.random.default_rng(seed)
    if not ok.any():
        return {"mean_a": float("nan"), "mean_b": float("nan"), "diff": float("nan"), "ci95": [float("nan")] * 2,
                "n": 0, "unit": "sample", "n_units": 0, "ci_excludes_zero": False}
    if clusters is None:
        dd = d[ok]
        idx = rng.integers(0, len(dd), size=(n_boot, len(dd)))
        boot, unit, n_units = dd[idx].mean(1), "sample", len(dd)
    else:
        cl = np.asarray(clusters)[ok]
        dd = d[ok]
        names, inv = np.unique(cl, return_inverse=True)
        sums = np.bincount(inv, weights=dd, minlength=len(names))
        cnts = np.bincount(inv, minlength=len(names)).astype(float)
        idx = rng.integers(0, len(names), size=(n_boot, len(names)))
        boot, unit, n_units = sums[idx].sum(1) / cnts[idx].sum(1), "cluster", len(names)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"mean_a": float(a[ok].mean()), "mean_b": float(b[ok].mean()), "diff": float(dd.mean()),
            "ci95": [float(lo), float(hi)], "n": int(ok.sum()), "unit": unit, "n_units": int(n_units),
            "ci_excludes_zero": bool(lo > 0 or hi < 0)}


def paired_compare(df: pd.DataFrame, a: dict, b: dict, metrics: list[str], n_boot: int = 10000, seed: int = 2023,
                   cluster_by_concept: bool = False) -> dict:
    out = {}
    for m in metrics:
        if m not in df:
            continue
        va, vb, _, concepts = aligned_pair(df, a, b, m)
        out[m] = paired_bootstrap(va, vb, n_boot, seed, concepts if cluster_by_concept else None)
    return out


# ----------------------------------------------------------------------------------------------------------
# summaries and tables
# ----------------------------------------------------------------------------------------------------------
def summarise(df: pd.DataFrame, metrics: list[str] | None = None) -> pd.DataFrame:
    """One row per (protocol, tag, experiment, system): mean of every metric, number of captions, diversity."""
    metrics = [m for m in (metrics or TABLE_ORDER) if m in df]
    rows = []
    for key, g in df.groupby(["protocol", "tag", "experiment", "system"], sort=False):
        r = dict(zip(["protocol", "tag", "experiment", "system"], key))
        r["n"] = len(g)
        for m in metrics:
            v = g[m].to_numpy(float)
            r[m] = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
        dv = diversity(g["candidate"].tolist())
        r.update({"n_unique_captions": dv["n_unique_captions"], "distinct1": dv["distinct1"], "distinct2": dv["distinct2"]})
        rows.append(r)
    return pd.DataFrame(rows)


def fmt(metric: str, value: float) -> str:
    if value != value:
        return "–"
    scale = METRIC_INFO[metric][2] if metric in METRIC_INFO else 1
    if scale == 100:
        return f"{100 * value:.1f}"
    return f"{value:.3f}" if metric == "bertscore_f1" else f"{value:.2f}"


def tables_markdown(summary: pd.DataFrame, notes: dict[str, str] | None = None) -> str:
    """One block per protocol. Reference systems ("ref:", "anchor:", "image:", "upper:") are listed after
    the EEG systems and marked; they are not EEG results."""
    L = []
    for proto, g in summary.groupby("protocol", sort=False):
        cols = [m for m in TABLE_ORDER if m in g and g[m].notna().any()]
        L += [f"### Protocol `{proto}`", ""]
        if notes and proto in notes:
            L += [notes[proto], ""]
        L += ["| tag / experiment | system | n | " + " | ".join(METRIC_INFO[m][0] for m in cols) + " | unique captions |",
              "|---|---|---|" + "---|" * (len(cols) + 1)]
        is_ref = g["system"].str.startswith(("ref:", "anchor:", "image:", "upper:", "G3-0"))
        for _, r in pd.concat([g[~is_ref], g[is_ref]]).iterrows():
            mark = " (reference, not EEG)" if str(r["system"]).startswith(("ref:", "anchor:", "image:", "upper:", "G3-0")) else ""
            L.append(f"| {r['tag']} / {r['experiment']} | {r['system']}{mark} | {int(r['n'])} | "
                     + " | ".join(fmt(m, r[m]) for m in cols) + f" | {int(r['n_unique_captions'])} |")
        L.append("")
    return "\n".join(L)


SECTIONS = [
    ("paper", "Paper settings — inference ablations of ONE trained label adapter",
     "`ALL`, `ONLY_OBJ`, `ONLY_EEG`, `OBJ+RAND_EMB` are produced by the same adapter of each experiment listed; only the inference "
     "input differs. The label is the one predicted from EEG. An experiment whose name ends in `_nostage2` is the separately trained "
     "NO_STAGE2 variant."),
    ("label_control", "Controls of the label systems (not in the paper)",
     "`ALL:shuffled_vec_fixed_label` keeps every sample's own predicted label and swaps only the EEG vector; `ALL:shuffled_joint` "
     "swaps vector and label together; `ALL:constant_mean_fixed_label` gives every sample the training-mean vector."),
    ("nolabel", "Systems trained and run without a label (independent of the paper's ONLY_EEG)", ""),
    ("reference", "References — not EEG results",
     "These use the picture feature, the true label or the reference caption itself. `ref:image_feature` is an empirical reference "
     "for this adapter and LLM, not an upper bound."),
]


def section_of(system: str, paper_ablation=0) -> str:
    if system.startswith(("ref:", "anchor:", "image:", "upper:")):
        return "reference"
    if str(paper_ablation) in ("1", "1.0", "True"):
        return "paper"
    return "label_control" if system.startswith("ALL:") else "nolabel" if system.startswith("eeg:") else "other"


def sectioned_markdown(per: pd.DataFrame) -> str:
    """Result tables of one tag, split by what a caption set is: paper setting, label control, no-label system,
    reference. A caption set appears in exactly one table."""
    flag = per["paper_ablation"] if "paper_ablation" in per else pd.Series(0, index=per.index)
    sec = pd.Series([section_of(s, f) for s, f in zip(per["system"], flag.fillna(0))], index=per.index)
    L = []
    for key, title, note in SECTIONS + [("other", "Other caption sets", "")]:
        g = per[sec == key]
        if not len(g):
            continue
        L += [f"## {title}", ""] + ([note, ""] if note else [])
        L += [ln for ln in tables_markdown(summarise(g)).split("\n") if not ln.startswith("### Protocol")]
    return "\n".join(L)


def paired_markdown(title: str, stats: dict) -> str:
    L = [f"**{title}**", "", "| metric | A | B | A − B | 95% CI | unit | n |", "|---|---|---|---|---|---|---|"]
    for m, s in stats.items():
        if not s["n"]:
            continue
        k = METRIC_INFO[m][2] if m in METRIC_INFO else 1
        p = 1 if k == 100 else (3 if m == "bertscore_f1" else 2)
        star = " \\*" if s["ci_excludes_zero"] else ""
        L.append(f"| {METRIC_INFO.get(m, (m,))[0]} | {k * s['mean_a']:.{p}f} | {k * s['mean_b']:.{p}f} | {k * s['diff']:+.{p}f}{star} | "
                 f"[{k * s['ci95'][0]:+.{p}f}, {k * s['ci95'][1]:+.{p}f}] | {s['unit']} ({s['n_units']}) | {s['n']} |")
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------------------------------------
# historical outputs -> unified schema
# ----------------------------------------------------------------------------------------------------------
def adapt_legacy(per_caption_csv: str | Path, protocol: str, tag: str, aliases: dict | None = None) -> pd.DataFrame:
    """Per-caption files of the earlier runs (stage 8 on `main`, test_eval of the temporal experiment) in the
    unified columns. Scores already stored (BERTScore, judge, CLIP) are kept as they are; object naming is
    recomputed with the unified definition. The rows keep `protocol` = the historical protocol id, so they
    cannot be compared with rows of another protocol by accident."""
    d = pd.read_csv(per_caption_csv, keep_default_na=False, na_values=[""])
    out = pd.DataFrame({
        "protocol": protocol, "tag": tag,
        "experiment": d["route"] if "route" in d else d["system"].map(lambda s: s.split(":")[0]),
        "system": d["system"], "sample_id": d["cond_idx"].astype(int), "concept": d["concept"],
        "reference": d["reference"].astype(str), "candidate_raw": d["candidate_raw"].astype(str),
        "candidate": d["candidate"].astype(str)})
    for m in ("rouge1", "rouge2", "rougeL", "bleu1", "bleu4", "meteor", "bertscore_f1", "fluency", "adequacy",
              "clip_cos", "clipscore", "cap2img_rr"):
        if m in d:
            out[m] = pd.to_numeric(d[m], errors="coerce")
    if "cap2img_top5_hit" in d:
        out["cap2img_top5"] = pd.to_numeric(d["cap2img_top5_hit"], errors="coerce")
    if "nll_per_tok" in d:
        out["ref_nll"] = pd.to_numeric(d["nll_per_tok"], errors="coerce")
    named = [obj_named(c, k, aliases) for c, k in zip(out["candidate_raw"], out["concept"])]
    out["obj_named"] = [float(s) for s, _ in named]
    out["obj_named_alias"] = [float(a) for _, a in named]
    if "object_hit" in d:
        out["obj_named_stored"] = pd.to_numeric(d["object_hit"], errors="coerce")
    return out
