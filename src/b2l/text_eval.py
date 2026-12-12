"""Stage 8 text evaluation, following the evaluation code published with Thought2Text.

Source of the procedure: https://github.com/abhijitmishra/Thought2Text (MIT licence),
eval/metrics_based_evaluation_notebook.ipynb and eval/GPT4_evaluation_of_EEG_results.ipynb.

    BLEU-4 / BLEU-1   nltk corpus_bleu on one sentence pair at a time, whitespace tokens, smoothing method 4
    ROUGE-1/2/L       package `rouge`, F-score
    METEOR            nltk single_meteor_score on word_tokenize'd sentences
    BERTScore         package `bert_score`, lang="en", F1
    fluency/adequacy  an LLM rates sentence 2 (generated) for fluency and for adequacy with respect to
                      sentence 1 (reference), 1-5 each. Thought2Text used GPT-4o; here a local model is used.
Every score is computed per caption and averaged, as in the notebook.

The helpers in the first half need neither torch nor the metric packages.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np

T2T_SOURCE = "https://github.com/abhijitmishra/Thought2Text (eval/*.ipynb)"
TEXT_METRICS = ["bleu1", "bleu4", "rouge1", "rouge2", "rougeL", "meteor", "bertscore_f1"]
JUDGE_METRICS = ["fluency", "adequacy"]
PERCENT_METRICS = ["bleu1", "bleu4", "rouge1", "rouge2", "rougeL", "meteor"]       # shown x100, like the paper

# Same task as the Thought2Text prompt (sentence 1 = expected caption, sentence 2 = generated caption);
# a JSON answer format is added because a local model has no structured-output API.
JUDGE_PROMPT = (
    "You are a helpful language evaluator. Evaluate input sentence 2 and rate its fluency on a Likert scale of "
    "1-5, where 5 is highly fluent. Then compare the two sentences and rate how adequate input sentence 2 is "
    "with respect to input sentence 1, again on a Likert scale of 1-5, where 5 is highly adequate.\n"
    "Input sentence 1: {s1}\n"
    "Input sentence 2: {s2}\n"
    'Answer with JSON only, in this form: {{"fluency": <integer 1-5>, "adequacy": <integer 1-5>}}'
)


# ----------------------------------------------------------------------------------------------------------
# torch-free helpers
# ----------------------------------------------------------------------------------------------------------
def clean_caption_t2t(text) -> str:
    """Candidate preparation as in Thought2Text: drop unusual symbols, keep the first sentence, and use
    "No response." when nothing is left."""
    s = re.sub(r"[^a-zA-Z0-9.,!?;:'\"()\[\]{}\-\s]", "", "" if text is None else str(text))
    first = re.sub(r"\s+", " ", re.split(r"(?<=[.!?]) +", s.strip())[0]).strip()
    return first if len(first) > 1 else "No response."


def judge_prompt(reference: str, candidate: str) -> str:
    return JUDGE_PROMPT.format(s1=reference, s2=candidate)


def parse_judge(text: str) -> tuple[float, float]:
    """(fluency, adequacy) from the judge's answer; NaN for a score that cannot be read."""
    out = []
    for key in JUDGE_METRICS:
        m = re.search(rf'"?{key}"?\s*[:=]\s*"?([1-5])(?![0-9.])', str(text), flags=re.IGNORECASE)
        out.append(float(m.group(1)) if m else float("nan"))
    return out[0], out[1]


def build_systems(routes: dict, references: list[str], concepts: list[str], seed: int,
                  upper: list[str] | None = None) -> list[dict]:
    """The caption sets that are scored against the references, 1 caption per test condition each.

    routes: {route: {"name", "real": [...], "shuffled": [...], "constant": str}}
    Anchors: "reference" (the reference itself: every measure should be at its maximum) and
    "reference_shuffled" (the reference caption of another picture: fluent but unrelated text).
    """
    from .caption_utils import concept_derangement

    n = len(references)
    systems = []
    for route, r in routes.items():
        if len(r["real"]) != n or len(r["shuffled"]) != n:
            raise ValueError(f"{route}: expected {n} captions")
        what = "picture vector" if route == "image" else "EEG"      # route "image": adapter fed with picture vectors
        systems.append({"system": f"{route}:real", "route": route, "kind": f"real {what}", "captions": list(r["real"])})
        systems.append({"system": f"{route}:shuffled", "route": route, "kind": f"shuffled {what}", "captions": list(r["shuffled"])})
        systems.append({"system": f"{route}:constant", "route": route, "kind": f"one caption for all (mean {what.replace(' vector', '')} vector)",
                        "captions": [r["constant"]] * n})
    if upper is not None:                                   # picture vector instead of an EEG vector (not an EEG result)
        if len(upper) != n:
            raise ValueError(f"upper bound: expected {n} captions")
        systems.append({"system": "upper:image_vector", "route": "upper", "kind": "picture vector instead of EEG (upper bound)",
                        "captions": list(upper)})
    perm, _ = concept_derangement(concepts, seed)
    systems.append({"system": "anchor:reference_shuffled", "route": "anchor", "kind": "reference of another picture",
                    "captions": [references[int(j)] for j in perm]})
    systems.append({"system": "anchor:reference", "route": "anchor", "kind": "the reference itself",
                    "captions": list(references)})
    return systems


def summarise(df, metrics: list[str]) -> dict:
    """Mean, standard deviation (population) and number of scored captions per system and metric."""
    out = {}
    for system, g in df.groupby("system", sort=False):
        out[system] = {}
        for m in metrics:
            if m not in g:
                continue
            v = g[m].to_numpy(dtype=float)
            ok = v[np.isfinite(v)]
            out[system][m] = {"mean": float(ok.mean()) if len(ok) else float("nan"),
                              "sd": float(ok.std()) if len(ok) else float("nan"), "n": int(len(ok))}
    return out


def paired_difference(a: np.ndarray, b: np.ndarray, idx: np.ndarray) -> dict:
    """Mean of a - b over the same test conditions with a 95% bootstrap interval (idx: resampled row indices).
    Rows where either value is missing are left out."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    d = a - b
    ok = np.isfinite(d)
    if not ok.any():
        return {"value": float("nan"), "ci95": [float("nan"), float("nan")], "n": 0}
    with np.errstate(invalid="ignore"):
        boot = d[idx].mean(1) if ok.all() else np.nanmean(np.where(ok, d, np.nan)[idx], axis=1)
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return {"value": float(d[ok].mean()), "ci95": [float(lo), float(hi)], "n": int(ok.sum())}


def fmt_metric(name: str, value: float) -> str:
    if value != value:
        return "–"
    if name in PERCENT_METRICS:
        return f"{100 * value:.1f}"
    if name == "bertscore_f1":
        return f"{value:.3f}"
    return f"{value:.2f}"


# ----------------------------------------------------------------------------------------------------------
# metrics that need nltk / rouge / bert_score (imported when used)
# ----------------------------------------------------------------------------------------------------------
def ensure_nltk_data(data_dir: str | Path | None = None) -> str:
    """Make the tokenizer and WordNet data available (downloaded once into data_dir)."""
    import nltk

    data_dir = Path(data_dir or (Path(os.environ.get("HF_HOME", Path.home() / ".cache")).parent / "nltk_data"))
    data_dir.mkdir(parents=True, exist_ok=True)
    if str(data_dir) not in nltk.data.path:
        nltk.data.path.insert(0, str(data_dir))
    for pkg, probe in (("punkt", "tokenizers/punkt"), ("punkt_tab", "tokenizers/punkt_tab"),
                       ("wordnet", "corpora/wordnet"), ("omw-1.4", "corpora/omw-1.4")):
        try:
            nltk.data.find(probe)
        except LookupError:
            try:
                nltk.download(pkg, download_dir=str(data_dir), quiet=True)
            except Exception:                                   # an older nltk has no punkt_tab, a newer one needs it
                pass
    from nltk.tokenize import word_tokenize
    from nltk.translate.meteor_score import single_meteor_score

    single_meteor_score(word_tokenize("A small test."), word_tokenize("A small test."))   # fails loudly if data is missing
    return str(data_dir)


def bleu_scores(references: list[str], candidates: list[str], unigram: bool = False) -> list[float]:
    from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu

    smooth = SmoothingFunction().method4
    kw = {"weights": (1, 0, 0, 0)} if unigram else {}
    return [float(corpus_bleu([[r.split()]], [c.split()], smoothing_function=smooth, **kw))
            for r, c in zip(references, candidates)]


def rouge_scores(references: list[str], candidates: list[str]) -> dict:
    from rouge import Rouge

    rouge = Rouge()
    out = {"rouge1": [], "rouge2": [], "rougeL": []}
    for r, c in zip(references, candidates):
        s = rouge.get_scores(c, r, avg=True)
        out["rouge1"].append(float(s["rouge-1"]["f"]))
        out["rouge2"].append(float(s["rouge-2"]["f"]))
        out["rougeL"].append(float(s["rouge-l"]["f"]))
    return out


def meteor_scores(references: list[str], candidates: list[str]) -> list[float]:
    from nltk.tokenize import word_tokenize
    from nltk.translate.meteor_score import single_meteor_score

    return [float(single_meteor_score(word_tokenize(r), word_tokenize(c))) for r, c in zip(references, candidates)]


def bertscore_f1(references: list[str], candidates: list[str], device: str = "cpu") -> tuple[list[float], dict]:
    """BERTScore F1 with the `bert_score` package as Thought2Text calls it (lang="en" -> roberta-large, layer 17).

    Fallbacks, each recorded in the returned info: the same package with the model named by its full hub id
    (the short alias "roberta-large" does not always download), then a direct implementation of the same
    computation if the package does not work with the installed transformers version.
    """
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")           # the xet download path fails for the alias name
    errors = []
    try:
        import bert_score

        tries = [(dev, kw, label) for dev in dict.fromkeys([device, "cpu"])        # on this cluster the GPU path fails
                 for kw, label in (({"lang": "en"}, "roberta-large (lang='en')"),
                                   ({"model_type": "FacebookAI/roberta-large", "num_layers": 17},
                                    "FacebookAI/roberta-large, layer 17"))]
        for dev, kw, label in tries:
            try:
                _, _, f1 = bert_score.score(list(candidates), list(references), verbose=False, device=dev, **kw)
                f1 = [float(x) for x in f1]
                info = {"implementation": f"bert_score {bert_score.__version__}", "model": label, "device": dev,
                        "rescale_with_baseline": False, "earlier_errors": errors}
                try:                                            # cross-check of the direct implementation below
                    own = _bertscore_direct(references, candidates, device)
                    info["direct_implementation_max_abs_diff"] = float(np.max(np.abs(np.array(own) - np.array(f1))))
                except Exception as e:                          # noqa: BLE001
                    info["direct_implementation_max_abs_diff"] = f"not computed: {type(e).__name__}"
                return f1, info
            except Exception as e:                              # noqa: BLE001
                errors.append(f"{label} on {dev}: {type(e).__name__}: {str(e)[:160]}")
    except ImportError as e:
        errors.append(f"import: {e}")
    f1 = _bertscore_direct(references, candidates, device)
    return f1, {"implementation": "own implementation of the bert_score algorithm (the package failed)",
                "model": "FacebookAI/roberta-large, hidden layer 17, no idf, no baseline rescaling", "earlier_errors": errors}


def _bertscore_direct(references, candidates, device: str = "cpu", batch_size: int = 64) -> list[float]:
    """Fallback only. On the sub-01 test captions it differed from the bert_score package by up to 0.035 per
    caption, so it is not an exact replacement; reported numbers come from the package whenever it runs.

    Greedy-matching BERTScore F1 as bert_score computes it for lang="en" without idf: roberta-large layer 17,
    cosine similarity, every candidate token matched to its most similar reference token and vice versa;
    <s> and </s> take part in the matching but carry no weight."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained("FacebookAI/roberta-large", add_prefix_space=True)
    model = AutoModel.from_pretrained("FacebookAI/roberta-large").to(device).eval()

    def embed(sents):
        enc = tok(list(sents), padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
        with torch.no_grad():
            h = model(**enc, output_hidden_states=True).hidden_states[17]
        mask = enc["attention_mask"].bool()
        weight = (mask & (enc["input_ids"] != tok.cls_token_id) & (enc["input_ids"] != tok.sep_token_id)).float()
        return F.normalize(h.float(), dim=-1), mask, weight / weight.sum(1, keepdim=True)

    out: list[float] = []
    for s in range(0, len(candidates), batch_size):
        hc, mc, wc = embed(candidates[s: s + batch_size])
        hr, mr, wr = embed(references[s: s + batch_size])
        sim = torch.bmm(hc, hr.transpose(1, 2)) * (mc[:, :, None] & mr[:, None, :]).float()
        p = (sim.max(dim=2)[0] * wc).sum(1)
        r = (sim.max(dim=1)[0] * wr).sum(1)
        out += [float(x) for x in 2 * p * r / (p + r)]
    return out


def package_versions() -> dict:
    out = {}
    for name in ("nltk", "rouge", "bert_score", "transformers", "torch"):
        try:
            mod = __import__(name)
            out[name] = getattr(mod, "__version__", "installed")
        except Exception:                                       # noqa: BLE001
            out[name] = None
    return out


def dumps_compact(obj) -> str:
    return json.dumps(obj, ensure_ascii=False)
