import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from b2l.text_eval import (build_systems, clean_caption_t2t, fmt_metric, judge_prompt, paired_difference,  # noqa: E402
                           parse_judge, summarise)


def test_clean_caption():
    assert clean_caption_t2t("A red apple on a table. And more text.") == "A red apple on a table."
    assert clean_caption_t2t("  A   red  apple ★ ") == "A red apple"
    assert clean_caption_t2t("") == "No response." and clean_caption_t2t(None) == "No response."
    assert clean_caption_t2t("An F-35 jet's wing (left).") == "An F-35 jet's wing (left)."


def test_judge_prompt_and_parse():
    p = judge_prompt("A red apple.", "A {weird} dog.")
    assert "Input sentence 1: A red apple." in p and "Input sentence 2: A {weird} dog." in p and '{"fluency"' in p
    assert parse_judge('{"fluency": 5, "adequacy": 1}') == (5.0, 1.0)
    assert parse_judge('Sure!\n```json\n{ "adequacy" : 2,\n "fluency":4 }\n```') == (4.0, 2.0)
    assert parse_judge("Fluency: 3\nAdequacy = 2") == (3.0, 2.0)
    f, a = parse_judge('{"fluency": 4}')
    assert f == 4.0 and np.isnan(a)
    assert all(np.isnan(x) for x in parse_judge('{"fluency": 7, "adequacy": 10}'))      # outside 1-5
    assert all(np.isnan(x) for x in parse_judge("no idea"))


def test_build_systems():
    refs = [f"A {c}." for c in "abcdef"]
    routes = {"contrastive": {"name": "x", "real": ["r"] * 6, "shuffled": ["s"] * 6, "constant": "k"}}
    sy = build_systems(routes, refs, list("abcdef"), seed=1)
    assert [s["system"] for s in sy] == ["contrastive:real", "contrastive:shuffled", "contrastive:constant",
                                         "anchor:reference_shuffled", "anchor:reference"]
    assert sy[2]["captions"] == ["k"] * 6 and sy[4]["captions"] == refs
    assert all(a != b for a, b in zip(sy[3]["captions"], refs)) and sorted(sy[3]["captions"]) == sorted(refs)
    with pytest.raises(ValueError):
        build_systems({"m": {"name": "x", "real": ["r"], "shuffled": ["s"] * 6, "constant": "k"}}, refs, list("abcdef"), 1)
    sy = build_systems(routes, refs, list("abcdef"), seed=1, upper=["u"] * 6)
    assert [s["system"] for s in sy][3] == "upper:image_vector" and len(sy) == 6


def test_summarise_and_paired_difference():
    df = pd.DataFrame({"system": ["a"] * 4 + ["b"] * 4, "x": [1, 2, 3, np.nan, 2, 2, 2, 2]})
    s = summarise(df, ["x", "missing"])
    assert s["a"]["x"] == {"mean": 2.0, "sd": pytest.approx(np.std([1, 2, 3])), "n": 3} and "missing" not in s["a"]
    idx = np.random.default_rng(0).integers(0, 50, size=(500, 50))
    a = np.random.default_rng(1).normal(1.0, 0.1, 50)
    d = paired_difference(a, a - 0.5, idx)
    assert d["value"] == pytest.approx(0.5) and d["ci95"] == [pytest.approx(0.5), pytest.approx(0.5)] and d["n"] == 50
    b = a.copy()
    b[:5] = np.nan
    d = paired_difference(a, b, idx)
    assert d["n"] == 45 and d["value"] == pytest.approx(0.0)
    assert paired_difference(np.full(50, np.nan), a, idx)["n"] == 0
    assert fmt_metric("bleu1", 0.1234) == "12.3" and fmt_metric("bertscore_f1", 0.8766) == "0.877"
    assert fmt_metric("fluency", 4.791) == "4.79" and fmt_metric("meteor", float("nan")) == "–"


def test_library_metrics_like_thought2text():
    pytest.importorskip("nltk")
    pytest.importorskip("rouge")
    from b2l.text_eval import bleu_scores, ensure_nltk_data, meteor_scores, rouge_scores

    ensure_nltk_data()
    refs = ["A red apple on a wooden table.", "A red apple on a wooden table."]
    cands = ["A red apple on a wooden table.", "Several colorful balloons in the sky."]
    b1, b4 = bleu_scores(refs, cands, unigram=True), bleu_scores(refs, cands)
    r, m = rouge_scores(refs, cands), meteor_scores(refs, cands)
    assert b1[0] == pytest.approx(1.0) and b4[0] == pytest.approx(1.0) and b1[1] < 0.3 and b4[1] < 0.1
    assert r["rouge1"][0] == pytest.approx(1.0, abs=1e-6) and r["rougeL"][0] == pytest.approx(1.0, abs=1e-6) and r["rouge2"][1] == 0.0
    assert m[0] > 0.95 and m[1] < 0.3
