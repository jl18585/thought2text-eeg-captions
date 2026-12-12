import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from b2l.eval_report import analyze_run, compare_runs, comparison_markdown, errors_markdown, write_run_files  # noqa: E402
from b2l.retrieval_stats import (bootstrap_ci, chance_levels, mcnemar_exact, null_summary, paired_bootstrap_diff,  # noqa: E402
                                 permutation_null, rank_matrix, rank_metrics, shift_curve)


def _unit(a):
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def _fake(n=60, d=32, noise=1.0, seed=0):
    rng = np.random.default_rng(seed)
    y = _unit(rng.standard_normal((n, d)))
    z = _unit(y + noise * rng.standard_normal((n, d)))
    man = pd.DataFrame({"cond_idx": np.arange(n), "concept_name": [f"c{i}" for i in range(n)],
                        "img_relpath": [f"test_images/{i:05d}_c{i}/c{i}_01b.jpg" for i in range(n)]})
    return z, y, man


def test_rank_matrix_matches_strict_count():
    sim = np.random.default_rng(1).standard_normal((30, 30))
    R = rank_matrix(sim)
    strict = 1 + (sim > np.diag(sim)[:, None]).sum(axis=1)
    assert np.array_equal(R[np.arange(30), np.arange(30)], strict)
    assert sorted(R[0]) == list(range(1, 31))


def test_rank_metrics_and_chance():
    m = rank_metrics(np.array([1, 2, 6, 11]), ks=(1, 3, 5, 10))
    assert m["top1"] == 0.25 and m["top3"] == 0.5 and m["top5"] == 0.5 and m["top10"] == 0.75
    assert m["mrr"] == pytest.approx((1 + 1 / 2 + 1 / 6 + 1 / 11) / 4) and m["median_rank"] == 4.0
    ch = chance_levels(200)
    assert ch["top1"] == 0.005 and ch["top5"] == 0.025 and ch["median_rank"] == 100.5


def test_bootstrap_ci_brackets_mean():
    v = (np.random.default_rng(2).random(200) < 0.13).astype(float)
    lo, hi = bootstrap_ci(v, 2000, seed=3)
    assert lo <= v.mean() <= hi and 0.03 < hi - lo < 0.15
    assert bootstrap_ci(v, 2000, seed=3) == [lo, hi]            # deterministic


def test_null_controls_detect_real_pairing():
    z, y, _ = _fake(noise=0.1)
    R = rank_matrix(z @ y.T)
    obs = rank_metrics(R[np.arange(60), np.arange(60)])
    null = permutation_null(R, (1, 5), n_perm=2000, seed=4)
    s = null_summary(null["top1"], obs["top1"])
    assert obs["top1"] > 0.5 and s["mean"] == pytest.approx(1 / 60, abs=0.01) and s["p_value"] < 0.01
    curve = shift_curve(R, 1)
    assert curve[0] == obs["top1"] and curve[1:].max() < 0.2 and len(curve) == 60
    # a table that is off by 3 rows shows up as a peak at shift 3 instead of 0
    R_off = rank_matrix(np.roll(z, 3, axis=0) @ y.T)
    assert int(np.argmax(shift_curve(R_off, 1))) == 60 - 3


def test_mcnemar_and_paired_bootstrap():
    a = np.array([1] * 30 + [0] * 70, bool)
    b = np.array([1] * 10 + [0] * 90, bool)
    mc = mcnemar_exact(a, b)
    assert (mc["a_only_correct"], mc["b_only_correct"], mc["both_correct"]) == (20, 0, 10) and mc["p_value"] < 1e-4
    assert mcnemar_exact(a, a)["p_value"] == 1.0
    d = paired_bootstrap_diff(a, b, 2000, seed=5)
    assert d["mean_diff"] == pytest.approx(0.2) and d["ci95"][0] > 0.1


def test_analyze_write_and_compare(tmp_path):
    z, y, man = _fake(noise=0.8, seed=6)
    good, df_g, sim = analyze_run(z, y, man, n_boot=500, n_perm=500)
    zb, _, _ = _fake(noise=5.0, seed=7)
    bad, df_b, _ = analyze_run(zb, y, man, n_boot=500, n_perm=500)
    m = good["metrics"]
    assert m["top1"] > bad["metrics"]["top1"] and good["ci95"]["top1"][0] <= m["top1"] <= good["ci95"]["top1"][1]
    assert good["controls"]["cyclic_shift"]["top1"]["observed_is_strict_max"]
    assert good["controls"]["shuffled_pairing"]["top1"]["p_value"] < 0.01
    assert len(good["controls"]["cyclic_shift"]["top1"]["curve"]) == 60
    assert list(df_g["rank"]) == list(1 + (sim > np.diag(sim)[:, None]).sum(axis=1))
    hit = df_g[df_g["rank"] == 1].iloc[0]
    assert hit["pred1_concept"] == hit["concept"] and hit["margin"] > 0 and hit["correct_top1"] == 1

    for s, name in ((good, "a_run"), (bad, "b_run")):
        s.update(checkpoint_epoch=7)
        s["controls"]["untrained_model"] = {"top1": 0.0, "top5": 0.05}
    write_run_files(tmp_path / "a_run", "a_run", good, df_g, sim)
    assert {p.name for p in (tmp_path / "a_run").iterdir()} == {"test_summary.json", "test_ranks.csv",
                                                              "test_similarity.csv", "test_errors.md"}
    simcsv = pd.read_csv(tmp_path / "a_run/test_similarity.csv", index_col=0)
    assert simcsv.shape == (60, 60) and abs(simcsv.iloc[3, 5] - sim[3, 5]) < 1e-4
    assert "Most confident errors" in errors_markdown("a_run", df_g)

    runs = {"a_run": {"summary": good, "df": df_g}, "b_run": {"summary": bad, "df": df_b}}
    comp = compare_runs(runs, n_boot=500)
    p = comp["pairs"][0]
    assert p["top1"]["mean_diff"] > 0 and p["top1"]["mcnemar"]["a_only_correct"] > p["top1"]["mcnemar"]["b_only_correct"]
    md = comparison_markdown("t", "sub-01", runs, comp, "ref")
    assert "Paired comparison" in md and "a_run vs b_run" in md and "chance" in md


def test_analyze_small_n():
    z, y, man = _fake(n=4, noise=0.5, seed=8)          # smoke-test size: fewer candidates than k
    s, df, _ = analyze_run(z, y, man, n_boot=100, n_perm=100)
    assert s["metrics"]["top5"] == 1.0 and "pred4_concept" in df and "pred5_concept" not in df
    assert "Near misses" in errors_markdown("x", df)
