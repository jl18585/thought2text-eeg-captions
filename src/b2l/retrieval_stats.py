"""NumPy-only statistics for N-way retrieval: ranks, top-k, confidence intervals, null controls, paired tests.

`sim` is always an (n_queries x n_candidates) score matrix where candidate i is the correct one for query i.
"""
from __future__ import annotations

import math

import numpy as np


def rank_matrix(sim: np.ndarray) -> np.ndarray:
    """R[i, j] = position (1 = best) of candidate j in query i's ranking."""
    n, m = sim.shape
    order = np.argsort(-sim, axis=1, kind="stable")
    R = np.empty((n, m), dtype=np.int64)
    R[np.arange(n)[:, None], order] = np.arange(1, m + 1)[None, :]
    return R


def rank_metrics(rank: np.ndarray, ks=(1, 3, 5, 10)) -> dict:
    rank = np.asarray(rank)
    out = {f"top{k}": float((rank <= k).mean()) for k in ks}
    out["mrr"] = float((1.0 / rank).mean())
    out["median_rank"] = float(np.median(rank))
    out["mean_rank"] = float(rank.mean())
    return out


def chance_levels(n_candidates: int, ks=(1, 3, 5, 10)) -> dict:
    out = {f"top{k}": min(1.0, k / n_candidates) for k in ks}
    out["mrr"] = float((1.0 / np.arange(1, n_candidates + 1)).mean())
    out["median_rank"] = (n_candidates + 1) / 2
    return out


def bootstrap_ci(values: np.ndarray, n_boot: int = 10000, seed: int = 0, alpha: float = 0.05) -> list[float]:
    """Percentile bootstrap CI of the mean of per-query values (queries resampled, candidate set fixed)."""
    v = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    means = v[idx].mean(axis=1)
    return [float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))]


def permutation_null(R: np.ndarray, ks=(1, 3, 5, 10), n_perm: int = 10000, seed: int = 0) -> dict:
    """Null distribution when the query->image pairing is shuffled (same scores, random 'correct' image)."""
    n = R.shape[0]
    rng = np.random.default_rng(seed)
    perms = np.argsort(rng.random((n_perm, n)), axis=1)
    ranks = R[np.arange(n)[None, :], perms]                      # (n_perm, n)
    out = {f"top{k}": (ranks <= k).mean(axis=1) for k in ks}
    out["mrr"] = (1.0 / ranks).mean(axis=1)
    return out


def null_summary(null_values: np.ndarray, observed: float) -> dict:
    nv = np.asarray(null_values)
    return {
        "mean": float(nv.mean()), "p95": float(np.quantile(nv, 0.95)), "max": float(nv.max()),
        "p_value": float((1 + (nv >= observed).sum()) / (nv.size + 1)),      # one-sided, never exactly 0
    }


def shift_curve(R: np.ndarray, k: int = 1) -> np.ndarray:
    """Top-k accuracy when query i is scored against image (i + s) mod N, for every shift s.

    s = 0 is the real pairing. If the EEG->image table were off by a constant offset, another s would peak.
    """
    n = R.shape[0]
    i = np.arange(n)
    return np.array([(R[i, (i + s) % n] <= k).mean() for s in range(n)])


def mcnemar_exact(a_correct: np.ndarray, b_correct: np.ndarray) -> dict:
    """Exact two-sided McNemar test on paired correct/incorrect outcomes of two models."""
    a, b = np.asarray(a_correct, bool), np.asarray(b_correct, bool)
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    n = n10 + n01
    if n == 0:
        p = 1.0
    else:
        k = min(n10, n01)
        p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2.0**n)
    return {"a_only_correct": n10, "b_only_correct": n01, "both_correct": int((a & b).sum()),
            "both_wrong": int((~a & ~b).sum()), "p_value": float(p)}


def paired_bootstrap_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 0) -> dict:
    """Mean of (a - b) over queries with a percentile bootstrap CI (same resampled queries for both models)."""
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    lo, hi = bootstrap_ci(d, n_boot, seed)
    return {"mean_diff": float(d.mean()), "ci95": [lo, hi]}
