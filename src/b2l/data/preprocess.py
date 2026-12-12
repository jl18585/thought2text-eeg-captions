"""Stage 2: repetition averaging, model input format, and fixed train/val/test split."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from ..utils import load_json, now_str, save_json


def average_repetitions(x: np.ndarray, time_window: tuple[int, int] | None = None, chunk: int = 512) -> np.ndarray:
    """(N, R, C, T) -> (N, 1, C, T') float32 mean over repetitions, computed chunk by chunk."""
    if x.ndim != 4:
        raise ValueError(f"Expected 4-D EEG (N, R, C, T), got {x.shape}")
    t0, t1 = time_window if time_window else (0, x.shape[-1])
    if not (0 <= t0 < t1 <= x.shape[-1]):
        raise ValueError(f"Bad time window {time_window} for T={x.shape[-1]}")
    out = np.empty((x.shape[0], 1, x.shape[2], t1 - t0), dtype=np.float32)
    for i in range(0, x.shape[0], chunk):
        blk = np.asarray(x[i : i + chunk, :, :, t0:t1], dtype=np.float64)
        out[i : i + chunk, 0] = blk.mean(axis=1).astype(np.float32)
    return out


def _idx_hash(a: list[int]) -> str:
    return hashlib.sha256(np.asarray(a, dtype=np.int64).tobytes()).hexdigest()[:16]


def make_split(n_total: int, n_val: int, seed: int, mode: str = "condition",
               concept_ids: np.ndarray | None = None) -> dict:
    """Deterministic split of the original training partition into train / val indices.

    mode='condition': random conditions (midterm protocol).
    mode='concept'  : whole concepts go to val, so val concepts are unseen in train (zero-shot-like).
    """
    rng = np.random.default_rng(seed)
    if mode == "condition":
        perm = rng.permutation(n_total)
        val = np.sort(perm[:n_val])
    elif mode == "concept":
        if concept_ids is None or len(concept_ids) != n_total:
            raise ValueError("concept mode needs one concept id per condition")
        uniq = np.unique(concept_ids)
        per = np.bincount(np.searchsorted(uniq, concept_ids))
        if not np.all(per == per[0]) or n_val % per[0] != 0:
            raise ValueError(f"concept mode needs equal images per concept dividing n_val; got {set(per.tolist())}")
        n_val_c = n_val // int(per[0])
        val_c = rng.permutation(uniq)[:n_val_c]
        val = np.sort(np.flatnonzero(np.isin(concept_ids, val_c)))
    else:
        raise ValueError(f"Unknown split mode: {mode}")
    train = np.setdiff1d(np.arange(n_total), val)
    return {
        "seed": int(seed),
        "mode": mode,
        "n_total": int(n_total),
        "n_train": int(train.size),
        "n_val": int(val.size),
        "train_idx": train.tolist(),
        "val_idx": val.tolist(),
        "train_hash": _idx_hash(train.tolist()),
        "val_hash": _idx_hash(val.tolist()),
        "created": now_str(),
        "note": "Indices refer to rows of the original THINGS-EEG2 training partition (cond_idx in "
                "manifest_train.csv). The 200 test conditions are never part of this split.",
    }


def validate_split(split: dict, n_total: int, n_val: int) -> list[str]:
    errs = []
    tr, va = np.asarray(split["train_idx"]), np.asarray(split["val_idx"])
    if split["n_total"] != n_total:
        errs.append(f"n_total {split['n_total']} != {n_total}")
    if va.size != n_val:
        errs.append(f"n_val {va.size} != {n_val}")
    if np.intersect1d(tr, va).size:
        errs.append("train and val overlap")
    if np.union1d(tr, va).size != n_total or tr.min(initial=0) < 0 or max(tr.max(initial=0), va.max(initial=0)) >= n_total:
        errs.append("train ∪ val does not cover 0..n_total-1 exactly")
    if len(np.unique(tr)) != tr.size or len(np.unique(va)) != va.size:
        errs.append("duplicate indices")
    if _idx_hash(sorted(tr.tolist())) != split.get("train_hash") or _idx_hash(sorted(va.tolist())) != split.get("val_hash"):
        errs.append("index hash mismatch (file edited?)")
    return errs


def load_or_create_split(path: Path, n_total: int, n_val: int, seed: int, mode: str,
                         concept_ids: np.ndarray | None) -> tuple[dict, bool]:
    """Return (split, created_now). An existing file is validated, never silently regenerated."""
    if path.exists():
        split = load_json(path)
        if split["seed"] != seed or split["mode"] != mode:
            raise ValueError(f"{path} was made with seed={split['seed']} mode={split['mode']}, "
                             f"config asks seed={seed} mode={mode}")
        created = False
    else:
        split = make_split(n_total, n_val, seed, mode, concept_ids)
        save_json(split, path)
        created = True
    errs = validate_split(split, n_total, n_val)
    if errs:
        raise ValueError(f"Invalid split {path}: {errs}")
    return split, created


def channel_stats(x: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean/std over (samples, time) using only rows `idx` (train subset)."""
    sub = x[idx, 0].astype(np.float64)          # (n, C, T)
    mean = sub.mean(axis=(0, 2))
    std = sub.std(axis=(0, 2)) + 1e-8
    return mean.astype(np.float32), std.astype(np.float32)
