"""Loaders shared by stage 4+ : averaged EEG + CLIP targets + fixed split, with identity checks."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import repo_path
from ..utils import load_json
from .preprocess import validate_split


def feature_paths(features_dir: str | Path, name: str, part: str) -> tuple[Path, Path]:
    d = Path(features_dir)
    return d / f"{name}_{part}.npy", d / f"{name}_{part}_files.txt"


def load_features_checked(cfg: dict, part: str, manifest: pd.DataFrame) -> np.ndarray:
    """Load CLIP features and assert row order == manifest order (EEG condition -> image -> feature row)."""
    fpath, lpath = feature_paths(cfg["paths"]["features_dir"], cfg["features"]["name"], part)
    if not fpath.exists():
        raise FileNotFoundError(f"{fpath} missing — run scripts/stage3_extract_clip.py first")
    feats = np.load(fpath).astype(np.float32)
    files = lpath.read_text().splitlines()
    expect = manifest.sort_values("feature_row")["img_relpath"].tolist()
    if files != expect:
        bad = next(i for i, (a, b) in enumerate(zip(files, expect)) if a != b) if len(files) == len(expect) else -1
        raise ValueError(f"{lpath}: feature row order differs from manifest (first mismatch at row {bad})")
    if feats.shape != (len(manifest), cfg["features"]["dim"]):
        raise ValueError(f"{fpath}: shape {feats.shape}, expected {(len(manifest), cfg['features']['dim'])}")
    if not np.isfinite(feats).all():
        raise ValueError(f"{fpath}: non-finite values")
    return feats[manifest["feature_row"].to_numpy()]


def load_alignment_data(cfg: dict, include_test: bool = False) -> dict:
    P = cfg["paths"]
    proc = Path(P["processed_dir"])
    man_tr = pd.read_csv(proc / "manifest_train.csv")
    eeg_tr = np.load(proc / "eeg_train_avg.npy", mmap_mode="r")
    if eeg_tr.shape[0] != len(man_tr):
        raise ValueError(f"EEG rows {eeg_tr.shape[0]} != manifest rows {len(man_tr)}")

    split = load_json(repo_path(cfg["split"]["split_file"]))
    errs = validate_split(split, len(man_tr), cfg["split"]["n_val"])
    if errs:
        raise ValueError(f"split file invalid: {errs}")

    feats_tr = load_features_checked(cfg, "train", man_tr)
    tr_idx, va_idx = np.asarray(split["train_idx"]), np.asarray(split["val_idx"])
    eeg_tr = np.asarray(eeg_tr, dtype=np.float32)

    if cfg["prepare"]["normalize"] == "channel_zscore":
        st = np.load(proc / "norm_stats.npz")
        eeg_tr = (eeg_tr - st["mean"][None, None, :, None]) / st["std"][None, None, :, None]

    out = {
        "train": (eeg_tr[tr_idx], feats_tr[tr_idx], tr_idx),
        "val": (eeg_tr[va_idx], feats_tr[va_idx], va_idx),
        "split_meta": {k: split[k] for k in ("seed", "mode", "n_train", "n_val", "train_hash", "val_hash")},
    }
    if include_test:
        man_te = pd.read_csv(proc / "manifest_test.csv")
        eeg_te = np.load(proc / "eeg_test_avg.npy").astype(np.float32)
        if cfg["prepare"]["normalize"] == "channel_zscore":
            eeg_te = (eeg_te - st["mean"][None, None, :, None]) / st["std"][None, None, :, None]
        out["test"] = (eeg_te, load_features_checked(cfg, "test", man_te), np.arange(len(man_te)))
    return out
