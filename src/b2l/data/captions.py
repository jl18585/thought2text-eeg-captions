"""Reference captions (stage 3, part 2): file layout and identity-checked loading."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

CAPTION_COLUMNS = ["cond_idx", "img_relpath", "concept", "caption", "source", "mentions_concept"]


def caption_paths(captions_dir: str | Path, name: str, part: str) -> Path:
    return Path(captions_dir) / f"{name}_{part}.csv"


def load_captions_checked(cfg: dict, part: str, manifest: pd.DataFrame) -> list[str]:
    """Captions as a list indexed by cond_idx, after checking that caption row i belongs to the image of
    EEG condition i (same check as for the CLIP features)."""
    path = caption_paths(cfg["paths"]["captions_dir"], cfg["captions"]["name"], part)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing — run scripts/stage3_make_captions.py first")
    cap = pd.read_csv(path, keep_default_na=False).sort_values("cond_idx").reset_index(drop=True)
    man = manifest.sort_values("cond_idx").reset_index(drop=True)
    if len(cap) != len(man):
        raise ValueError(f"{path}: {len(cap)} captions for {len(man)} conditions")
    if cap["cond_idx"].tolist() != man["cond_idx"].tolist():
        raise ValueError(f"{path}: cond_idx column differs from the manifest")
    if cap["img_relpath"].tolist() != man["img_relpath"].tolist():
        bad = next(i for i, (a, b) in enumerate(zip(cap["img_relpath"], man["img_relpath"])) if a != b)
        raise ValueError(f"{path}: caption order differs from the manifest (first mismatch at row {bad})")
    empty = int((cap["caption"].str.strip() == "").sum())
    if empty:
        raise ValueError(f"{path}: {empty} empty captions")
    return cap["caption"].tolist()
