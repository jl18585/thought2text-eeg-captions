"""Readers for the THINGS-EEG2 files (preprocessed EEG dicts, image folders, image_metadata.npy).

Ordering convention (THINGS-EEG2 OSF wiki): index i of the preprocessed EEG array corresponds to the
i-th image when concept folders (00001_aardvark, 00002_abacus, ...) and the image files inside each
folder are sorted. Stage 1 builds the explicit table and checks everything that can be checked from files.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

IMG_EXTS = {".jpg", ".jpeg", ".png"}
_CONCEPT_RE = re.compile(r"^(\d+)_(.+)$")


def load_eeg_dict(path: str | Path) -> dict:
    """Load a preprocessed EEG .npy. Returns a dict with at least 'preprocessed_eeg_data'."""
    obj = np.load(path, allow_pickle=True)
    if isinstance(obj, np.ndarray) and obj.dtype == object and obj.shape == ():
        obj = obj.item()
    if isinstance(obj, np.ndarray):
        return {"preprocessed_eeg_data": obj}
    if not isinstance(obj, dict) or "preprocessed_eeg_data" not in obj:
        raise ValueError(f"{path}: expected a dict with key 'preprocessed_eeg_data', got {type(obj)}")
    return obj


@dataclass
class ImageRecord:
    partition: str      # training_images | test_images
    concept_idx: int    # 1-based number from folder prefix
    concept: str        # folder name, e.g. 00001_aardvark
    concept_name: str   # e.g. aardvark
    img_name: str       # e.g. aardvark_01b.jpg
    img_relpath: str    # e.g. training_images/00001_aardvark/aardvark_01b.jpg


def find_partition_dir(images_root: str | Path, partition: str, max_depth: int = 3) -> Path:
    """Find `partition` (training_images / test_images) at most `max_depth` levels under images_root."""
    root = Path(images_root)
    if not root.exists():
        raise FileNotFoundError(f"images_root does not exist: {root}")
    frontier = [root]
    for _ in range(max_depth + 1):
        nxt = []
        for d in frontier:
            if d.name == partition and d.is_dir():
                return d
            nxt.extend(sorted(p for p in d.iterdir() if p.is_dir()))
        frontier = nxt
    raise FileNotFoundError(f"Could not find '{partition}/' under {root} (searched {max_depth} levels)")


def list_partition_images(images_root: str | Path, partition: str) -> list[ImageRecord]:
    pdir = find_partition_dir(images_root, partition)
    records: list[ImageRecord] = []
    for cdir in sorted(p for p in pdir.iterdir() if p.is_dir()):
        m = _CONCEPT_RE.match(cdir.name)
        if not m:
            raise ValueError(f"Unexpected concept folder name: {cdir}")
        for f in sorted(p for p in cdir.iterdir() if p.suffix.lower() in IMG_EXTS):
            records.append(
                ImageRecord(
                    partition=partition,
                    concept_idx=int(m.group(1)),
                    concept=cdir.name,
                    concept_name=m.group(2),
                    img_name=f.name,
                    img_relpath=f"{partition}/{cdir.name}/{f.name}",
                )
            )
    return records


def load_image_metadata(path: str | Path) -> dict:
    """OSF image_metadata.npy -> dict with train/test concepts and file names."""
    obj = np.load(path, allow_pickle=True)
    if isinstance(obj, np.ndarray) and obj.dtype == object and obj.shape == ():
        obj = obj.item()
    need = ["train_img_concepts", "train_img_files", "test_img_concepts", "test_img_files"]
    missing = [k for k in need if k not in obj]
    if missing:
        raise ValueError(f"{path}: missing keys {missing}; found {list(obj)}")
    return {k: [str(x) for x in obj[k]] for k in need}
