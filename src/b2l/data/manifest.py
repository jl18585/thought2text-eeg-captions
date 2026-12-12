"""Stage 1: data preparation and identity audit.

Builds the explicit table  EEG condition -> image ID -> CLIP feature row  for the train and test
partitions, and records every check in an audit report. Any FAIL stops the pipeline.
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from ..utils import load_json, now_str, sha256_file
from .things_eeg2 import list_partition_images, load_eeg_dict, load_image_metadata

PASS, FAIL, WARN, SKIP = "PASS", "FAIL", "WARN", "SKIP"


class Audit:
    def __init__(self) -> None:
        self.checks: list[dict] = []
        self.info: dict = {}

    def add(self, name: str, status: str, detail: str = "") -> None:
        self.checks.append({"check": name, "status": status, "detail": detail})

    def expect(self, name: str, cond: bool, detail: str = "", warn_only: bool = False) -> bool:
        self.add(name, PASS if cond else (WARN if warn_only else FAIL), detail)
        return cond

    @property
    def ok(self) -> bool:
        return all(c["status"] != FAIL for c in self.checks)

    def summary(self) -> dict:
        out = {s: 0 for s in (PASS, FAIL, WARN, SKIP)}
        for c in self.checks:
            out[c["status"]] += 1
        return out


# ----------------------------------------------------------------------------- EEG checks
def _chunked_stats(x: np.ndarray, chunk: int = 512) -> dict:
    """Finite check + mean/std + duplicate-condition detection, without large temporaries."""
    n_nonfinite = 0
    s = 0.0
    ss = 0.0
    count = 0
    hashes = []
    for i in range(0, x.shape[0], chunk):
        blk = np.asarray(x[i : i + chunk])
        fin = np.isfinite(blk)
        n_nonfinite += int(blk.size - fin.sum())
        b64 = blk.astype(np.float64)
        s += float(b64[fin].sum())
        ss += float((b64[fin] ** 2).sum())
        count += int(fin.sum())
        for row in blk:
            hashes.append(hashlib.sha1(np.ascontiguousarray(row).tobytes()).hexdigest())
    mean = s / max(count, 1)
    std = float(np.sqrt(max(ss / max(count, 1) - mean**2, 0.0)))
    n_dup = len(hashes) - len(set(hashes))
    return {"n_nonfinite": n_nonfinite, "mean": mean, "std": std, "n_duplicate_conditions": n_dup}


def audit_eeg(audit: Audit, path: Path, part: str, n_cond: int, n_rep: int, n_ch: int, n_t: int) -> dict:
    meta: dict = {"path": str(path)}
    if not audit.expect(f"[{part}] EEG file exists", path.exists(), str(path)):
        return meta
    d = load_eeg_dict(path)
    x = d["preprocessed_eeg_data"]
    meta.update(keys=sorted(d.keys()), shape=list(x.shape), dtype=str(x.dtype))
    audit.expect(
        f"[{part}] EEG shape == ({n_cond}, {n_rep}, {n_ch}, {n_t})",
        tuple(x.shape) == (n_cond, n_rep, n_ch, n_t),
        f"got {tuple(x.shape)}",
    )
    st = _chunked_stats(x)
    meta.update(st)
    audit.expect(f"[{part}] all EEG values finite", st["n_nonfinite"] == 0, f"non-finite = {st['n_nonfinite']}")
    audit.expect(
        f"[{part}] no duplicated EEG conditions",
        st["n_duplicate_conditions"] == 0,
        f"duplicates = {st['n_duplicate_conditions']}",
    )
    if "ch_names" in d:
        ch = [str(c) for c in d["ch_names"]]
        meta["ch_names"] = ch
        audit.expect(f"[{part}] ch_names length == {n_ch}", len(ch) == n_ch, f"got {len(ch)}")
    else:
        audit.add(f"[{part}] ch_names present", WARN, "key 'ch_names' not in file")
    if "times" in d:
        t = np.asarray(d["times"], dtype=float)
        meta["times"] = {"n": int(t.size), "first_s": float(t[0]), "last_s": float(t[-1])}
        if t.size > 1:
            meta["times"]["sfreq_hz"] = float(round(1.0 / np.median(np.diff(t)), 3))
        n_pre = int((t < -1e-9).sum())
        if t.size == n_t:
            audit.add(f"[{part}] times length == {n_t}", PASS, f"window {t[0]:.3f}s .. {t[-1]:.3f}s")
            audit.expect(
                f"[{part}] epoch starts at/after stimulus onset",
                n_pre == 0,
                f"{n_pre} pre-stimulus samples are part of the model input",
                warn_only=True,
            )
        elif t.size - n_pre == n_t:
            # Known for this release: `times` lists the full epoch, the data array has the baseline cropped.
            meta["times"]["inferred_data_window_s"] = [float(t[n_pre]), float(t[-1])]
            audit.add(
                f"[{part}] times length == {n_t}",
                WARN,
                f"file lists {t.size} time points ({t[0]:.3f}..{t[-1]:.3f} s) but the data has {n_t}; this matches "
                f"the {n_pre} pre-stimulus samples having been cropped, so the data is taken to cover "
                f"{t[n_pre]:.3f}..{t[-1]:.3f} s (inferred from counts, not stored in the file)",
            )
        else:
            audit.add(f"[{part}] times length == {n_t}", FAIL,
                      f"got {t.size} time points ({n_pre} pre-stimulus); cannot be reconciled with {n_t} samples")
    else:
        audit.add(f"[{part}] times present", WARN, "key 'times' not in file")
    del d, x
    return meta


def audit_checksums(audit: Audit, files: dict[str, Path], checksum_file: Path, skip_hash: bool) -> dict:
    out: dict = {}
    if skip_hash:
        audit.add("SHA-256 of EEG files", SKIP, "--skip-hash")
        return out
    expected = load_json(checksum_file) if checksum_file.exists() else {}
    for name, p in files.items():
        if not p.exists():
            continue
        h = sha256_file(p)
        out[name] = h
        if p.name in expected:
            audit.expect(f"SHA-256 matches source: {p.name}", h == expected[p.name], h)
        else:
            audit.add(f"SHA-256 recorded: {p.name}", WARN if not expected else SKIP,
                      f"{h} (no expected hash; run scripts/setup/fetch_hf_checksums.py)")
    return out


# ----------------------------------------------------------------------------- image checks
def audit_images(audit: Audit, images_root: Path, exp: dict, meta_path: Path | None):
    tr = list_partition_images(images_root, "training_images")
    te = list_partition_images(images_root, "test_images")
    n_tr_c, k_tr = exp["n_train_concepts"], exp["imgs_per_train_concept"]
    n_te_c, k_te = exp["n_test_concepts"], exp.get("imgs_per_test_concept", 1)

    audit.expect("[train] #images == n_train", len(tr) == exp["n_train"], f"got {len(tr)}")
    audit.expect("[test] #images == n_test", len(te) == exp["n_test"], f"got {len(te)}")

    for part, recs, n_c, k in (("train", tr, n_tr_c, k_tr), ("test", te, n_te_c, k_te)):
        concepts = pd.Series([r.concept for r in recs])
        counts = concepts.value_counts()
        audit.expect(f"[{part}] #concepts == {n_c}", counts.size == n_c, f"got {counts.size}")
        audit.expect(f"[{part}] exactly {k} image(s) per concept", bool((counts == k).all()),
                     f"min {counts.min() if len(counts) else 0}, max {counts.max() if len(counts) else 0}")
        idx = sorted({r.concept_idx for r in recs})
        audit.expect(f"[{part}] concept numbers are 1..{n_c} and contiguous", idx == list(range(1, n_c + 1)),
                     f"first {idx[:3]}, last {idx[-3:]}")
        bad = [r.img_relpath for r in recs if not r.img_name.startswith(r.concept_name + "_")]
        audit.expect(f"[{part}] file name prefix matches its concept", not bad, f"{len(bad)} mismatches, e.g. {bad[:3]}")
        dup = len(recs) - len({r.img_name for r in recs})
        audit.expect(f"[{part}] no duplicated image file names", dup == 0, f"duplicates = {dup}")
        # sorted-order convention: concept blocks must be monotonically non-decreasing
        order = [r.concept_idx for r in recs]
        audit.expect(f"[{part}] images are grouped by concept in ascending order",
                     all(a <= b for a, b in zip(order, order[1:])))

    overlap = {r.concept_name for r in tr} & {r.concept_name for r in te}
    audit.expect("train/test concepts are disjoint (zero-shot test)", not overlap,
                 f"{len(overlap)} shared, e.g. {sorted(overlap)[:5]}")

    meta_info = {"used": False}
    if meta_path is not None and meta_path.exists():
        md = load_image_metadata(meta_path)
        meta_info = {"used": True, "path": str(meta_path)}
        for part, recs, ck, fk in (("train", tr, "train_img_concepts", "train_img_files"),
                                   ("test", te, "test_img_concepts", "test_img_files")):
            same_len = len(md[fk]) == len(recs)
            mism = [i for i, r in enumerate(recs) if i >= len(md[fk])
                    or md[fk][i] != r.img_name or md[ck][i] != r.concept]
            audit.expect(f"[{part}] folder order == official image_metadata.npy order",
                         same_len and not mism,
                         f"len {len(recs)} vs {len(md[fk])}; first mismatches at {mism[:5]}")
    else:
        audit.add("official image_metadata.npy cross-check", WARN,
                  "image_metadata.npy not found; image order relies on sorted folder names only")
    return tr, te, meta_info


# ----------------------------------------------------------------------------- main entry
def build_manifest(cfg: dict, skip_hash: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, Audit]:
    P, E = cfg["paths"], cfg["expected"]
    audit = Audit()
    audit.info["created"] = now_str()
    audit.info["subject"] = cfg["subject"]

    eeg_dir = Path(P["eeg_dir"])
    f_tr, f_te = eeg_dir / P["eeg_train_file"], eeg_dir / P["eeg_test_file"]

    audit.info["eeg_train"] = audit_eeg(audit, f_tr, "train", E["n_train"], E["train_reps"], E["n_channels"], E["n_times"])
    audit.info["eeg_test"] = audit_eeg(audit, f_te, "test", E["n_test"], E["test_reps"], E["n_channels"], E["n_times"])
    audit.info["sha256"] = audit_checksums(audit, {"train": f_tr, "test": f_te}, Path(P["checksums"]), skip_hash)

    tr_ch = audit.info["eeg_train"].get("ch_names")
    te_ch = audit.info["eeg_test"].get("ch_names")
    if tr_ch and te_ch:
        audit.expect("train/test use identical channel order", tr_ch == te_ch)

    meta_path = Path(P["image_metadata"]) if P.get("image_metadata") else None
    tr, te, meta_info = audit_images(audit, Path(P["images_root"]), E, meta_path)
    audit.info["image_metadata"] = meta_info

    audit.add(
        "EEG condition i <-> i-th sorted image (dataset convention)",
        WARN,
        "Preprocessed EEG files carry no per-condition image IDs; the mapping follows the THINGS-EEG2 "
        "convention (OSF wiki). It is verified empirically later by the stage-5 shuffled/shift control.",
    )

    def to_df(recs, split, n_rep):
        df = pd.DataFrame([asdict(r) for r in recs])
        df.insert(0, "split", split)
        df.insert(1, "cond_idx", np.arange(len(df)))
        df["feature_row"] = df["cond_idx"]   # stage 3 writes CLIP rows in exactly this order
        df["eeg_reps"] = n_rep
        return df

    df_tr = to_df(tr, "train", E["train_reps"])
    df_te = to_df(te, "test", E["test_reps"])
    return df_tr, df_te, audit


def audit_to_markdown(audit: Audit) -> str:
    s = audit.summary()
    lines = [
        f"# Stage 1 audit — {audit.info.get('subject')}",
        "",
        f"Created: {audit.info.get('created')}  ",
        f"Result: **{'OK' if audit.ok else 'FAILED'}** — "
        f"{s[PASS]} pass, {s[FAIL]} fail, {s[WARN]} warn, {s[SKIP]} skip",
        "",
        "| Status | Check | Detail |",
        "|---|---|---|",
    ]
    icon = {PASS: "✅", FAIL: "❌", WARN: "⚠️", SKIP: "⏭️"}
    for c in audit.checks:
        detail = str(c["detail"]).replace("|", "\\|")
        lines.append(f"| {icon[c['status']]} {c['status']} | {c['check']} | {detail} |")
    for part in ("eeg_train", "eeg_test"):
        m = audit.info.get(part, {})
        if m:
            lines += ["", f"**{part}**: shape {m.get('shape')}, dtype {m.get('dtype')}, "
                          f"mean {m.get('mean', float('nan')):.4g}, std {m.get('std', float('nan')):.4g}, "
                          f"times {m.get('times')}"]
    return "\n".join(lines) + "\n"
