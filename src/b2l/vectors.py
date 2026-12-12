"""Vector cache: the fixed interface between M3/M4 (EEG encoder + alignment) and M5/M6 (captions, evaluation).

For one frozen EEG encoder the cache holds, for the train / val / test conditions of the protocol split:

    z_{split}    unit-length EEG vectors from the encoder (eval mode, averaged repetitions)
    img_{split}  unit-length target features of the pictures, in the space the encoder was aligned to
    cond_{split} cond_idx of every row (train/val: rows of the original training partition; test: 0..199)
    concept_{split} concept name of every row

and meta.json with the provenance needed to decide whether a cache may be reused: checkpoint hash, target
feature name, split hashes, EEG preparation, and validation-split retrieval / geometry numbers.

Who may read what:
    training of adapters          z_train, z_val, img_train, img_val
    EEG inference on the test set z_test (+ img_test ONLY as the declared candidate gallery for label retrieval)
    reference systems ("ref:")    img_test as input
    evaluation                    img_test for retrieval metrics
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .losses import embedding_stats, retrieval_metrics
from .utils import git_info, load_json, now_str, save_json, sha256_file

SPLITS = ("train", "val", "test")


def cache_dir(cfg: dict, name: str) -> Path:
    return Path(cfg["experiment"]["output_root"]) / "cache" / "b2t" / cfg["subject"] / name


def csls_matrix(sim: torch.Tensor, k: int = 10) -> torch.Tensor:
    """2*S - r_query - r_candidate, r = mean similarity to the k nearest items of the other side. The
    candidate term is computed from the queries in `sim`, i.e. from the whole evaluated batch."""
    kq, kc = min(int(k), sim.shape[1]), min(int(k), sim.shape[0])
    return 2.0 * sim - sim.topk(kq, dim=1).values.mean(1, keepdim=True) - sim.topk(kc, dim=0).values.mean(0, keepdim=True)


@torch.no_grad()
def geometry_report(z: torch.Tensor, y: torch.Tensor, csls_k: int = 10) -> dict:
    """Ranking AND geometry of EEG vectors z against their paired picture vectors y (both unit length, row i
    of z belongs to row i of y; the candidates are exactly the rows of y).

    Ranking:  top-1/5, MRR for raw cosine and for CSLS-corrected similarity.
    Geometry: cos_true (mean cosine to the own picture), pair_cos_eeg / pair_cos_img (mean cosine between
              different vectors of the same kind; close to 1 = collapsed), mean_norm_eeg (length of the mean
              vector), cos_to_img_mean (how close z is to the mean picture direction).
    The three kinds of statement are different things: ranking can be good while cos_true is low, and
    cos_true can be high for a collapsed predictor.
    """
    z, y = z.float(), y.float()
    sim = z @ y.t()
    raw = retrieval_metrics(z, y)
    rank_c = (csls_matrix(sim, csls_k) > csls_matrix(sim, csls_k).diag().unsqueeze(1)).sum(1) + 1
    mu_y = F.normalize(y.mean(0, keepdim=True), dim=-1)
    return {
        "n": int(z.shape[0]), "top1": raw["top1"], "top5": raw["top5"], "mrr": raw["mrr"],
        "median_rank": raw["median_rank"],
        "csls_k": int(csls_k), "csls_top1": float((rank_c <= 1).float().mean()),
        "csls_top5": float((rank_c <= 5).float().mean()), "csls_mrr": float((1.0 / rank_c.float()).mean()),
        "cos_true": float((z * y).sum(-1).mean()),
        "pair_cos_eeg": embedding_stats(z)["pair_cos"], "pair_cos_img": embedding_stats(y)["pair_cos"],
        "mean_norm_eeg": embedding_stats(z)["emb_mean_norm"], "mean_norm_img": embedding_stats(y)["emb_mean_norm"],
        "cos_to_img_mean": float((z @ mu_y.t()).mean()),
        "mean_predictor_cos_true": float((y @ mu_y.t()).mean()),
    }


def _load_encoder(ckpt_path: Path, dev: torch.device):
    """Stage-4 checkpoints (NICE-style recipe) and Gate-1 checkpoints of the temporal experiment (historical
    recipe) differ in layout; both are EEGAligner weights."""
    from .models import EEGAligner

    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    if "config" in ck:                                           # stage 4
        model = EEGAligner.from_config(ck["config"]["model"])
        info = {"format": "stage4", "features": ck["config"]["features"]["name"], "prepare": ck["config"]["prepare"],
                "route": ck.get("route"), "time_slice": None, "norm_stats": None}
    elif "model_config" in ck:                                   # gate 1 (feat/temporal-nvol-flow)
        model = EEGAligner.from_config(ck["model_config"])
        info = {"format": "gate1", "features": ck["target_feature"], "prepare": None, "route": "gate1",
                "time_slice": [int(t) for t in ck["time_slice"]], "norm_stats": ck.get("norm_stats"),
                "window": ck.get("window_name")}
    else:
        raise ValueError(f"{ckpt_path}: not a stage-4 or gate-1 encoder checkpoint")
    model.load_state_dict(ck["model"])
    info.update({"epoch": int(ck["epoch"]), "split": ck.get("split") or {}})
    return model.to(dev).eval(), info


def _prepare(eeg: np.ndarray, info: dict, cfg: dict, stats_file: Path) -> np.ndarray:
    """Apply the normalisation and time window the encoder was trained with (statistics from training data)."""
    x = np.asarray(eeg, dtype=np.float32)
    if info["format"] == "gate1":
        ns = info["norm_stats"]
        if ns is not None:
            x = (x - np.asarray(ns["mean"], np.float32)[None, None, :, None]) / np.asarray(ns["std"], np.float32)[None, None, :, None]
        t0, t1 = info["time_slice"]
        return np.ascontiguousarray(x[:, :, :, t0:t1])
    if info["prepare"]["normalize"] == "channel_zscore":
        st = np.load(stats_file)
        x = (x - st["mean"][None, None, :, None]) / st["std"][None, None, :, None]
    return x


@torch.no_grad()
def _embed(model, x: np.ndarray, dev: torch.device, bs: int = 512) -> np.ndarray:
    out = [model.embed(torch.from_numpy(np.ascontiguousarray(x[s: s + bs])).to(dev)).float().cpu() for s in range(0, len(x), bs)]
    return torch.cat(out).numpy()


def export_vectors(cfg: dict, name: str, ckpt_path: str | Path, device: str = "auto", force: bool = False) -> dict:
    """Write the vector cache `name` for one encoder checkpoint. Refuses to overwrite unless forced."""
    from .config import repo_path
    from .data.datasets import load_features_checked
    from .data.preprocess import validate_split

    ckpt_path = Path(ckpt_path)
    out = cache_dir(cfg, name)
    if (out / "meta.json").exists() and not force:
        raise FileExistsError(f"vector cache {out} exists; choose another name or pass force")
    dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))
    model, info = _load_encoder(ckpt_path, dev)

    proc = Path(cfg["paths"]["processed_dir"])
    man_tr = pd.read_csv(proc / "manifest_train.csv").sort_values("cond_idx").reset_index(drop=True)
    man_te = pd.read_csv(proc / "manifest_test.csv").sort_values("cond_idx").reset_index(drop=True)
    split = load_json(repo_path(cfg["split"]["split_file"]))
    errs = validate_split(split, len(man_tr), int(cfg["split"]["n_val"]))
    if errs:
        raise ValueError(f"split file invalid: {errs}")
    for k in ("train_hash", "val_hash"):
        if info["split"].get(k) and info["split"][k] != split[k]:
            raise ValueError(f"{ckpt_path}: encoder was trained on another split ({k} {info['split'][k]} != {split[k]}); "
                             "its training set may contain validation concepts of this protocol")
    if info["format"] == "stage4" and info["prepare"] != cfg["prepare"]:
        raise ValueError(f"{ckpt_path}: encoder used prepare={info['prepare']}, config says {cfg['prepare']}")

    def feats(part: str, man: pd.DataFrame) -> np.ndarray:
        """Target features of the encoder's own space, row order checked against the manifest, unit length."""
        from .data.datasets import feature_paths
        fpath, _ = feature_paths(cfg["paths"]["features_dir"], info["features"], part)
        dim = int(np.load(fpath, mmap_mode="r").shape[1])
        f = load_features_checked({**cfg, "features": {"name": info["features"], "dim": dim}}, part, man).astype(np.float32)
        return f / np.linalg.norm(f, axis=1, keepdims=True)

    eeg_tr = np.load(proc / "eeg_train_avg.npy", mmap_mode="r")
    eeg_te = np.load(proc / "eeg_test_avg.npy", mmap_mode="r")
    if eeg_tr.shape[0] != len(man_tr) or eeg_te.shape[0] != len(man_te):
        raise ValueError("EEG rows and manifest rows differ")
    tr_idx, va_idx = np.asarray(split["train_idx"]), np.asarray(split["val_idx"])
    stats = proc / "norm_stats.npz"
    f_tr = feats("train", man_tr)
    arrays = {
        "z_train": _embed(model, _prepare(np.asarray(eeg_tr)[tr_idx], info, cfg, stats), dev),
        "z_val": _embed(model, _prepare(np.asarray(eeg_tr)[va_idx], info, cfg, stats), dev),
        "z_test": _embed(model, _prepare(np.asarray(eeg_te), info, cfg, stats), dev),
        "img_train": f_tr[tr_idx], "img_val": f_tr[va_idx], "img_test": feats("test", man_te),
        "cond_train": man_tr["cond_idx"].to_numpy()[tr_idx], "cond_val": man_tr["cond_idx"].to_numpy()[va_idx],
        "cond_test": man_te["cond_idx"].to_numpy(),
        "concept_train": man_tr["concept_name"].to_numpy()[tr_idx].astype(str),
        "concept_val": man_tr["concept_name"].to_numpy()[va_idx].astype(str),
        "concept_test": man_te["concept_name"].to_numpy().astype(str),
    }
    if set(arrays["concept_train"]) & set(arrays["concept_val"]) and split["mode"] == "concept":
        raise ValueError("concept split, but training and validation share concepts")
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "vectors.npz", **arrays)
    val = geometry_report(torch.from_numpy(arrays["z_val"]), torch.from_numpy(arrays["img_val"]))
    meta = {
        "name": name, "subject": cfg["subject"], "encoder_checkpoint": str(ckpt_path),
        "encoder_checkpoint_sha256": sha256_file(ckpt_path), "encoder": {k: v for k, v in info.items() if k != "norm_stats"},
        "features": info["features"], "dim": int(arrays["z_train"].shape[1]),
        "split": {k: split[k] for k in ("seed", "mode", "n_train", "n_val", "train_hash", "val_hash")},
        "n": {s: int(arrays[f"z_{s}"].shape[0]) for s in SPLITS},
        "val_geometry": val,
        "test_note": "test vectors are stored but no test metric is computed here; see the evaluation ledger",
        "vectors_sha256": sha256_file(out / "vectors.npz"), "git": git_info(), "created": now_str(),
    }
    save_json(meta, out / "meta.json")
    return meta


class VectorCache:
    """Lazy reader. Only the arrays that are asked for are loaded, so a training job never touches test rows."""

    def __init__(self, cfg: dict, name: str):
        self.dir = cache_dir(cfg, name)
        if not (self.dir / "meta.json").exists():
            raise FileNotFoundError(f"vector cache {self.dir} missing — run scripts/b2t.py vectors first")
        self.name, self.meta = name, load_json(self.dir / "meta.json")
        self._npz = np.load(self.dir / "vectors.npz", allow_pickle=False)
        self.loaded: set[str] = set()

    def get(self, key: str) -> np.ndarray:
        self.loaded.add(key)
        return self._npz[key]

    def check_split(self, cfg: dict) -> None:
        from .config import repo_path
        split = load_json(repo_path(cfg["split"]["split_file"]))
        for k in ("train_hash", "val_hash"):
            if self.meta["split"][k] != split[k]:
                raise ValueError(f"vector cache {self.name} was built for another split ({k})")
