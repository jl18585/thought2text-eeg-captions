"""Core engine for Direction 1 validation experiments (Gate 1 & Gate 2).

Gate 1: Temporal-Hierarchical Neural Visibility Matrix (EEG time windows x CLIP visual layers).
        Strictly uses train + unseen-concept validation split (never touches the 200 test conditions).
        Supports dynamic 4-trial subset averaging on training EEG + train-only channel z-scoring +
        SoftCLIP contrastive alignment + learnable temperature + CSLS hubness correction.

Gate 2: Conditional Rectified Flow (Flow Matching) manifold bridge vs. deterministic MapHead (detach=True)
        vs. Raw / Recentered contrastive vectors.
"""
from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .config import dump_config, repo_path
from .data.datasets import load_features_checked
from .data.preprocess import validate_split
from .data.things_eeg2 import load_eeg_dict
from .losses import (
    csls_similarity,
    embedding_stats,
    hubness_gini,
    mapping_loss,
    retrieval_metrics_from_sim,
    soft_contrastive_loss,
    symmetric_contrastive_loss,
)
from .models import ConditionalFlowPrior, EEGAligner, MapHead, VisualNVOLBridge
from .retrieval_stats import bootstrap_ci, paired_bootstrap_diff
from .training_utils import EarlyStopper, lr_factor
from .utils import get_logger, git_info, load_json, now_str, save_json, set_seed


def pick_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _atomic_save(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fieldnames: list[str] = []
    seen: set[str] = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                fieldnames.append(k)
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


# ----------------------------------------------------------------------------------------------------------
# EEG loading with optional raw 4-trial dynamic subset averaging + train-only channel z-scoring
# ----------------------------------------------------------------------------------------------------------
def load_train_val_eeg(
    cfg: dict,
    use_raw_trials: bool = True,
    channel_zscore: bool = True,
    channel_names: list[str] | None = None,
) -> dict:
    """Load training and validation EEG for the configured split (never touches the test split).

    If raw 4-trial training EEG exists and `use_raw_trials=True`, returns `x_tr_trials` with shape
    (N_tr, R, C, T) for dynamic random subset trial averaging during training, alongside 4-trial averaged
    `x_tr_avg` and `x_va_avg` of shape (N, 1, C, T).
    """
    P = cfg["paths"]
    proc = Path(P["processed_dir"])
    man_tr = pd.read_csv(proc / "manifest_train.csv")
    split = load_json(repo_path(cfg["split"]["split_file"]))
    errs = validate_split(split, len(man_tr), int(cfg["split"]["n_val"]))
    if errs:
        raise ValueError(f"Invalid split: {errs}")
    tr_idx = np.asarray(split["train_idx"], dtype=np.int64)
    va_idx = np.asarray(split["val_idx"], dtype=np.int64)

    ch_idx = None
    all_ch_names = None
    raw_path = Path(P["eeg_dir"]) / P["eeg_train_file"] if ("eeg_dir" in P and "eeg_train_file" in P) else Path("/nonexistent")
    x_tr_trials = None
    if use_raw_trials and raw_path.exists():
        d = load_eeg_dict(raw_path)
        raw = np.asarray(d["preprocessed_eeg_data"], dtype=np.float32)  # (N, R, C, T)
        all_ch_names = [str(c) for c in d.get("ch_names", [])] or None
        if raw.shape[0] != len(man_tr):
            raise ValueError(f"Raw EEG rows {raw.shape[0]} != manifest {len(man_tr)}")
        if channel_names and all_ch_names:
            name_to_i = {c.upper(): i for i, c in enumerate(all_ch_names)}
            ch_idx = np.array([name_to_i[c.upper()] for c in channel_names], dtype=np.int64)
            raw = raw[:, :, ch_idx, :]
        x_tr_trials = raw[tr_idx]                                       # (N_tr, R, C, T)
        x_tr_avg = x_tr_trials.mean(axis=1, keepdims=True)              # (N_tr, 1, C, T)
        x_va_avg = raw[va_idx].mean(axis=1, keepdims=True)              # (N_va, 1, C, T)
        del raw
    else:
        avg = np.asarray(np.load(proc / "eeg_train_avg.npy"), dtype=np.float32)
        if avg.shape[0] != len(man_tr):
            raise ValueError(f"Averaged EEG rows {avg.shape[0]} != manifest {len(man_tr)}")
        x_tr_avg = avg[tr_idx]
        x_va_avg = avg[va_idx]
        del avg

    norm_stats = None
    if channel_zscore:
        # Compute channel statistics strictly on training split only
        mean = x_tr_avg[:, 0].astype(np.float64).mean(axis=(0, 2)).astype(np.float32)
        std = (x_tr_avg[:, 0].astype(np.float64).std(axis=(0, 2)) + 1e-8).astype(np.float32)
        x_tr_avg = (x_tr_avg - mean[None, None, :, None]) / std[None, None, :, None]
        x_va_avg = (x_va_avg - mean[None, None, :, None]) / std[None, None, :, None]
        if x_tr_trials is not None:
            x_tr_trials = (x_tr_trials - mean[None, None, :, None]) / std[None, None, :, None]
        norm_stats = {"mean": mean, "std": std}

    return {
        "x_tr_avg": x_tr_avg,
        "x_va_avg": x_va_avg,
        "x_tr_trials": x_tr_trials,
        "tr_idx": tr_idx,
        "va_idx": va_idx,
        "manifest_train": man_tr,
        "split_meta": {k: split[k] for k in ("seed", "mode", "n_train", "n_val", "train_hash", "val_hash")},
        "norm_stats": norm_stats,
        "ch_names": channel_names or all_ch_names,
    }


def load_named_features(cfg: dict, feature_name: str, manifest: pd.DataFrame, part: str = "train") -> np.ndarray:
    """Load arbitrary extracted feature matrix `<feature_name>_{part}.npy` with manifest row-order check."""
    feat_path = Path(cfg["paths"]["features_dir"]) / f"{feature_name}_{part}.npy"
    arr = np.load(feat_path, mmap_mode="r")
    dim = int(arr.shape[1])
    sub_cfg = {**cfg, "features": {"name": feature_name, "dim": dim}}
    return load_features_checked(sub_cfg, part, manifest)


def sample_trial_subset(x_trials: torch.Tensor, idx: torch.Tensor, gen: torch.Generator, min_reps: int = 1) -> torch.Tensor:
    """For each sample in batch `idx`, average a random non-empty subset of size m in [min_reps, R] of trials."""
    blk = x_trials[idx]  # (B, R, C, T)
    b, r = blk.shape[0], blk.shape[1]
    if r <= 1:
        return blk
    # Random subset size m per sample, and random permutation of trials per sample
    ms = torch.randint(min_reps, r + 1, (b, 1), generator=gen).to(blk.device)
    rand_scores = torch.rand((b, r), generator=gen).to(blk.device)
    order = rand_scores.argsort(dim=1)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(r, device=blk.device).unsqueeze(0).expand(b, r))
    mask = (rank < ms).to(blk.dtype)  # (B, R)
    weights = mask / mask.sum(dim=1, keepdim=True).clamp(min=1.0)
    return (blk * weights[:, :, None, None]).sum(dim=1, keepdim=True)


# ----------------------------------------------------------------------------------------------------------
# Gate 1: Single (window, target) training + evaluation + full matrix runner
# ----------------------------------------------------------------------------------------------------------
@torch.no_grad()
def evaluate_retrieval_full(
    model: EEGAligner,
    x: torch.Tensor,
    y_unit: torch.Tensor,
    batch_size: int,
    csls_k: int = 10,
) -> tuple[dict, torch.Tensor, np.ndarray]:
    """Evaluate raw and CSLS retrieval + hubness + embedding spread."""
    model.eval()
    zs = [model.embed(x[i : i + batch_size]) for i in range(0, x.size(0), batch_size)]
    z = torch.cat(zs, dim=0)
    sim = z @ y_unit.t()
    raw_m = retrieval_metrics_from_sim(sim)
    sim_csls = csls_similarity(sim, k=csls_k)
    csls_m = retrieval_metrics_from_sim(sim_csls)
    ranks_raw = ((sim > sim.diag().unsqueeze(1)).sum(dim=1) + 1).cpu().numpy()

    out = {
        "cos": float(sim.diag().mean().item()),
        "top1": raw_m["top1"],
        "top5": raw_m["top5"],
        "top10": raw_m["top10"],
        "mrr": raw_m["mrr"],
        "median_rank": raw_m["median_rank"],
        "csls_top1": csls_m["top1"],
        "csls_top5": csls_m["top5"],
        "csls_mrr": csls_m["mrr"],
        "hubness_gini_k5": hubness_gini(sim, k=5),
        "csls_hubness_gini_k5": hubness_gini(sim_csls, k=5),
    }
    out.update(embedding_stats(z))
    return out, z, ranks_raw


def _parse_window_spec(spec) -> tuple[tuple[int, int], dict | None]:
    """Parse Gate 1 window config: either legacy `[t0, t1]` or dict `{slice: [t0, t1], soft_prior: [p0, p1], ...}`."""
    if isinstance(spec, dict):
        t0, t1 = int(spec["slice"][0]), int(spec["slice"][1])
        soft_gate = None
        if spec.get("soft_prior") is not None:
            p0, p1 = int(spec["soft_prior"][0]), int(spec["soft_prior"][1])
            soft_gate = {
                "prior_slice": [p0 - t0, p1 - t0],
                "init_in": float(spec.get("init_in", 2.2)),
                "init_out": float(spec.get("init_out", -0.8)),
                "floor": float(spec.get("floor", 0.10)),
                "ramp": int(spec.get("ramp", 5)),
                "prior_weight": float(spec.get("prior_weight", 0.15)),
                "smooth_weight": float(spec.get("smooth_weight", 0.10)),
            }
        return (t0, t1), soft_gate
    return (int(spec[0]), int(spec[1])), None


def train_window_layer_cell(
    cfg: dict,
    eeg_pack: dict,
    window_name: str,
    time_slice: tuple[int, int],
    target_name: str,
    target_feat_name: str,
    out_dir: Path,
    ckpt_dir: Path,
    dev: torch.device,
    log,
    soft_gate: dict | None = None,
) -> dict:
    """Train one (time_window, visual_layer) contrastive encoder cell in Gate 1."""
    G1 = cfg["gate1"]
    Tcfg = G1["train"]
    Lcfg = G1["loss"]
    Mcfg = G1["model"]
    seed = int(cfg["experiment"]["seed"])
    set_seed(seed, bool(Tcfg.get("deterministic", True)))

    t0, t1 = int(time_slice[0]), int(time_slice[1])
    x_tr_avg = torch.from_numpy(np.ascontiguousarray(eeg_pack["x_tr_avg"][:, :, :, t0:t1])).to(dev)
    x_va_avg = torch.from_numpy(np.ascontiguousarray(eeg_pack["x_va_avg"][:, :, :, t0:t1])).to(dev)
    x_tr_trials = (
        torch.from_numpy(np.ascontiguousarray(eeg_pack["x_tr_trials"][:, :, :, t0:t1])).to(dev)
        if eeg_pack["x_tr_trials"] is not None
        else None
    )

    feats_all = load_named_features(cfg, target_feat_name, eeg_pack["manifest_train"], part="train")
    y_tr = F.normalize(torch.from_numpy(np.ascontiguousarray(feats_all[eeg_pack["tr_idx"]])).float(), dim=-1).to(dev)
    y_va = F.normalize(torch.from_numpy(np.ascontiguousarray(feats_all[eeg_pack["va_idx"]])).float(), dim=-1).to(dev)
    n_tr, n_va = x_tr_avg.size(0), x_va_avg.size(0)
    target_dim = int(y_tr.size(1))

    n_sub = min(n_tr, int(Tcfg.get("train_eval_size", 740)))
    sub_idx = torch.from_numpy(np.sort(np.random.default_rng(seed).choice(n_tr, size=n_sub, replace=False))).to(dev)
    x_sub, y_sub = x_tr_avg[sub_idx], y_tr[sub_idx]

    model_cfg = {
        "n_channels": int(x_tr_avg.size(2)),
        "n_times": int(t1 - t0),
        "emb_size": int(Mcfg["emb_size"]),
        "dropout": float(Mcfg["dropout"]),
        "proj_dim": target_dim,
        "drop_proj": float(Mcfg["drop_proj"]),
        "adaptive_pool_len": int(Mcfg["adaptive_pool_len"]),
        "learnable_temp": bool(Mcfg.get("learnable_temp", True)),
        "init_temp": float(Lcfg.get("temperature", 0.07)),
        "soft_gate": soft_gate,
    }
    model = EEGAligner.from_config(model_cfg).to(dev)

    bs = int(Tcfg["batch_size"])
    epochs = int(Tcfg["epochs"])
    base_lr = float(Tcfg["lr"])
    n_batches = max(1, n_tr // bs if Tcfg.get("drop_last", True) else -(-n_tr // bs))
    total_steps = epochs * n_batches
    warmup_steps = int(round(float(Tcfg.get("warmup_epochs", 2)) * n_batches))
    min_ratio = float(Tcfg.get("min_lr_ratio", 0.01))
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=base_lr,
        betas=tuple(float(b) for b in Tcfg.get("betas", [0.9, 0.999])),
        weight_decay=float(Tcfg.get("weight_decay", 1e-3)),
    )
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_factor(s, total_steps, warmup_steps, min_ratio, Tcfg.get("lr_schedule", "cosine"))
    )

    select_by = str(Tcfg.get("select_by", "mrr"))
    es = Tcfg.get("early_stop", {}) or {}
    stopper = EarlyStopper("max", int(es.get("patience", 8)), int(es.get("min_epochs", 12)), float(es.get("min_delta", 0.0)))
    use_soft = str(Lcfg.get("kind", "soft_clip")) == "soft_clip"
    beta = float(Lcfg.get("beta", 0.3))
    soft_temp = float(Lcfg.get("soft_temp", 0.07))
    rel_w = float(Lcfg.get("rel_weight", 0.1))
    default_temp = float(Lcfg.get("temperature", 0.07))
    csls_k = int(G1.get("csls_k", 10))
    noise_std = float(Tcfg.get("eeg_noise_std", 0.0))
    min_reps = int(Tcfg.get("min_trial_reps", 1))

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(seed)
    trial_gen = torch.Generator().manual_seed(seed + 17)
    history = []
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, generator=gen)
        tot_loss, cnt = 0.0, 0
        for bi in range(n_batches):
            idx = perm[bi * bs : (bi + 1) * bs].to(dev)
            xb = sample_trial_subset(x_tr_trials, idx, trial_gen, min_reps=min_reps) if x_tr_trials is not None else x_tr_avg[idx]
            if noise_std > 0.0:
                xb = xb + noise_std * torch.randn_like(xb)
            yb = y_tr[idx]
            z_e = model.embed(xb)
            tau = model.temperature(default_temp)
            if use_soft:
                loss = soft_contrastive_loss(z_e, yb, temperature=tau, beta=beta, soft_temp=soft_temp, rel_weight=rel_w)
            else:
                loss = symmetric_contrastive_loss(z_e, yb, float(tau) if not torch.is_tensor(tau) else tau)
            if model.temporal_gate is not None:
                loss = loss + model.temporal_gate_reg()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot_loss += float(loss.item()) * idx.numel()
            cnt += idx.numel()

        va_m, _, _ = evaluate_retrieval_full(model, x_va_avg, y_va, bs, csls_k=csls_k)
        tr_m, _, _ = evaluate_retrieval_full(model, x_sub, y_sub, bs, csls_k=csls_k)
        temp_now = float(model.temperature(default_temp))
        row = {
            "epoch": epoch,
            "train_loss": tot_loss / max(cnt, 1),
            "temp": temp_now,
            "val_top1": va_m["top1"],
            "val_top5": va_m["top5"],
            "val_mrr": va_m["mrr"],
            "val_csls_top1": va_m["csls_top1"],
            "val_csls_top5": va_m["csls_top5"],
            "val_csls_mrr": va_m["csls_mrr"],
            "val_cos": va_m["cos"],
            "val_hubness_gini": va_m["hubness_gini_k5"],
            "trsub_top5": tr_m["top5"],
            "trsub_mrr": tr_m["mrr"],
        }
        score = float(va_m[select_by])
        improved, should_stop = stopper.update(epoch, score)
        row["improved"] = int(improved)
        history.append(row)
        if improved:
            _atomic_save(
                {
                    "model": model.state_dict(),
                    "model_config": model_cfg,
                    "epoch": epoch,
                    "window_name": window_name,
                    "time_slice": [t0, t1],
                    "target_name": target_name,
                    "target_feature": target_feat_name,
                    "metrics": va_m,
                    "split": eeg_pack["split_meta"],
                    "norm_stats": eeg_pack["norm_stats"],
                    "git": git_info(),
                },
                ckpt_dir / "best.pt",
            )
        if should_stop:
            break

    _write_csv(out_dir / "metrics.csv", history)
    best = torch.load(ckpt_dir / "best.pt", map_location=dev, weights_only=False)
    model.load_state_dict(best["model"])
    va_best, z_va, ranks_raw = evaluate_retrieval_full(model, x_va_avg, y_va, bs, csls_k=csls_k)
    tr_best, _, _ = evaluate_retrieval_full(model, x_sub, y_sub, bs, csls_k=csls_k)

    # Also store training embeddings on averaged train EEG (used by Gate 2 Flow Matching)
    model.eval()
    with torch.no_grad():
        z_tr = torch.cat([model.embed(x_tr_avg[i : i + bs]) for i in range(0, n_tr, bs)], dim=0)

    pred_payload = {
        "z_eeg_val": z_va.cpu().numpy().astype(np.float32),
        "z_eeg_train": z_tr.cpu().numpy().astype(np.float32),
        "ranks_raw": ranks_raw.astype(np.int32),
        "val_idx": eeg_pack["va_idx"],
        "train_idx": eeg_pack["tr_idx"],
        "best_epoch": int(best["epoch"]),
    }
    gate_diag = {}
    if model.temporal_gate is not None:
        gw = model.temporal_gate.weights().detach().cpu().numpy().astype(np.float32)
        pred_payload["gate_weights"] = gw
        t_len = len(gw)
        e0, e1 = min(12, t_len), min(50, t_len)
        l0, l1 = min(50, t_len), min(138, t_len)
        gate_diag = {
            "soft_prior": list(soft_gate["prior_slice"]),
            "gate_early_mean": float(gw[e0:e1].mean()) if e1 > e0 else float(gw.mean()),
            "gate_late_mean": float(gw[l0:l1].mean()) if l1 > l0 else float(gw.mean()),
            "gate_weights": [round(float(v), 4) for v in gw.tolist()],
        }
    np.savez_compressed(out_dir / "val_predictions.npz", **pred_payload)

    elapsed = round(time.time() - t_start, 2)
    cell_summary = {
        "window": window_name,
        "time_slice": [t0, t1],
        "soft_gated": bool(soft_gate is not None),
        "target": target_name,
        "target_feature": target_feat_name,
        "target_dim": target_dim,
        "best_epoch": int(best["epoch"]),
        "epochs_run": len(history),
        "val_top1": va_best["top1"],
        "val_top5": va_best["top5"],
        "val_mrr": va_best["mrr"],
        "val_csls_top1": va_best["csls_top1"],
        "val_csls_top5": va_best["csls_top5"],
        "val_csls_mrr": va_best["csls_mrr"],
        "val_cos": va_best["cos"],
        "val_pair_cos": va_best["pair_cos"],
        "val_hubness_gini": va_best["hubness_gini_k5"],
        "val_csls_hubness_gini": va_best["csls_hubness_gini_k5"],
        "trsub_top5": tr_best["top5"],
        "trsub_mrr": tr_best["mrr"],
        "checkpoint_best": str(ckpt_dir / "best.pt"),
        "predictions_npz": str(out_dir / "val_predictions.npz"),
        "elapsed_s": elapsed,
        **({k: v for k, v in gate_diag.items() if k != "gate_weights"}),
    }
    save_json({**cell_summary, **({"gate_weights": gate_diag["gate_weights"]} if gate_diag else {})}, out_dir / "summary.json")
    g_str = (
        f" | gate E={gate_diag['gate_early_mean']:.2f} L={gate_diag['gate_late_mean']:.2f}"
        if gate_diag
        else ""
    )
    log.info(
        f"[Gate1] {window_name:6s} [{t0:3d},{t1:3d}) -> {target_name:10s} (dim={target_dim:4d}) | "
        f"ep {best['epoch']:2d}/{len(history):2d} | val Top1 {100*va_best['top1']:5.2f}% Top5 {100*va_best['top5']:5.2f}% "
        f"MRR {va_best['mrr']:.4f} | CSLS Top1 {100*va_best['csls_top1']:5.2f}% Top5 {100*va_best['csls_top5']:5.2f}% | "
        f"Gini {va_best['hubness_gini_k5']:.3f}->{va_best['csls_hubness_gini_k5']:.3f} | trsub Top5 {100*tr_best['top5']:5.2f}%{g_str} ({elapsed}s)"
    )
    return {"summary": cell_summary, "ranks_raw": ranks_raw}


def run_gate1_matrix(cfg: dict) -> dict:
    """Run the full Gate 1 (time window x visual layer) matrix and compute H1 Pass/Fail/Pivot statistics."""
    G1 = cfg["gate1"]
    subject = cfg["subject"]
    tag = str(G1["tag"])
    root = Path(cfg["experiment"]["output_root"])
    res_root = root / "results" / "exp_nvol" / subject / tag / "gate1"
    ckpt_root = root / "checkpoints" / "exp_nvol" / subject / tag / "gate1"
    res_root.mkdir(parents=True, exist_ok=True)
    log = get_logger(f"gate1.{tag}", res_root / "gate1.log")
    dump_config(cfg, res_root / "config.yaml")

    dev = pick_device(G1["train"].get("device", "auto"))
    eeg_pack = load_train_val_eeg(
        cfg,
        use_raw_trials=bool(G1.get("use_raw_trials", True)),
        channel_zscore=bool(G1.get("channel_zscore", True)),
        channel_names=G1.get("channel_names"),
    )
    log.info(
        f"Gate 1 start: tag={tag} subject={subject} dev={dev} split={eeg_pack['split_meta']} "
        f"raw_trials={eeg_pack['x_tr_trials'] is not None}"
    )

    windows: dict = {k: v for k, v in G1["windows"].items() if v is not None}
    targets: dict[str, str] = {k: v for k, v in G1["targets"].items() if v is not None}
    rows: list[dict] = []
    ranks_by_cell: dict[tuple[str, str], np.ndarray] = {}

    for w_name, w_spec in windows.items():
        w_slice, soft_gate = _parse_window_spec(w_spec)
        for t_name, t_feat in targets.items():
            cell_name = f"{w_name}__{t_name}"
            res = train_window_layer_cell(
                cfg,
                eeg_pack,
                w_name,
                w_slice,
                t_name,
                t_feat,
                res_root / cell_name,
                ckpt_root / cell_name,
                dev,
                log,
                soft_gate=soft_gate,
            )
            rows.append(res["summary"])
            ranks_by_cell[(w_name, t_name)] = res["ranks_raw"]

    _write_csv(res_root / "matrix.csv", rows)

    # ---- H1 Pass / Fail / Pivot statistical diagnostics ----
    df = pd.DataFrame(rows)
    final_key = str(G1.get("final_target_key", "final_768"))
    mid_candidates = [t for t in targets if t not in (final_key, "clip_text")]
    best_full_mid = None
    best_early_mid = None
    full_final = None
    if "full" in windows and mid_candidates:
        sub_fm = df[(df["window"] == "full") & (df["target"].isin(mid_candidates))]
        if len(sub_fm):
            best_full_mid = sub_fm.sort_values("val_mrr", ascending=False).iloc[0].to_dict()
    if "early" in windows and mid_candidates:
        sub_em = df[(df["window"] == "early") & (df["target"].isin(mid_candidates))]
        if len(sub_em):
            best_early_mid = sub_em.sort_values("val_mrr", ascending=False).iloc[0].to_dict()
    if "full" in windows and final_key in targets:
        sub_ff = df[(df["window"] == "full") & (df["target"] == final_key)]
        if len(sub_ff):
            full_final = sub_ff.iloc[0].to_dict()

    n_boot = int(G1.get("n_boot", 5000))
    seed = int(cfg["experiment"]["seed"])
    diagnostics: dict = {"nvol_check": {}, "early_vs_late_by_target": {}, "h1_verdict": {}}

    if best_full_mid and full_final:
        r_mid = 1.0 / ranks_by_cell[("full", best_full_mid["target"])]
        r_fin = 1.0 / ranks_by_cell[("full", final_key)]
        diff_mrr = paired_bootstrap_diff(r_mid, r_fin, n_boot=n_boot, seed=seed)
        top5_mid = (ranks_by_cell[("full", best_full_mid["target"])] <= 5).astype(np.float64)
        top5_fin = (ranks_by_cell[("full", final_key)] <= 5).astype(np.float64)
        diff_top5 = paired_bootstrap_diff(top5_mid, top5_fin, n_boot=n_boot, seed=seed)
        diagnostics["nvol_check"] = {
            "best_mid_target": best_full_mid["target"],
            "best_mid_val_top5": best_full_mid["val_top5"],
            "final_val_top5": full_final["val_top5"],
            "delta_top5": diff_top5,
            "delta_mrr": diff_mrr,
            "pass_nvol": bool(diff_mrr["ci95"][0] > 0.0),
        }

    if "early" in windows and "late" in windows:
        for t_name in targets:
            rr_e = 1.0 / ranks_by_cell[("early", t_name)]
            rr_l = 1.0 / ranks_by_cell[("late", t_name)]
            diagnostics["early_vs_late_by_target"][t_name] = paired_bootstrap_diff(rr_e, rr_l, n_boot=n_boot, seed=seed)

        # Crossover interaction: (Early - Late) on best early mid target minus (Early - Late) on deep target
        deep_key = "clip_text" if "clip_text" in targets else final_key
        if best_early_mid and deep_key in targets:
            mid_k = best_early_mid["target"]
            e_m = 1.0 / ranks_by_cell[("early", mid_k)]
            l_m = 1.0 / ranks_by_cell[("late", mid_k)]
            e_d = 1.0 / ranks_by_cell[("early", deep_key)]
            l_d = 1.0 / ranks_by_cell[("late", deep_key)]
            interaction = (e_m - l_m) - (e_d - l_d)
            lo, hi = bootstrap_ci(interaction, n_boot=n_boot, seed=seed)
            # Pivot check: does hard early cut drop >3 pts top5 compared to full on best_early_mid?
            pivot_drop = None
            if "full" in windows:
                full_mid_top5 = float(df[(df["window"] == "full") & (df["target"] == mid_k)]["val_top5"].iloc[0])
                pivot_drop = float(best_early_mid["val_top5"] - full_mid_top5)
            diagnostics["h1_verdict"] = {
                "selected_mid_target": mid_k,
                "selected_high_target": deep_key,
                "crossover_mrr_interaction": {"mean": float(interaction.mean()), "ci95": [lo, hi]},
                "pass_crossover": bool(lo > 0.0),
                "early_minus_full_top5_on_mid": pivot_drop,
                "recommend_soft_temporal_gating": bool(pivot_drop is not None and pivot_drop < -0.03),
            }

    has_soft = any(r.get("soft_gated") for r in rows)
    hdr_gate = " Gate (E / L) |" if has_soft else ""
    sep_gate = "---|" if has_soft else ""
    lines = [
        f"# Gate 1 — Temporal-Hierarchical Neural Visibility Matrix (`{tag}`, `{subject}`)",
        "",
        f"Unseen-concept validation split (`{eeg_pack['split_meta']['mode']}`, N={eeg_pack['split_meta']['n_val']}). "
        f"Test split NOT touched. Dynamic raw 4-trial subset averaging: `{eeg_pack['x_tr_trials'] is not None}`.",
        "",
        "## 1. Window × Visual Layer Retrieval Matrix (740-way unseen concepts)",
        "",
        f"| Window | Target | Dim | Best Ep | Val Top-1 | Val Top-5 | Val MRR | CSLS Top-1 | CSLS Top-5 | Gini (Raw → CSLS) | TrSub Top-5 |{hdr_gate}",
        f"|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|{sep_gate}",
    ]
    for r in rows:
        g_cell = ""
        if has_soft:
            if r.get("soft_gated") and "gate_early_mean" in r:
                g_cell = f" {r['gate_early_mean']:.2f} / {r['gate_late_mean']:.2f} |"
            else:
                g_cell = " full |"
        lines.append(
            f"| `{r['window']}` | `{r['target']}` | {r['target_dim']} | {r['best_epoch']} | "
            f"{100*r['val_top1']:.2f}% | {100*r['val_top5']:.2f}% | {r['val_mrr']:.4f} | "
            f"{100*r['val_csls_top1']:.2f}% | {100*r['val_csls_top5']:.2f}% | "
            f"{r['val_hubness_gini']:.3f} → {r['val_csls_hubness_gini']:.3f} | {100*r['trsub_top5']:.2f}% |{g_cell}"
        )

    lines += ["", "## 2. H1 Statistical Diagnostics (Paired Bootstrap 95% CI)", ""]
    if diagnostics["nvol_check"]:
        nc = diagnostics["nvol_check"]
        lines.append(
            f"- **NVOL Check** (`full/{nc['best_mid_target']}` vs `full/{final_key}`): "
            f"ΔTop-5 = {100*nc['delta_top5']['mean_diff']:+.2f} pts [{100*nc['delta_top5']['ci95'][0]:+.2f}, {100*nc['delta_top5']['ci95'][1]:+.2f}], "
            f"ΔMRR = {nc['delta_mrr']['mean_diff']:+.4f} [{nc['delta_mrr']['ci95'][0]:+.4f}, {nc['delta_mrr']['ci95'][1]:+.4f}] "
            f"→ **{'PASS' if nc['pass_nvol'] else 'FAIL'}**"
        )
    if diagnostics["early_vs_late_by_target"]:
        lines += ["", "| Target | ΔMRR (Early − Late) | 95% CI | Preferred Window |", "|---|---:|---|---|"]
        for t_name, d in diagnostics["early_vs_late_by_target"].items():
            pref = "Early" if d["mean_diff"] > 0 else "Late"
            lines.append(f"| `{t_name}` | {d['mean_diff']:+.4f} | [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}] | {pref} |")
    if diagnostics["h1_verdict"]:
        hv = diagnostics["h1_verdict"]
        ci = hv["crossover_mrr_interaction"]["ci95"]
        lines += [
            "",
            f"- **Double-Dissociation Crossover** `(Early−Late)[{hv['selected_mid_target']}] − (Early−Late)[{hv['selected_high_target']}]` = "
            f"{hv['crossover_mrr_interaction']['mean']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] → **{'PASS' if hv['pass_crossover'] else 'WEAK/FAIL'}**",
            f"- **Hard-Window Pivot Check** (`Early − Full` Top-5 on `{hv['selected_mid_target']}`): "
            f"{(100*hv['early_minus_full_top5_on_mid']):+.2f} pts "
            f"(recommend soft temporal gating: `{hv['recommend_soft_temporal_gating']}`)"
            if hv["early_minus_full_top5_on_mid"] is not None
            else "",
        ]

    (res_root / "gate1_report.md").write_text("\n".join(lines) + "\n")
    summary = {
        "tag": tag,
        "subject": subject,
        "split": eeg_pack["split_meta"],
        "windows": windows,
        "targets": targets,
        "cells": rows,
        "diagnostics": diagnostics,
        "git": git_info(),
        "finished": now_str(),
    }
    save_json(summary, res_root / "summary.json")
    log.info(f"Gate 1 complete -> {res_root / 'gate1_report.md'}")
    return summary


# ----------------------------------------------------------------------------------------------------------
# Gate 2: Conditional Rectified Flow (Flow Matching) vs MapHead (detach=True) vs Raw/Recentered
# ----------------------------------------------------------------------------------------------------------
def _eval_mapped_vectors(v_hat: torch.Tensor, y_true: torch.Tensor, csls_k: int = 10) -> dict:
    v_unit = F.normalize(v_hat, dim=-1)
    y_unit = F.normalize(y_true, dim=-1)
    sim = v_unit @ y_unit.t()
    raw_m = retrieval_metrics_from_sim(sim)
    csls_m = retrieval_metrics_from_sim(csls_similarity(sim, k=csls_k))
    st = embedding_stats(v_unit)
    return {
        "cos_to_true": float(sim.diag().mean().item()),
        "pair_cos": st["pair_cos"],
        "emb_mean_norm": st["emb_mean_norm"],
        "val_top1": raw_m["top1"],
        "val_top5": raw_m["top5"],
        "val_mrr": raw_m["mrr"],
        "val_csls_top1": csls_m["top1"],
        "val_csls_top5": csls_m["top5"],
    }


def train_flow_and_map_for_pair(
    cfg: dict,
    pair_name: str,
    z_tr: torch.Tensor,
    z_va: torch.Tensor,
    y_tr: torch.Tensor,
    y_va: torch.Tensor,
    out_dir: Path,
    ckpt_dir: Path,
    dev: torch.device,
    log,
) -> dict:
    """Train ConditionalFlowPrior AND a matched detached MapHead baseline for one (window, target) pair."""
    G2 = cfg["gate2"]
    Fcfg = G2["flow"]
    Mcfg = G2["map_head"]
    seed = int(cfg["experiment"]["seed"])
    csls_k = int(G2.get("csls_k", 10))

    y_tr_u = F.normalize(y_tr, dim=-1)
    y_va_u = F.normalize(y_va, dim=-1)
    z_tr_u = F.normalize(z_tr, dim=-1)
    z_va_u = F.normalize(z_va, dim=-1)

    mu = y_tr_u.mean(dim=0, keepdim=True)
    radius = float((y_tr_u - mu).norm(dim=-1).mean().item())
    z_bar = z_tr_u.mean(dim=0, keepdim=True)
    true_stats = embedding_stats(y_va_u)
    mean_baseline_cos = float((y_va_u @ F.normalize(mu, dim=-1).t()).mean().item())

    # 1) Raw contrastive & Step-0 Recentered baselines (no training)
    # Note: only directly comparable in geometry when cond_dim == target_dim
    variants: dict[str, torch.Tensor] = {}
    metrics_rows: list[dict] = []
    if z_va_u.size(1) == y_va_u.size(1):
        variants["raw"] = z_va_u
        variants["recentered"] = F.normalize(mu + radius * F.normalize(z_va_u - z_bar, dim=-1), dim=-1)
        for vname in ("raw", "recentered"):
            m = _eval_mapped_vectors(variants[vname], y_va_u, csls_k=csls_k)
            metrics_rows.append({"pair": pair_name, "method": vname, **m, "uncertainty_mean": 0.0})

    # 2) Deterministic MapHead (detached frozen EEG embedding -> residual r = y - mu)
    set_seed(seed)
    map_head = MapHead(z_tr_u.size(1), y_tr_u.size(1), int(Mcfg.get("hidden", 1024)), float(Mcfg.get("dropout", 0.3))).to(dev)
    opt_m = torch.optim.AdamW(map_head.parameters(), lr=float(Mcfg.get("lr", 5e-4)), weight_decay=float(Mcfg.get("weight_decay", 1e-3)))
    bs_m = int(Mcfg.get("batch_size", 128))
    ep_m = int(Mcfg.get("epochs", 40))
    n_tr = z_tr_u.size(0)
    gen_m = torch.Generator().manual_seed(seed)
    best_m_score, best_m_state = -1e9, None
    r_tr = y_tr_u - mu
    r_va = y_va_u - mu
    for _ in range(1, ep_m + 1):
        map_head.train()
        perm = torch.randperm(n_tr, generator=gen_m)
        for i in range(0, n_tr, bs_m):
            idx = perm[i : i + bs_m].to(dev)
            loss, _ = mapping_loss(map_head(z_tr_u[idx]), r_tr[idx], radius, kind="mse_cos")
            opt_m.zero_grad(set_to_none=True)
            loss.backward()
            opt_m.step()
        map_head.eval()
        with torch.no_grad():
            r_hat = map_head(z_va_u)
            v_plain = F.normalize(mu + r_hat, dim=-1)
            sc = float((v_plain * y_va_u).sum(-1).mean().item())
            if sc > best_m_score:
                best_m_score = sc
                best_m_state = {k: v.detach().cpu().clone() for k, v in map_head.state_dict().items()}
    map_head.load_state_dict(best_m_state)
    map_head.eval()
    with torch.no_grad():
        r_va_hat = map_head(z_va_u)
        v_map_plain = F.normalize(mu + r_va_hat, dim=-1)
        v_map_a1 = F.normalize(mu + radius * F.normalize(r_va_hat, dim=-1), dim=-1)
    variants["map_plain"] = v_map_plain
    variants["map_rescaled"] = v_map_a1
    for vname in ("map_plain", "map_rescaled"):
        m = _eval_mapped_vectors(variants[vname], y_va_u, csls_k=csls_k)
        metrics_rows.append({"pair": pair_name, "method": vname, **m, "uncertainty_mean": 0.0})

    # 3) Conditional Rectified Flow (Flow Matching)
    set_seed(seed)
    flow = ConditionalFlowPrior(
        target_dim=y_tr_u.size(1),
        cond_dim=z_tr_u.size(1),
        hidden_dim=int(Fcfg.get("hidden_dim", 1024)),
        depth=int(Fcfg.get("depth", 4)),
        dropout=float(Fcfg.get("dropout", 0.1)),
    ).to(dev)
    bs_f = int(Fcfg.get("batch_size", 128))
    ep_f = int(Fcfg.get("epochs", 50))
    n_batches = max(1, -(-n_tr // bs_f))
    opt_f = torch.optim.AdamW(flow.parameters(), lr=float(Fcfg.get("lr", 3e-4)), weight_decay=float(Fcfg.get("weight_decay", 1e-3)))
    sched_f = torch.optim.lr_scheduler.LambdaLR(
        opt_f, lambda s: lr_factor(s, ep_f * n_batches, int(Fcfg.get("warmup_epochs", 2) * n_batches), 0.01, "cosine")
    )
    cos_w = float(Fcfg.get("cos_weight", 1.0))
    geo_w = float(Fcfg.get("geo_weight", 0.5))
    ctr_w = float(Fcfg.get("ctr_weight", 0.2))
    cond_drop = float(Fcfg.get("cond_drop_prob", 0.05))
    cond_noise = float(Fcfg.get("cond_noise_std", 0.05))
    n_steps = int(Fcfg.get("sample_steps", 8))
    n_samples = int(Fcfg.get("n_samples", 4))
    method = str(Fcfg.get("sample_method", "heun"))
    eval_every = max(1, int(Fcfg.get("eval_every", 5)))
    gen_f = torch.Generator().manual_seed(seed)

    best_f_score, best_f_state, best_f_ep = -1e9, None, 1
    hist_f = []
    for ep in range(1, ep_f + 1):
        flow.train()
        perm = torch.randperm(n_tr, generator=gen_f)
        tot_l, cnt = 0.0, 0
        for i in range(0, n_tr, bs_f):
            idx = perm[i : i + bs_f].to(dev)
            loss, _ = flow.training_loss(
                y_tr_u[idx],
                z_tr_u[idx],
                cos_weight=cos_w,
                geo_weight=geo_w,
                ctr_weight=ctr_w,
                cond_drop_prob=cond_drop,
                cond_noise_std=cond_noise,
            )
            opt_f.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(flow.parameters(), 1.0)
            opt_f.step()
            sched_f.step()
            tot_l += float(loss.item()) * idx.numel()
            cnt += idx.numel()

        if ep % eval_every == 0 or ep == ep_f:
            v_eval, unc_eval = flow.sample(z_va_u, n_steps=n_steps, n_samples=1, method=method, seed=seed)
            fm = _eval_mapped_vectors(v_eval, y_va_u, csls_k=csls_k)
            # Selection criterion balances alignment cosine + retrieval MRR while penalizing collapse
            collapse_pen = max(0.0, fm["pair_cos"] - (true_stats["pair_cos"] + 0.15))
            score = fm["val_mrr"] + 0.5 * fm["cos_to_true"] - 0.5 * collapse_pen
            hist_f.append({"epoch": ep, "train_loss": tot_l / max(cnt, 1), **fm, "score": score})
            if score > best_f_score:
                best_f_score, best_f_ep = score, ep
                best_f_state = {k: v.detach().cpu().clone() for k, v in flow.state_dict().items()}

    flow.load_state_dict(best_f_state)
    flow.eval()
    v_flow_1, _ = flow.sample(z_va_u, n_steps=n_steps, n_samples=1, method=method, seed=seed)
    v_flow_m, unc_m = flow.sample(z_va_u, n_steps=n_steps, n_samples=n_samples, method=method, seed=seed)
    variants["flow_1"] = v_flow_1
    variants[f"flow_m{n_samples}"] = v_flow_m

    for vname, unc in (("flow_1", None), (f"flow_m{n_samples}", unc_m)):
        m = _eval_mapped_vectors(variants[vname], y_va_u, csls_k=csls_k)
        metrics_rows.append(
            {"pair": pair_name, "method": vname, **m, "uncertainty_mean": float(unc.mean().item()) if unc is not None else 0.0}
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / "flow_history.csv", hist_f)
    _atomic_save(
        {
            "flow": flow.state_dict(),
            "flow_config": flow.config_dict(),
            "map_head": map_head.state_dict(),
            "pic_mean": mu.detach().cpu(),
            "pic_radius": radius,
            "best_epoch": best_f_ep,
            "pair_name": pair_name,
            "git": git_info(),
        },
        ckpt_dir / "bridge_best.pt",
    )
    np.savez_compressed(
        out_dir / "val_mapped.npz",
        **{k: v.detach().cpu().numpy().astype(np.float32) for k, v in variants.items()},
        uncertainty=unc_m.detach().cpu().numpy().astype(np.float32),
        y_va_true=y_va_u.detach().cpu().numpy().astype(np.float32),
        pic_mean=mu.detach().cpu().numpy().astype(np.float32),
    )

    # Also compute empirical residual noise std of flow_m vs true image (useful for CapDec noise calibration in Gate 3!)
    res_norm = float((v_flow_m - y_va_u).norm(dim=-1).mean().item())
    pair_info = {
        "pair": pair_name,
        "true_pair_cos": true_stats["pair_cos"],
        "mean_predictor_cos": mean_baseline_cos,
        "pic_radius": radius,
        "flow_best_epoch": best_f_ep,
        "flow_residual_l2_mean": res_norm,
        "val_mapped_npz": str(out_dir / "val_mapped.npz"),
        "checkpoint": str(ckpt_dir / "bridge_best.pt"),
        "methods": metrics_rows,
    }
    save_json(pair_info, out_dir / "summary.json")
    best_flow_row = metrics_rows[-1]
    log.info(
        f"[Gate2] {pair_name:24s} | true pair_cos={true_stats['pair_cos']:.3f} mean_cos={mean_baseline_cos:.3f} | "
        f"flow_m{n_samples}: cos={best_flow_row['cos_to_true']:.3f}, pair_cos={best_flow_row['pair_cos']:.3f}, "
        f"Top5={100*best_flow_row['val_top5']:.2f}%, MRR={best_flow_row['val_mrr']:.4f}, resL2={res_norm:.3f}"
    )
    return pair_info


def train_visual_nvol_bridge(
    cfg: dict,
    bridge_name: str,
    tr_streams: list[torch.Tensor],
    va_streams: list[torch.Tensor],
    y_tr: torch.Tensor,
    y_va: torch.Tensor,
    out_dir: Path,
    ckpt_dir: Path,
    dev: torch.device,
    log,
) -> tuple[VisualNVOLBridge, dict]:
    """Train a vision-side VisualNVOLBridge strictly on training images with spherical noise augmentation.

    Selects best checkpoint on noisy unseen-concept validation images (mimicking EEG Flow residual error)
    so the bridge denoises EEG-decoded NVOL features cleanly onto the final_768 manifold.
    """
    G2 = cfg["gate2"]
    Bcfg = G2.get("nvol_bridge") or {}
    seed = int(cfg["experiment"]["seed"])
    csls_k = int(G2.get("csls_k", 10))
    set_seed(seed)

    tr_u = [F.normalize(x, dim=-1) for x in tr_streams]
    va_u = [F.normalize(x, dim=-1) for x in va_streams]
    y_tr_u = F.normalize(y_tr, dim=-1)
    y_va_u = F.normalize(y_va, dim=-1)

    bridge = VisualNVOLBridge(
        in_dims=[int(x.size(1)) for x in tr_u],
        out_dim=int(y_tr_u.size(1)),
        hidden_dim=int(Bcfg.get("hidden_dim", 1024)),
        depth=int(Bcfg.get("depth", 2)),
        dropout=float(Bcfg.get("dropout", 0.2)),
    ).to(dev)

    bs = int(Bcfg.get("batch_size", 256))
    epochs = int(Bcfg.get("epochs", 40))
    n_tr = y_tr_u.size(0)
    n_batches = max(1, -(-n_tr // bs))
    opt = torch.optim.AdamW(
        bridge.parameters(),
        lr=float(Bcfg.get("lr", 5e-4)),
        weight_decay=float(Bcfg.get("weight_decay", 1e-3)),
    )
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_factor(s, epochs * n_batches, int(Bcfg.get("warmup_epochs", 2) * n_batches), 0.01, "cosine")
    )

    noise_prob = float(Bcfg.get("noise_prob", 0.85))
    sigma_min = float(Bcfg.get("sigma_min", 0.15))
    sigma_max = float(Bcfg.get("sigma_max", 1.05))
    geo_w = float(Bcfg.get("geo_weight", 0.5))
    ctr_w = float(Bcfg.get("ctr_weight", 0.15))
    eval_sigma = float(Bcfg.get("eval_noise_sigma", 0.75))

    # Fixed noisy validation probe (for deterministic checkpoint selection matching EEG residual noise)
    eval_gen = torch.Generator(device="cpu").manual_seed(seed + 77)
    va_noisy = []
    for x in va_u:
        eps = F.normalize(torch.randn(x.shape, generator=eval_gen, dtype=x.dtype).to(dev), dim=-1)
        va_noisy.append(F.normalize(x + eval_sigma * eps, dim=-1))

    gen = torch.Generator().manual_seed(seed)
    best_score, best_state, best_ep = -1e9, None, 1
    hist = []
    for ep in range(1, epochs + 1):
        bridge.train()
        perm = torch.randperm(n_tr, generator=gen)
        tot_l, cnt = 0.0, 0
        for i in range(0, n_tr, bs):
            idx = perm[i : i + bs].to(dev)
            loss, _ = bridge.training_loss(
                [x[idx] for x in tr_u],
                y_tr_u[idx],
                noise_prob=noise_prob,
                sigma_min=sigma_min,
                sigma_max=sigma_max,
                geo_weight=geo_w,
                ctr_weight=ctr_w,
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1.0)
            opt.step()
            sched.step()
            tot_l += float(loss.item()) * idx.numel()
            cnt += idx.numel()

        if ep % 5 == 0 or ep == epochs:
            bridge.eval()
            with torch.no_grad():
                v_noisy_hat = bridge(va_noisy)
                m_n = _eval_mapped_vectors(v_noisy_hat, y_va_u, csls_k=csls_k)
            sc = m_n["val_mrr"] + 0.5 * m_n["cos_to_true"]
            hist.append({"epoch": ep, "train_loss": tot_l / max(cnt, 1), **m_n, "score": sc})
            if sc > best_score:
                best_score, best_ep = sc, ep
                best_state = {k: v.detach().cpu().clone() for k, v in bridge.state_dict().items()}

    bridge.load_state_dict(best_state)
    bridge.eval()
    with torch.no_grad():
        v_clean_hat = bridge(va_u)
        v_noisy_hat = bridge(va_noisy)
    m_clean = _eval_mapped_vectors(v_clean_hat, y_va_u, csls_k=csls_k)
    m_noisy = _eval_mapped_vectors(v_noisy_hat, y_va_u, csls_k=csls_k)

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / "bridge_history.csv", hist)
    _atomic_save(
        {
            "bridge": bridge.state_dict(),
            "bridge_config": bridge.config_dict(),
            "best_epoch": best_ep,
            "bridge_name": bridge_name,
            "git": git_info(),
        },
        ckpt_dir / "visual_bridge_best.pt",
    )
    info = {
        "bridge_name": bridge_name,
        "best_epoch": best_ep,
        "checkpoint": str(ckpt_dir / "visual_bridge_best.pt"),
        "oracle_clean": m_clean,
        "oracle_noisy": m_noisy,
        "eval_noise_sigma": eval_sigma,
    }
    save_json(info, out_dir / "summary.json")
    log.info(
        f"[Gate2/NVOLBridge] {bridge_name:22s} | ep {best_ep:2d} | "
        f"clean oracle: cos={m_clean['cos_to_true']:.3f} Top5={100*m_clean['val_top5']:.2f}% | "
        f"noisy(s={eval_sigma:.2f}): cos={m_noisy['cos_to_true']:.3f} Top5={100*m_noisy['val_top5']:.2f}%"
    )
    return bridge, info


@torch.no_grad()
def _project_pairs_through_bridge(
    bridge: VisualNVOLBridge,
    src_npzs: list[Path],
    pair_name: str,
    y_tr_target: torch.Tensor,
    y_va_target: torch.Tensor,
    out_dir: Path,
    csls_k: int,
    dev: torch.device,
    log,
) -> dict:
    """Project all mapped variants (flow_m4, flow_1, map_rescaled, etc.) from NVOL pair(s) into final target space."""
    bridge.eval()
    loaded = [np.load(p) for p in src_npzs]
    y_tr_u = F.normalize(y_tr_target, dim=-1)
    y_va_u = F.normalize(y_va_target, dim=-1)
    mu = y_tr_u.mean(dim=0, keepdim=True)
    radius = float((y_tr_u - mu).norm(dim=-1).mean().item())
    true_stats = embedding_stats(y_va_u)
    mean_baseline_cos = float((y_va_u @ F.normalize(mu, dim=-1).t()).mean().item())

    # Preserve all common variant keys across source npz files
    skip_keys = {"uncertainty", "y_va_true", "pic_mean"}
    common_keys = [k for k in loaded[0].files if k not in skip_keys and all(k in z.files for z in loaded[1:])]
    projected: dict[str, torch.Tensor] = {}
    metrics_rows: list[dict] = []
    unc_arr = np.mean([z["uncertainty"] for z in loaded if "uncertainty" in z.files], axis=0) if any("uncertainty" in z.files for z in loaded) else np.zeros(y_va_u.size(0), dtype=np.float32)

    for vname in common_keys:
        streams = [F.normalize(torch.from_numpy(z[vname]).float(), dim=-1).to(dev) for z in loaded]
        v_proj = bridge(streams)
        projected[vname] = v_proj
        m = _eval_mapped_vectors(v_proj, y_va_u, csls_k=csls_k)
        u_mean = float(unc_arr.mean()) if vname.startswith("flow_m") else 0.0
        metrics_rows.append({"pair": pair_name, "method": vname, **m, "uncertainty_mean": u_mean})

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "val_mapped.npz",
        **{k: v.detach().cpu().numpy().astype(np.float32) for k, v in projected.items()},
        uncertainty=unc_arr.astype(np.float32),
        y_va_true=y_va_u.detach().cpu().numpy().astype(np.float32),
        pic_mean=mu.detach().cpu().numpy().astype(np.float32),
    )

    flow_m_key = next((k for k in common_keys if k.startswith("flow_m")), common_keys[-1])
    res_norm = float((projected[flow_m_key] - y_va_u).norm(dim=-1).mean().item())
    pair_info = {
        "pair": pair_name,
        "via_nvol_bridge": True,
        "source_npzs": [str(p) for p in src_npzs],
        "true_pair_cos": true_stats["pair_cos"],
        "mean_predictor_cos": mean_baseline_cos,
        "pic_radius": radius,
        "flow_residual_l2_mean": res_norm,
        "val_mapped_npz": str(out_dir / "val_mapped.npz"),
        "methods": metrics_rows,
    }
    save_json(pair_info, out_dir / "summary.json")
    row_fm = next((r for r in metrics_rows if r["method"] == flow_m_key), metrics_rows[-1])
    log.info(
        f"[Gate2/2Stage] {pair_name:24s} | true pair_cos={true_stats['pair_cos']:.3f} | "
        f"{flow_m_key}: cos={row_fm['cos_to_true']:.3f}, pair_cos={row_fm['pair_cos']:.3f}, "
        f"Top5={100*row_fm['val_top5']:.2f}%, CSLS5={100*row_fm['val_csls_top5']:.2f}%, MRR={row_fm['val_mrr']:.4f}"
    )
    return pair_info


def run_gate2_bridge(cfg: dict) -> dict:
    """Run Gate 2 Flow Matching bridge for all required Gate 3 pairs (normal, entangled, swapped, single).

    When `gate2.nvol_bridge.enabled` is true and `high_nvol_target` differs from `high_target` (e.g. EEG decodes
    `l14` instead of low-visibility `final_768`), trains vision-side `VisualNVOLBridge` strictly on training
    images to upgrade `*_high_nvol` predictions into `final_768` (`late_to_high`, `full_to_high`, etc.).
    """
    G2 = cfg["gate2"]
    subject = cfg["subject"]
    tag = str(G2["tag"])
    root = Path(cfg["experiment"]["output_root"])
    g1_root = root / "results" / "exp_nvol" / subject / str(G2["gate1_tag"]) / "gate1"
    g1_summary = load_json(g1_root / "summary.json")
    res_root = root / "results" / "exp_nvol" / subject / tag / "gate2"
    ckpt_root = root / "checkpoints" / "exp_nvol" / subject / tag / "gate2"
    res_root.mkdir(parents=True, exist_ok=True)
    log = get_logger(f"gate2.{tag}", res_root / "gate2.log")
    dump_config(cfg, res_root / "config.yaml")

    dev = pick_device(G2["flow"].get("device", "auto"))
    csls_k = int(G2.get("csls_k", 10))
    # Resolve mid/high target names automatically from Gate 1 if set to "auto"
    verdict = g1_summary.get("diagnostics", {}).get("h1_verdict", {})
    mid_target = str(G2.get("mid_target", "auto"))
    if mid_target == "auto":
        mid_target = verdict.get("selected_mid_target") or next(
            (t for t in g1_summary["targets"] if t not in ("final_768", "clip_text")), "l12"
        )
    high_target = str(G2.get("high_target", "auto"))
    if high_target == "auto":
        high_target = str(G2.get("default_high_target", "final_768"))
    final_target = str(G2.get("final_target", "final_768"))

    Bcfg = G2.get("nvol_bridge") or {}
    use_nvol_bridge = bool(Bcfg.get("enabled", False))
    high_nvol_target = str(G2.get("high_nvol_target", high_target)) if use_nvol_bridge else high_target
    use_two_stage = use_nvol_bridge and (high_nvol_target != high_target)

    targets_map = g1_summary["targets"]
    man_tr = pd.read_csv(Path(cfg["paths"]["processed_dir"]) / "manifest_train.csv")

    if use_two_stage:
        pair_specs = [
            ("early_to_mid", "early", mid_target),
            ("late_to_high_nvol", "late", high_nvol_target),
            ("early_to_high_nvol_swap", "early", high_nvol_target),
            ("late_to_mid_swap", "late", mid_target),
            ("full_to_mid", "full", mid_target),
            ("full_to_high_nvol", "full", high_nvol_target),
        ]
        if final_target in targets_map:
            pair_specs.append(("full_to_final", "full", final_target))
    else:
        pair_specs = [
            ("early_to_mid", "early", mid_target),
            ("late_to_high", "late", high_target),
            ("early_to_high_swap", "early", high_target),
            ("late_to_mid_swap", "late", mid_target),
            ("full_to_mid", "full", mid_target),
            ("full_to_high", "full", high_target),
        ]
        if final_target != high_target:
            pair_specs.append(("full_to_final", "full", final_target))

    all_rows = []
    pairs_out = {}
    split_tr_idx = None
    split_va_idx = None
    for pair_name, win, tgt in pair_specs:
        cell_dir = g1_root / f"{win}__{tgt}"
        if not (cell_dir / "val_predictions.npz").exists():
            log.warning(f"Skipping {pair_name}: missing Gate 1 cell {cell_dir}")
            continue
        pred = np.load(cell_dir / "val_predictions.npz")
        z_tr = torch.from_numpy(pred["z_eeg_train"]).float().to(dev)
        z_va = torch.from_numpy(pred["z_eeg_val"]).float().to(dev)
        tr_idx = pred["train_idx"]
        va_idx = pred["val_idx"]
        if split_tr_idx is None:
            split_tr_idx, split_va_idx = tr_idx, va_idx
        feats = load_named_features(cfg, targets_map[tgt], man_tr, part="train")
        y_tr = torch.from_numpy(np.ascontiguousarray(feats[tr_idx])).float().to(dev)
        y_va = torch.from_numpy(np.ascontiguousarray(feats[va_idx])).float().to(dev)

        # Optional gentler contrastive weight on low-SNR direct final_768 baseline
        pair_cfg = cfg
        if tgt == final_target and G2["flow"].get("final_ctr_weight") is not None:
            pair_cfg = {**cfg, "gate2": {**G2, "flow": {**G2["flow"], "ctr_weight": float(G2["flow"]["final_ctr_weight"])}}}

        info = train_flow_and_map_for_pair(
            pair_cfg, pair_name, z_tr, z_va, y_tr, y_va, res_root / pair_name, ckpt_root / pair_name, dev, log
        )
        info.update({"window": win, "target": tgt, "target_feature": targets_map[tgt]})
        pairs_out[pair_name] = info
        all_rows.extend(info["methods"])

    # ---- Step 2 (Method 2): Two-Stage Vision-Side NVOL -> Final Bridge ----
    nvol_bridge_summary: dict = {}
    if use_two_stage and split_tr_idx is not None:
        f_mid_all = load_named_features(cfg, targets_map[mid_target], man_tr, part="train")
        f_hn_all = load_named_features(cfg, targets_map[high_nvol_target], man_tr, part="train")
        f_hi_all = load_named_features(cfg, targets_map[high_target], man_tr, part="train")
        v_mid_tr = torch.from_numpy(np.ascontiguousarray(f_mid_all[split_tr_idx])).float().to(dev)
        v_mid_va = torch.from_numpy(np.ascontiguousarray(f_mid_all[split_va_idx])).float().to(dev)
        v_hn_tr = torch.from_numpy(np.ascontiguousarray(f_hn_all[split_tr_idx])).float().to(dev)
        v_hn_va = torch.from_numpy(np.ascontiguousarray(f_hn_all[split_va_idx])).float().to(dev)
        v_hi_tr = torch.from_numpy(np.ascontiguousarray(f_hi_all[split_tr_idx])).float().to(dev)
        v_hi_va = torch.from_numpy(np.ascontiguousarray(f_hi_all[split_va_idx])).float().to(dev)

        # 1) Single-stream causal bridge (high_nvol -> high_target): keeps Stream 2 strictly dependent on Late EEG
        br_single, br_single_info = train_visual_nvol_bridge(
            cfg,
            f"single_{high_nvol_target}_to_{high_target}",
            [v_hn_tr],
            [v_hn_va],
            v_hi_tr,
            v_hi_va,
            res_root / "nvol_bridge_single",
            ckpt_root / "nvol_bridge_single",
            dev,
            log,
        )
        nvol_bridge_summary["single"] = br_single_info
        all_rows.append({"pair": f"oracle_{high_nvol_target}_to_{high_target}", "method": "clean_img", **br_single_info["oracle_clean"], "uncertainty_mean": 0.0})
        all_rows.append({"pair": f"oracle_{high_nvol_target}_to_{high_target}", "method": "noisy_img", **br_single_info["oracle_noisy"], "uncertainty_mean": 0.0})

        for dst_name, src_name, win in (
            ("late_to_high", "late_to_high_nvol", "late"),
            ("early_to_high_swap", "early_to_high_nvol_swap", "early"),
            ("full_to_high", "full_to_high_nvol", "full"),
        ):
            if src_name not in pairs_out:
                continue
            pinfo = _project_pairs_through_bridge(
                br_single,
                [Path(pairs_out[src_name]["val_mapped_npz"])],
                dst_name,
                v_hi_tr,
                v_hi_va,
                res_root / dst_name,
                csls_k,
                dev,
                log,
            )
            pinfo.update({"window": win, "target": high_target, "target_feature": targets_map[high_target], "nvol_source": high_nvol_target})
            pairs_out[dst_name] = pinfo
            all_rows.extend(pinfo["methods"])

        # 2) Joint dual-NVOL bridge ([mid, high_nvol] -> high_target) for full-stream single-final comparison
        br_dual, br_dual_info = train_visual_nvol_bridge(
            cfg,
            f"dual_{mid_target}_{high_nvol_target}_to_{high_target}",
            [v_mid_tr, v_hn_tr],
            [v_mid_va, v_hn_va],
            v_hi_tr,
            v_hi_va,
            res_root / "nvol_bridge_dual",
            ckpt_root / "nvol_bridge_dual",
            dev,
            log,
        )
        nvol_bridge_summary["dual"] = br_dual_info
        all_rows.append({"pair": f"oracle_{mid_target}_{high_nvol_target}_to_{high_target}", "method": "clean_img", **br_dual_info["oracle_clean"], "uncertainty_mean": 0.0})

        if "full_to_mid" in pairs_out and "full_to_high_nvol" in pairs_out:
            pinfo = _project_pairs_through_bridge(
                br_dual,
                [Path(pairs_out["full_to_mid"]["val_mapped_npz"]), Path(pairs_out["full_to_high_nvol"]["val_mapped_npz"])],
                "full_to_final_nvol_dual",
                v_hi_tr,
                v_hi_va,
                res_root / "full_to_final_nvol_dual",
                csls_k,
                dev,
                log,
            )
            pinfo.update({"window": "full", "target": high_target, "target_feature": targets_map[high_target], "nvol_source": f"{mid_target}+{high_nvol_target}"})
            pairs_out["full_to_final_nvol_dual"] = pinfo
            all_rows.extend(pinfo["methods"])

    _write_csv(res_root / "bridge_metrics.csv", all_rows)
    stage_note = (
        f" Two-Stage NVOL Bridge enabled: EEG decodes `{high_nvol_target}` → vision-side `VisualNVOLBridge` → `{high_target}`."
        if use_two_stage
        else ""
    )
    lines = [
        f"# Gate 2 — Conditional Flow Matching Manifold Bridge (`{tag}`, `{subject}`)",
        "",
        f"Selected targets: mid=`{mid_target}` (`{targets_map[mid_target]}`), high=`{high_target}` (`{targets_map[high_target]}`).{stage_note} "
        f"Evaluated strictly on 740 unseen-concept validation samples.",
        "",
        "| Pair | Method | cos(v̂, v) | pair_cos(v̂) | Val Top-1 | Val Top-5 | Val MRR | CSLS Top-5 | Uncertainty |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in all_rows:
        lines.append(
            f"| `{r['pair']}` | `{r['method']}` | {r['cos_to_true']:.3f} | {r['pair_cos']:.3f} | "
            f"{100*r['val_top1']:.2f}% | {100*r['val_top5']:.2f}% | {r['val_mrr']:.4f} | "
            f"{100*r['val_csls_top5']:.2f}% | {r['uncertainty_mean']:.3f} |"
        )
    (res_root / "gate2_report.md").write_text("\n".join(lines) + "\n")

    summary = {
        "tag": tag,
        "subject": subject,
        "gate1_tag": str(G2["gate1_tag"]),
        "mid_target": mid_target,
        "mid_feature": targets_map[mid_target],
        "high_target": high_target,
        "high_feature": targets_map[high_target],
        "high_nvol_target": high_nvol_target,
        "use_two_stage_nvol_bridge": use_two_stage,
        "nvol_bridge": nvol_bridge_summary,
        "final_target": final_target,
        "final_feature": targets_map[final_target],
        "pairs": pairs_out,
        "git": git_info(),
        "finished": now_str(),
    }
    save_json(summary, res_root / "summary.json")
    log.info(f"Gate 2 complete -> {res_root / 'gate2_report.md'}")
    return summary
