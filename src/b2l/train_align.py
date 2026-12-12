"""Stage 4: train one EEG->CLIP alignment route (contrastive or MSE).

Both routes share seed, initialization, batch order, learning-rate schedule and budget; only `loss.route`
differs. The 200 test conditions are NOT touched here (stage 5 evaluates them once, after selection).

Written per run ($B2L_ROOT/results/stage4/<subject>/<name>/):
    config.yaml           full resolved config
    train.log             text log
    steps.csv             one row per optimizer step: step, epoch, lr, loss, grad_norm
    metrics.csv           one row per epoch (rewritten after every epoch, so a killed run keeps its history)
    summary.json          best epoch, stop reason, baselines, provenance
    val_ranks.csv         per validation sample at the best epoch: rank of the true image, top-5 retrieved
    val_predictions.npz   at the best epoch: EEG embeddings, similarity matrix, ranks, top-10 indices
Checkpoints ($B2L_ROOT/checkpoints/stage4/<subject>/<name>/):
    best.pt   saved the moment the monitored metric improves
    last.pt   saved every epoch, with optimizer and scheduler state
"""
from __future__ import annotations

import csv
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .config import dump_config
from .data.datasets import load_alignment_data
from .losses import (compute_loss, embedding_stats, mapping_loss, paired_mse_loss, retrieval_metrics, retrieval_ranks,
                     symmetric_contrastive_loss)
from .models import EEGAligner
from .training_utils import EarlyStopper, lr_factor, metric_mode
from .utils import get_logger, git_info, now_str, save_json, set_seed


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _atomic_save(obj, path: Path) -> None:
    """Write to a temp file then rename, so an interrupted save never leaves a corrupt checkpoint."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def evaluate(model, eeg, feats, batch_size: int, temperature: float, prefix: str = "val", return_z: bool = False):
    """Fixed-order evaluation in eval mode.

    Both losses are reported for every route (their values are not comparable with each other, but each is
    comparable across routes). The contrastive loss is averaged over batches of `batch_size`, like in training.
    Retrieval is N-way over the whole split.
    """
    model.eval()
    zs, rs, n, l_con, l_mse = [], [], 0, 0.0, 0.0
    dual = getattr(model, "map_head", None) is not None
    for i in range(0, eeg.size(0), batch_size):
        if dual:
            z_e, r_hat = model.embed_both(eeg[i : i + batch_size])
            rs.append(r_hat)
        else:
            z_e = model.embed(eeg[i : i + batch_size])
        z_v = feats[i : i + batch_size]
        b = z_e.size(0)
        l_con += symmetric_contrastive_loss(z_e, z_v, temperature).item() * b
        l_mse += paired_mse_loss(z_e, z_v).item() * b
        n += b
        zs.append(z_e)
    z = torch.cat(zs)
    out = {f"{prefix}_contrastive": l_con / n, f"{prefix}_mse": l_mse / n,
           f"{prefix}_cos": float((z * feats).sum(-1).mean())}
    out.update({f"{prefix}_{k}": v for k, v in retrieval_metrics(z, feats).items()})
    out.update({f"{prefix}_{k}": v for k, v in embedding_stats(z).items()})
    if dual:
        # mapping head: how well does it predict where the picture vector lies relative to the mean picture vector?
        r_hat = torch.cat(rs)
        r = feats - model.pic_mean
        out[f"{prefix}_map_rel_mse"] = float(((r_hat - r) ** 2).sum(-1).mean() / model.pic_radius ** 2)   # 1 = "always the mean"
        out[f"{prefix}_map_cos"] = float(F.cosine_similarity(r_hat, r, dim=-1).mean())                    # direction only
        out[f"{prefix}_map_norm_ratio"] = float(r_hat.norm(dim=-1).mean() / model.pic_radius)             # size of the prediction
        v = model.to_picture_space(r_hat, 1.0)                                                            # vector handed to an adapter
        out[f"{prefix}_mapped_cos"] = float((v * feats).sum(-1).mean())
        out.update({f"{prefix}_mapped_{k}": val for k, val in retrieval_metrics(v, feats).items() if k in ("top1", "top5", "mrr")})
        out[f"{prefix}_mapped_pair_cos"] = embedding_stats(v)["pair_cos"]
    return (out, z) if return_z else out


def _write_csv(path: Path, rows: list[dict]) -> None:
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def train(cfg: dict) -> dict:
    exp, tcfg, lcfg = cfg["experiment"], cfg["train"], cfg["loss"]
    mcfg = cfg.get("metrics", {})
    route, seed = lcfg["route"], int(exp["seed"])
    name = exp.get("name") or f"{route}_seed{seed}"
    root = Path(exp["output_root"])
    ckpt_dir = root / "checkpoints" / "stage4" / cfg["subject"] / name
    res_dir = root / "results" / "stage4" / cfg["subject"] / name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    log = get_logger(f"stage4.{name}", res_dir / "train.log")
    dump_config(cfg, res_dir / "config.yaml")

    set_seed(seed, tcfg.get("deterministic", True))
    dev = _device(tcfg["device"])
    log.info(f"run={name} route={route} seed={seed} device={dev} torch={torch.__version__}")

    data = load_alignment_data(cfg)
    (x_tr, y_tr, tr_idx), (x_va, y_va, va_idx) = data["train"], data["val"]
    log.info(f"train {x_tr.shape} val {x_va.shape} split={data['split_meta']}")

    # whole dataset fits on one GPU (~1 GB) -> no DataLoader; deterministic index batches instead
    x_tr = torch.from_numpy(x_tr).to(dev)
    x_va = torch.from_numpy(x_va).to(dev)
    y_tr = F.normalize(torch.from_numpy(y_tr), dim=-1).to(dev)   # fixed CLIP targets, unit norm
    y_va = F.normalize(torch.from_numpy(y_va), dim=-1).to(dev)
    n_tr, n_va = x_tr.size(0), x_va.size(0)

    # fixed training subset, evaluated in eval mode every epoch: shows the train/val gap on equal terms
    n_sub = min(n_tr, int(mcfg.get("train_eval_size", 740)))
    sub = torch.from_numpy(np.sort(np.random.default_rng(seed).choice(n_tr, size=n_sub, replace=False))).to(dev)
    x_sub, y_sub = x_tr[sub], y_tr[sub]

    # reference values that do not depend on the model
    mu = F.normalize(y_tr.mean(dim=0, keepdim=True), dim=-1)           # "always predict the mean image vector"
    baselines = {
        "mean_predictor_val_cos": float((y_va @ mu.t()).mean()),
        "mean_predictor_val_mse": float(F.mse_loss(mu.expand_as(y_va), y_va)),
        "target_pair_cos_val": embedding_stats(y_va)["pair_cos"],
        "chance_val_top1": 1.0 / n_va,
        "chance_val_mrr": float((1.0 / torch.arange(1, n_va + 1, dtype=torch.float64)).mean()),
        "chance_val_median_rank": (n_va + 1) / 2,
    }
    log.info(f"baselines: {baselines}")

    model = EEGAligner.from_config(cfg["model"]).to(dev)
    dual = route == "dual"
    if dual != (model.map_head is not None):
        raise ValueError("loss.route 'dual' and model.map_head go together: set both or neither")
    mcf = lcfg.get("map", {}) or {}
    map_w, map_kind, map_detach = float(mcf.get("weight", 1.0)), mcf.get("kind", "mse_cos"), bool(mcf.get("detach", False))
    if dual:
        mu_raw = y_tr.mean(dim=0, keepdim=True)                         # mean picture vector (not normalised)
        radius = float((y_tr - mu_raw).norm(dim=-1).mean())             # typical distance of a picture vector from it
        model.set_picture_geometry(mu_raw, radius)
        baselines.update({"picture_mean_length": float(mu_raw.norm()), "picture_radius": radius})
        log.info(f"dual: mapping head on '{model.map_input}', loss {map_kind} × {map_w}, detach={map_detach}; mean picture "
                 f"vector length {float(mu_raw.norm()):.3f}, typical distance {radius:.3f}")
    n_params = sum(p.numel() for p in model.parameters())
    log.info(f"EEGAligner params: {n_params:,} (flatten dim {model.encoder.out_dim})")

    bs, tau = int(tcfg["batch_size"]), float(lcfg.get("temperature", 0.07))
    epochs, base_lr = int(tcfg["epochs"]), float(tcfg["lr"])
    n_batches = n_tr // bs if tcfg.get("drop_last", True) else -(-n_tr // bs)
    total_steps = epochs * n_batches
    schedule = tcfg.get("lr_schedule", "constant")
    warmup_steps = int(round(float(tcfg.get("warmup_epochs", 0)) * n_batches))
    min_ratio = float(tcfg.get("min_lr_ratio", 0.0))

    opt = torch.optim.Adam(model.parameters(), lr=base_lr, betas=tuple(float(b) for b in tcfg["betas"]),
                           weight_decay=float(tcfg.get("weight_decay", 0.0)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_factor(s, total_steps, warmup_steps, min_ratio, schedule))
    gen = torch.Generator().manual_seed(seed)   # same batch order for both routes

    select_by = tcfg.get("select_by", "val_loss")
    mode = metric_mode(select_by, tcfg.get("select_mode", "auto"))
    es = tcfg.get("early_stop", {}) or {}
    stopper = EarlyStopper(mode, int(es.get("patience", 0)), int(es.get("min_epochs", 0)), float(es.get("min_delta", 0.0)))
    own_val = "val_mse" if route == "mse" else "val_contrastive"
    log.info(f"lr={base_lr:g} schedule={schedule} warmup_steps={warmup_steps} min_lr_ratio={min_ratio} "
             f"steps/epoch={n_batches} | select_by={select_by} ({mode}) early_stop={es}")

    history: list[dict] = []
    metrics_path, steps_path = res_dir / "metrics.csv", res_dir / "steps.csv"
    log_steps = bool(mcfg.get("log_steps", True))
    if log_steps:
        with open(steps_path, "w", newline="") as f:
            csv.writer(f).writerow(["step", "epoch", "lr", "loss", "grad_norm"])
    params = [p for p in model.parameters() if p.requires_grad]
    step, stop_reason = 0, "max_epochs"
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, generator=gen)
        tot, cnt, gsum, step_rows = 0.0, 0, 0.0, []
        for bi in range(n_batches):
            idx = perm[bi * bs : (bi + 1) * bs].to(dev)
            if dual:
                z_e, r_hat = model.embed_both(x_tr[idx], detach=map_detach)
                l_map, _ = mapping_loss(r_hat, y_tr[idx] - mu_raw, radius, map_kind)
                loss = compute_loss(route, z_e, y_tr[idx], tau) + map_w * l_map
            else:
                z_e = model.embed(x_tr[idx])
                loss = compute_loss(route, z_e, y_tr[idx], tau)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(params, float("inf")))   # measured only, never clipped
            lr_now = opt.param_groups[0]["lr"]
            opt.step()
            sched.step()
            lv = loss.item()
            tot += lv * idx.numel()
            cnt += idx.numel()
            gsum += gnorm
            step_rows.append((step, epoch, lr_now, lv, gnorm))
            step += 1
        if log_steps:
            with open(steps_path, "a", newline="") as f:
                csv.writer(f).writerows(step_rows)

        row = {"epoch": epoch, "lr": step_rows[-1][2], "train_loss": tot / cnt, "grad_norm": gsum / n_batches}
        row.update(evaluate(model, x_va, y_va, bs, tau, "val"))
        row.update(evaluate(model, x_sub, y_sub, bs, tau, "trsub"))
        row["val_loss"] = row[own_val]
        row["elapsed_s"] = round(time.time() - t_start, 2)
        if select_by not in row:
            raise KeyError(f"train.select_by={select_by} is not a logged metric; choose from {sorted(row)}")

        improved, should_stop = stopper.update(epoch, row[select_by])
        row["improved"] = int(improved)
        history.append(row)
        _write_csv(metrics_path, history)

        ckpt = {"model": model.state_dict(), "epoch": epoch, "metrics": row, "config": cfg, "route": route,
                "seed": seed, "split": data["split_meta"], "git": git_info(), "select_by": select_by}
        if improved:
            _atomic_save(ckpt, ckpt_dir / "best.pt")     # best model is on disk before anything else happens
        _atomic_save({**ckpt, "optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "step": step},
                     ckpt_dir / "last.pt")
        log.info(f"ep {epoch:3d} | lr {row['lr']:.2e} | train {row['train_loss']:.4f} | val {row['val_loss']:.4f} "
                 f"| val top1 {row['val_top1']:.3f} top5 {row['val_top5']:.3f} mrr {row['val_mrr']:.3f} "
                 f"| trsub top5 {row['trsub_top5']:.3f} | cos {row['val_cos']:.3f}"
                 + (f" | map: rel-mse {row['val_map_rel_mse']:.3f} dir-cos {row['val_map_cos']:.3f} "
                    f"mapped cos {row['val_mapped_cos']:.3f} top5 {row['val_mapped_top5']:.3f}" if dual else "")
                 + f"{'  *best' if improved else f'  (no gain x{stopper.bad_epochs})'}")
        if should_stop:
            stop_reason = "early_stop"
            log.info(f"early stop at epoch {epoch}: {select_by} has not improved for {stopper.bad_epochs} epochs")
            break

    train_time = round(time.time() - t_start, 2)
    best_epoch = stopper.best_epoch
    best_row = history[best_epoch - 1]

    # ---- artifacts at the best epoch, for later visualisation / interpretation
    best = torch.load(ckpt_dir / "best.pt", map_location=dev, weights_only=False)
    model.load_state_dict(best["model"])
    m_best, z_va = evaluate(model, x_va, y_va, bs, tau, "val", return_z=True)
    reloaded = m_best.get(own_val if select_by == "val_loss" else select_by)   # None if a non-val metric is monitored
    reload_ok = reloaded is None or abs(reloaded - best_row[select_by]) < 1e-5
    if not reload_ok:
        log.warning("metrics of the reloaded best checkpoint differ from the logged row")
    rank, sim = retrieval_ranks(z_va, y_va)
    k = min(10, n_va)
    top = sim.topk(k, dim=1).indices.cpu().numpy()
    rank_np, sim_np = rank.cpu().numpy(), sim.cpu().numpy()
    if mcfg.get("save_val_predictions", True):
        np.savez_compressed(
            res_dir / "val_predictions.npz",
            z_eeg=z_va.cpu().numpy().astype(np.float32), sim=sim_np.astype(np.float16), rank=rank_np,
            topk=top, cond_idx=np.asarray(va_idx), epoch=best_epoch,
        )
    man = pd.read_csv(Path(cfg["paths"]["processed_dir"]) / "manifest_train.csv").set_index("cond_idx")
    va_cond = np.asarray(va_idx)
    rows = []
    for i in range(n_va):
        t5 = va_cond[top[i, : min(5, k)]]
        rows.append({
            "val_pos": i, "cond_idx": int(va_cond[i]), "concept": man.at[int(va_cond[i]), "concept_name"],
            "img_name": man.at[int(va_cond[i]), "img_name"], "rank": int(rank_np[i]),
            "sim_true": round(float(sim_np[i, i]), 5), "sim_top1": round(float(sim_np[i, top[i, 0]]), 5),
            "top1_cond_idx": int(t5[0]), "top1_img": man.at[int(t5[0]), "img_name"],
            "top5_concepts": "|".join(man.at[int(c), "concept_name"] for c in t5),
        })
    _write_csv(res_dir / "val_ranks.csv", rows)

    summary = {
        "name": name, "tag": exp.get("tag"), "route": route, "seed": seed, "subject": cfg["subject"],
        "lr": base_lr, "lr_schedule": schedule, "warmup_epochs": float(tcfg.get("warmup_epochs", 0)),
        "min_lr_ratio": min_ratio, "batch_size": bs, "max_epochs": epochs, "epochs_run": len(history),
        "stop_reason": stop_reason, "early_stop": es,
        "select_by": select_by, "select_mode": mode, "best_value": best_row[select_by],
        "best_epoch": best_epoch, "best_metrics": best_row, "final_metrics": history[-1],
        "best_reload_matches_log": bool(reload_ok), "baselines": baselines,
        "train_time_s": train_time, "n_params": n_params, "steps_per_epoch": n_batches, "device": str(dev),
        "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
        "torch": torch.__version__, "split": data["split_meta"], "git": git_info(),
        "checkpoint_best": str(ckpt_dir / "best.pt"), "checkpoint_last": str(ckpt_dir / "last.pt"),
        "files": ["config.yaml", "train.log", "steps.csv", "metrics.csv", "summary.json", "val_ranks.csv",
                  "val_predictions.npz"],
        "finished": now_str(),
    }
    save_json(summary, res_dir / "summary.json")
    log.info(f"done: best epoch {best_epoch} ({select_by}={best_row[select_by]:.4f}), stop={stop_reason}, "
             f"epochs run {len(history)}; results -> {res_dir}")
    return summary
