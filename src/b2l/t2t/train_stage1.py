"""Stage 1 of Thought2Text: train ChannelNet with CLIP image-embedding MSE + 40-class object CE.

Follows `abhijitmishra/Thought2Text/train_eeg_classifier.py` with clean provenance,
deterministic checkpointing, validation-only model selection (best `val_acc`), and
per-subject test diagnostics.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
import shutil
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..config import dump_config
from ..hf_utils import pick_device
from ..utils import get_logger, git_info, now_str, save_json, set_seed, sha256_file
from .channelnet import ChannelNetConfig, ChannelNetEncoder
from .dataset import (
    CVPR2017TrialDataset,
    extract_or_load_clip_embeddings,
    load_raw_cvpr2017,
    load_split_indices,
)
from .protocol import resolve_protocol


def _lr_multiplier(step: int, total_steps: int, warmup_ratio: float, scheduler_type: str) -> float:
    warmup_steps = max(1, int(total_steps * warmup_ratio)) if warmup_ratio > 0 else 0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    if scheduler_type == "constant":
        return 1.0
    if scheduler_type == "cosine":
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))
    raise ValueError(f"Unsupported lr_scheduler_type: {scheduler_type!r}")


@torch.no_grad()
def evaluate_stage1(
    model: ChannelNetEncoder,
    loader: DataLoader,
    device: torch.device,
    mse_weight: float,
    ce_weight: float,
) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0
    total_mse = 0.0
    total_ce = 0.0
    total_cos = 0.0
    n_samples = 0
    n_correct = 0
    per_subject: dict[int, list[int]] = {}

    for batch in loader:
        eeg = batch["eeg"].to(device)
        clip_emb = batch["clip_embed"].to(device).float()
        labels = batch["label"].to(device).long()
        subjects = batch["subject"].tolist()

        emb, logits = model(eeg)
        mse = F.mse_loss(emb, clip_emb)
        ce = F.cross_entropy(logits, labels)
        loss = mse_weight * mse + ce_weight * ce

        bsz = int(eeg.size(0))
        preds = logits.argmax(dim=1)
        correct_mask = (preds == labels).cpu().tolist()
        cos = F.cosine_similarity(emb, clip_emb, dim=-1).sum().item()

        total_loss += float(loss.item()) * bsz
        total_mse += float(mse.item()) * bsz
        total_ce += float(ce.item()) * bsz
        total_cos += float(cos)
        n_samples += bsz
        n_correct += sum(int(c) for c in correct_mask)
        for sub, ok in zip(subjects, correct_mask):
            st = per_subject.setdefault(int(sub), [0, 0])
            st[0] += int(ok)
            st[1] += 1

    denom = max(1, n_samples)
    return {
        "n": n_samples,
        "loss": total_loss / denom,
        "mse": total_mse / denom,
        "ce": total_ce / denom,
        "acc": n_correct / denom,
        "cos_sim": total_cos / denom,
        "per_subject_acc": {
            f"subject-{s}": round(c / max(1, t), 4) for s, (c, t) in sorted(per_subject.items())
        },
    }


def run_t2t_stage1(
    cfg: dict[str, Any],
    clip_embeddings: torch.Tensor | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Train and evaluate Stage-1 ChannelNet encoder; returns summary dict.

    `resume=True`: the state after every finished epoch is saved, and a restarted run with the same settings
    continues with the next epoch (see `resume.py`).
    """
    proto = resolve_protocol(cfg)
    s1p = proto["stage1"]
    data_cfg = cfg["data"]
    tr_cfg = cfg.get("train", {})
    kd_cfg = tr_cfg.get("token_objective")
    exp_cfg = cfg["experiment"]

    seed = int(exp_cfg.get("seed", 42))
    set_seed(seed)

    dev = pick_device(tr_cfg.get("device", "auto"))
    subject = int(data_cfg.get("subject", 0))
    split_num = int(data_cfg.get("split_num", 0))
    time_low = int(data_cfg.get("time_low", 20))
    time_high = int(data_cfg.get("time_high", 460))
    len_min = int(data_cfg.get("len_min", 450))
    len_max = int(data_cfg.get("len_max", 600))

    out_root = Path(exp_cfg["output_root"])
    run_name = str(exp_cfg["name"])
    res_dir = out_root / "results" / "t2t" / "stage1" / run_name
    ckpt_dir = out_root / "checkpoints" / "t2t" / "stage1" / run_name
    res_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log = get_logger(f"t2t_stage1_{run_name}", res_dir / "train.log")

    splits_path = data_cfg["splits_all_path"] if subject == 0 else data_cfg["splits_single_path"]
    raw = load_raw_cvpr2017(data_cfg["eeg_dataset"], subject=subject)
    if clip_embeddings is None:
        clip_embeddings = extract_or_load_clip_embeddings(
            image_names=raw.images,
            image_dir=data_cfg["image_dir"],
            clip_model_name=data_cfg.get("clip_model", "openai/clip-vit-base-patch32"),
            image_variant=data_cfg.get("image_variant", "sketch"),
            cache_path=data_cfg.get("clip_cache_path"),
            device=dev,
            batch_size=int(data_cfg.get("clip_batch_size", 64)),
        )

    split_datasets: dict[str, CVPR2017TrialDataset] = {}
    split_counts: dict[str, int] = {}
    for split in ("train", "val", "test"):
        idx, dropped = load_split_indices(raw, splits_path, split, split_num, len_min, len_max,
                                          align=str(proto["splits"]["single_split_align"]))
        split_datasets[split] = CVPR2017TrialDataset(
            raw=raw,
            indices=idx,
            image_dir=data_cfg["image_dir"],
            clip_embeddings=clip_embeddings,
            time_low=time_low,
            time_high=time_high,
            load_captions=bool(kd_cfg and kd_cfg["group"] in "CDEF" and split == "train"),
        )
        split_counts[split] = len(idx)
        log.info(f"split={split}: kept={len(idx)} (dropped_by_len={dropped})")

    batch_size = int(tr_cfg.get("batch_size", 16))
    epochs = int(tr_cfg.get("epochs", 100))
    lr = float(tr_cfg.get("lr", s1p["lr"]))
    weight_decay = float(tr_cfg.get("weight_decay", 0.001))
    max_grad_norm = float(tr_cfg.get("max_grad_norm", 0.3))
    warmup_ratio = float(tr_cfg.get("warmup_ratio", 0.3))
    scheduler_type = str(tr_cfg.get("lr_scheduler_type", "constant"))
    mse_weight = float(tr_cfg.get("mse_weight", s1p["mse_weight"]))
    ce_weight = float(tr_cfg.get("ce_weight", s1p["ce_weight"]))
    val_drop_last = bool(tr_cfg.get("val_drop_last", s1p["val_drop_last"]))
    val_shuffle = bool(tr_cfg.get("val_shuffle", s1p["val_shuffle"]))

    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(
        split_datasets["train"],
        batch_size=batch_size,
        shuffle=True,
        drop_last=len(split_datasets["train"]) >= batch_size,
        generator=g,
    )
    val_loader = DataLoader(
        split_datasets["val"],
        batch_size=batch_size,
        shuffle=val_shuffle,
        drop_last=val_drop_last and len(split_datasets["val"]) >= batch_size,
    )
    test_loader = DataLoader(
        split_datasets["test"],
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
    )

    mcfg_dict = dict(cfg.get("model", {}))
    mcfg_dict.setdefault("input_height", int(raw.records[0]["eeg"].size(0)))
    mcfg_dict.setdefault("input_width", time_high - time_low)
    mcfg_dict.setdefault("embedding_size", int(clip_embeddings.shape[1]))
    mcfg_dict.setdefault("num_classes", max(40, len(raw.id2label)))
    model_cfg = ChannelNetConfig.from_dict(mcfg_dict)
    model = ChannelNetEncoder(model_cfg).to(dev)

    objective = None
    if kd_cfg:
        from .token_kd import TokenObjective

        # Loading a frozen backbone and instantiating its projector may consume RNG.
        # Preserve the classifier/dropout stream of the paired baseline.
        with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
            objective = TokenObjective(kd_cfg, proto, dev, split_datasets["train"])

    # Optional: continue from an existing Stage-1 checkpoint (weights, classifier and BatchNorm statistics).
    # The model above is still built first, so the random-number stream is the same with and without it.
    init_ckpt = tr_cfg.get("init_checkpoint")
    if init_ckpt:
        init_sha = sha256_file(init_ckpt)
        if tr_cfg.get("init_checkpoint_sha256") and init_sha != tr_cfg["init_checkpoint_sha256"]:
            raise ValueError(f"init_checkpoint sha256 {init_sha} differs from the configured one")
        init_blob = torch.load(init_ckpt, map_location="cpu", weights_only=False)
        if init_blob.get("protocol") != proto["name"] or init_blob["model_config"] != model_cfg.to_dict():
            raise ValueError("init_checkpoint was trained with another protocol or model configuration")
        model.load_state_dict(init_blob["model"])
        log.info(f"init: loaded {init_ckpt} (epoch {init_blob.get('epoch')}, sha256 {init_sha})")

    # Optional picture-level contrastive term (instance_contrastive.py). mode "none" only logs both values.
    ic_cfg = tr_cfg.get("instance_contrastive")
    contrast = None
    val_bank = None
    if ic_cfg:
        from .instance_contrastive import (ContrastiveTerm, ImageBank, cosine_matrix, embed_split, image_means,
                                           retrieval_per_trial)

        contrast = ContrastiveTerm(ic_cfg, ImageBank.from_dataset(split_datasets["train"]).to(dev))
        val_bank = ImageBank.from_dataset(split_datasets["val"])       # evaluation candidates only
        log.info(f"instance_contrastive: mode={contrast.mode} weight={contrast.weight:.6g} "
                 f"tau={contrast.temperature} train bank={len(contrast.bank)} pictures, "
                 f"val candidates={len(val_bank)} pictures")
    save_epochs = bool(tr_cfg.get("save_epoch_checkpoints", False))
    skip_test = bool(tr_cfg.get("skip_test_eval", False))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = max(1, epochs * len(train_loader))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: _lr_multiplier(step, total_steps, warmup_ratio, scheduler_type),
    )

    n_params = sum(p.numel() for p in model.parameters())
    log.info(
        f"Stage 1 ({proto['name']}) | device={dev} | params={n_params:,} | "
        f"epochs={epochs} bs={batch_size} lr={lr} mse_w={mse_weight} ce_w={ce_weight}"
    )

    resolved_cfg = dict(cfg)
    resolved_cfg["resolved_protocol"] = proto
    resolved_cfg["model"] = model_cfg.to_dict()
    dump_config(resolved_cfg, res_dir / "config.yaml")

    metrics_rows: list[dict[str, Any]] = []
    best_val_acc = -1.0
    best_epoch = 0
    best_val_metrics: dict[str, Any] = {}
    t0 = time.time()

    def _save_ckpt(path: Path, epoch: int, val_m: dict[str, Any]) -> None:
        torch.save(
            {
                "model": model.state_dict(),
                "model_config": model_cfg.to_dict(),
                "id2label": {str(k): v for k, v in raw.id2label.items()},
                "epoch": epoch,
                "val_metrics": val_m,
                "protocol": proto["name"],
                "config": resolved_cfg,
                "git": git_info(),
                "created": now_str(),
            },
            path,
        )

    start_epoch = 1
    state_path = ckpt_dir / "resume_state.pt"
    state_key = None
    if resume:
        from .resume import load_epoch_state, save_epoch_state, set_rng_state, stage1_key

        state_key = {"cfg": stage1_key(cfg), "splits": split_counts, "epochs": epochs}
        st = load_epoch_state(state_path, state_key)
        if st is not None and (ckpt_dir / "best.pt").exists():
            model.load_state_dict(st["model"])
            optimizer.load_state_dict(st["optimizer"])
            scheduler.load_state_dict(st["scheduler"])
            g.set_state(st["loader_generator"])
            metrics_rows = st["metrics_rows"]
            best_val_acc, best_epoch, best_val_metrics = st["best_val_acc"], st["best_epoch"], st["best_val_metrics"]
            set_rng_state(st["rng"])
            start_epoch = int(st["epoch"]) + 1
            log.info(f"resume: continuing after epoch {st['epoch']}/{epochs} (best={best_val_acc:.4f} @ ep {best_epoch})")

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        tr_loss = 0.0
        tr_mse = 0.0
        tr_ce = 0.0
        tr_correct = 0
        tr_n = 0
        tr_nce = {"global": 0.0, "same_class": 0.0}
        tr_norm = 0.0

        for batch in train_loader:
            eeg = batch["eeg"].to(dev)
            clip_emb = batch["clip_embed"].to(dev).float()
            labels = batch["label"].to(dev).long()

            optimizer.zero_grad(set_to_none=True)
            emb, logits = model(eeg)
            mse = F.mse_loss(emb, clip_emb)
            ce = F.cross_entropy(logits, labels)
            align = objective.alignment(emb, clip_emb, batch) if objective else mse_weight * mse
            loss = align + ce_weight * ce
            if contrast is not None:
                added, nce_values = contrast(emb, batch["image_id"])
                if added is not None:
                    loss = loss + added
            loss.backward()
            if max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            scheduler.step()

            bsz = int(eeg.size(0))
            tr_loss += float(loss.item()) * bsz
            tr_mse += float(mse.item()) * bsz
            tr_ce += float(ce.item()) * bsz
            tr_correct += int((logits.argmax(dim=1) == labels).sum().item())
            tr_n += bsz
            if contrast is not None:
                for k, val in nce_values.items():
                    tr_nce[k] += val * bsz
                tr_norm += float(emb.detach().norm(dim=-1).sum())

        val_m = evaluate_stage1(model, val_loader, dev, mse_weight, ce_weight)
        row = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": tr_loss / max(1, tr_n),
            "train_mse": tr_mse / max(1, tr_n),
            "train_ce": tr_ce / max(1, tr_n),
            "train_acc": tr_correct / max(1, tr_n),
            "val_loss": val_m["loss"],
            "val_mse": val_m["mse"],
            "val_ce": val_m["ce"],
            "val_acc": val_m["acc"],
            "val_cos_sim": val_m["cos_sim"],
        }
        if contrast is not None:
            # validation retrieval with the encoder in eval mode; repeated trials of a picture are averaged first
            rep_val = embed_split(model, split_datasets["val"], dev)
            col = np.asarray([val_bank.row_of[int(i)] for i in rep_val["image_id"]])
            per_trial = retrieval_per_trial(cosine_matrix(rep_val["z"], val_bank.raw.numpy()), col,
                                            val_bank.labels.numpy())
            keys = ("global_top1", "global_top5", "global_mrr", "class_top1", "class_mrr", "class_pairwise",
                    "class_cos_margin")
            _, table = image_means(per_trial, rep_val["image_id"], keys)
            row.update({
                "train_infonce_global": tr_nce["global"] / max(1, tr_n),
                "train_infonce_same_class": tr_nce["same_class"] / max(1, tr_n),
                "train_z_norm": tr_norm / max(1, tr_n),
                "val_z_norm": float(np.linalg.norm(rep_val["z"], axis=1).mean()),
                **{f"val_{k}": float(x) for k, x in zip(keys, np.nanmean(table, axis=0))},
            })
        metrics_rows.append(row)

        if val_m["acc"] > best_val_acc:
            best_val_acc = val_m["acc"]
            best_epoch = epoch
            best_val_metrics = val_m
            _save_ckpt(ckpt_dir / "best.pt", epoch, val_m)
        if contrast is not None:
            log.info(f"epoch {epoch:3d}/{epochs} | train mse={row['train_mse']:.4f} ce={row['train_ce']:.4f} "
                     f"infonce global={row['train_infonce_global']:.4f} same_class={row['train_infonce_same_class']:.4f} "
                     f"|z|={row['train_z_norm']:.2f} | val acc={val_m['acc']:.4f} mse={val_m['mse']:.4f} "
                     f"class_pairwise={row['val_class_pairwise']:.4f} class_mrr={row['val_class_mrr']:.4f} "
                     f"global_top5={row['val_global_top5']:.4f}")
        if save_epochs:
            _save_ckpt(ckpt_dir / f"epoch_{epoch:02d}.pt", epoch, {**val_m, **{k: v for k, v in row.items() if k.startswith("val_")}})

        if epoch == 1 or epoch % max(1, epochs // 10) == 0 or epoch == epochs:
            log.info(
                f"epoch {epoch:3d}/{epochs} | train loss={row['train_loss']:.4f} acc={row['train_acc']:.4f} | "
                f"val mse={val_m['mse']:.4f} ce={val_m['ce']:.4f} acc={val_m['acc']:.4f} "
                f"cos={val_m['cos_sim']:.4f} (best={best_val_acc:.4f} @ ep {best_epoch})"
            )

        if resume:
            save_epoch_state(state_path, state_key, {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "loader_generator": g.get_state(),
                "metrics_rows": metrics_rows,
                "best_val_acc": best_val_acc,
                "best_epoch": best_epoch,
                "best_val_metrics": best_val_metrics,
            })
            if save_epochs:      # keep the full restart state of every epoch (optimizer, schedule, data order, RNG)
                shutil.copyfile(state_path, ckpt_dir / f"resume_state_epoch_{epoch:02d}.pt")

    _save_ckpt(ckpt_dir / "last.pt", epochs, metrics_rows[-1])

    # Load best checkpoint (selected strictly on validation) and evaluate once on test split.
    best_blob = torch.load(ckpt_dir / "best.pt", map_location=dev, weights_only=False)
    model.load_state_dict(best_blob["model"])
    if skip_test:      # pilots that select on validation only never look at the test split
        test_m = None
        log.info(f"BEST (epoch {best_epoch}) val acc={best_val_acc:.4f}; test split not evaluated (skip_test_eval)")
    else:
        test_m = evaluate_stage1(model, test_loader, dev, mse_weight, ce_weight)
        log.info(
            f"BEST (epoch {best_epoch}) test: acc={test_m['acc']:.4f} mse={test_m['mse']:.4f} "
            f"ce={test_m['ce']:.4f} cos={test_m['cos_sim']:.4f} | per_subject={test_m['per_subject_acc']}"
        )

    with open(res_dir / "metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics_rows[0].keys()))
        writer.writeheader()
        writer.writerows(metrics_rows)

    save_json({str(k): v for k, v in raw.id2label.items()}, ckpt_dir / "id2label.json")
    save_json({str(k): v for k, v in raw.id2label.items()}, res_dir / "id2label.json")

    summary = {
        "stage": "t2t_stage1",
        "name": run_name,
        "protocol": proto["name"],
        "subject": subject,
        "seed": seed,
        "n_params": n_params,
        "split_counts": split_counts,
        "best_epoch": best_epoch,
        "best_val": best_val_metrics,
        "test": test_m,
        "checkpoint_best": str(ckpt_dir / "best.pt"),
        "checkpoint_last": str(ckpt_dir / "last.pt"),
        "init_checkpoint": str(init_ckpt) if init_ckpt else None,
        "init_checkpoint_sha256": init_sha if init_ckpt else None,
        "seconds": round(time.time() - t0, 1),
        "git": git_info(),
        "created": now_str(),
    }
    save_json(summary, res_dir / "summary.json")
    if resume:
        state_path.unlink(missing_ok=True)
    return summary
