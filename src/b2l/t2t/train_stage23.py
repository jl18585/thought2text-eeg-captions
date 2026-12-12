"""Stage 2 (image CLIP priming) and Stage 3 (EEG adaptation) for Thought2Text.

Follows `abhijitmishra/Thought2Text/finetune_llm.py`:
- Freezes both Stage-1 `ChannelNetEncoder` and the LLM; trains ONLY `mm_proj`.
- Stage 2 trains `mm_proj` on 512-d CLIP embeddings of all training `_sketch.JPEG` images
  (`subject=0`, `block_splits_by_image_all.pth`) and caches the Stage-2 projector checkpoint
  so all subjects (`subject=0` and `subject=1..6`) reuse the exact same Stage-2 warm start.
- Stage 3 loads the Stage-2 projector (or fresh random init for `NO_STAGE2`), extracts Stage-1
  EEG embeddings (optionally applying Thought2Text's `Filter` to keep only correctly classified
  training samples), and fine-tunes `mm_proj` on EEG embeddings.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
import time
from typing import Any

import torch
from torch.utils.data import DataLoader

from ..config import dump_config
from ..hf_utils import pick_device
from ..utils import get_logger, git_info, now_str, save_json, set_seed, sha256_file
from .channelnet import ChannelNetEncoder
from .dataset import (
    CVPR2017TrialDataset,
    PrecomputedEmbedDataset,
    build_stage2_dataset,
    build_stage3_dataset,
    extract_or_load_clip_embeddings,
    load_raw_cvpr2017,
    load_split_indices,
)
from .projector_lm import Thought2TextProjectorLM, build_training_example, load_frozen_llm
from .protocol import resolve_protocol


def llm_slug(model_name: str) -> str:
    return model_name.rstrip("/").split("/")[-1]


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


def _pretokenize_rows(
    ds: PrecomputedEmbedDataset,
    tok,
    proto: dict[str, Any],
    model_name: str,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rows = []
    trunc_pre = 0
    trunc_suf = 0
    for i in range(len(ds)):
        item = ds[i]
        ex = build_training_example(tok, item["label_string"], item["caption"], proto, model_name=model_name)
        trunc_pre += ex["audit"].author_truncated_prefix_tokens
        trunc_suf += ex["audit"].author_truncated_suffix_tokens
        rows.append(
            {
                "mm_embed": item["mm_embed"],
                "pre_ids": ex["pre_ids"],
                "suf_ids": ex["suf_ids"],
                "pre_labels": ex["pre_labels"],
                "suf_labels": ex["suf_labels"],
            }
        )
    return rows, {
        "n_examples": len(rows),
        "total_truncated_prefix_tokens": trunc_pre,
        "total_truncated_suffix_tokens": trunc_suf,
    }


def _collate_projector_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "mm_embeds": torch.stack([b["mm_embed"] for b in batch], dim=0),
        "pre_ids": [b["pre_ids"] for b in batch],
        "suf_ids": [b["suf_ids"] for b in batch],
        "pre_labels": [b["pre_labels"] for b in batch],
        "suf_labels": [b["suf_labels"] for b in batch],
    }


@torch.no_grad()
def _eval_projector(wrapper: Thought2TextProjectorLM, loader: DataLoader) -> float:
    wrapper.mm_proj.eval()
    total_loss = 0.0
    n = 0
    for batch in loader:
        loss = wrapper.compute_loss(
            batch["mm_embeds"],
            batch["pre_ids"],
            batch["suf_ids"],
            batch["pre_labels"],
            batch["suf_labels"],
        )
        bsz = int(batch["mm_embeds"].shape[0])
        total_loss += float(loss.item()) * bsz
        n += bsz
    return total_loss / max(1, n)


def _train_projector_stage(
    wrapper: Thought2TextProjectorLM,
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    *,
    epochs: int,
    batch_size: int,
    grad_accum: int,
    lr: float,
    weight_decay: float,
    warmup_ratio: float,
    scheduler_type: str,
    max_grad_norm: float,
    seed: int,
    log,
    stage_label: str,
    resume_path: Path | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], list[dict[str, Any]]]:
    """Train the projector. With `resume_path` the state after every finished epoch is saved there, and a run
    restarted from the same initial projector with the same settings continues with the next epoch."""
    resume_key = None
    if resume_path is not None:
        from .resume import load_epoch_state, save_epoch_state, set_rng_state, state_dict_sha

        resume_key = {
            "stage": stage_label, "n_train": len(train_rows), "n_val": len(val_rows), "epochs": epochs,
            "batch_size": batch_size, "grad_accum": grad_accum, "lr": lr, "weight_decay": weight_decay,
            "warmup_ratio": warmup_ratio, "scheduler_type": scheduler_type, "max_grad_norm": max_grad_norm,
            "seed": seed, "init_sha256": state_dict_sha(wrapper.mm_proj.state_dict()),
        }
    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(
        train_rows,
        batch_size=batch_size,
        shuffle=True,
        drop_last=len(train_rows) >= batch_size,
        collate_fn=_collate_projector_batch,
        generator=g,
    )
    val_loader = DataLoader(
        val_rows,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        collate_fn=_collate_projector_batch,
    )

    optimizer = torch.optim.AdamW(wrapper.mm_proj.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = max(1, math.ceil(len(train_loader) / max(1, grad_accum)))
    total_opt_steps = max(1, epochs * steps_per_epoch)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: _lr_multiplier(step, total_opt_steps, warmup_ratio, scheduler_type),
    )

    best_val = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in wrapper.mm_proj.state_dict().items()}
    history: list[dict[str, Any]] = []

    start_epoch = 1
    st = load_epoch_state(resume_path, resume_key) if resume_path is not None else None
    if st is not None:
        wrapper.mm_proj.load_state_dict(st["mm_proj"])
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        g.set_state(st["loader_generator"])
        best_val, best_state, history = st["best_val"], st["best_state"], st["history"]
        set_rng_state(st["rng"])
        start_epoch = int(st["epoch"]) + 1
        log.info(f"[{stage_label}] resume: continuing after epoch {st['epoch']}/{epochs}")
    else:
        val0 = _eval_projector(wrapper, val_loader) if val_rows else float("nan")
        history.append({"epoch": 0, "train_loss": float("nan"), "val_loss": val0, "lr": lr})
        log.info(f"[{stage_label}] epoch 0 (init) | val_loss={val0:.4f}")

    for epoch in range(start_epoch, epochs + 1):
        wrapper.mm_proj.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_seen = 0

        for step_idx, batch in enumerate(train_loader, start=1):
            loss = wrapper.compute_loss(
                batch["mm_embeds"],
                batch["pre_ids"],
                batch["suf_ids"],
                batch["pre_labels"],
                batch["suf_labels"],
            )
            bsz = int(batch["mm_embeds"].shape[0])
            running_loss += float(loss.item()) * bsz
            n_seen += bsz

            (loss / float(max(1, grad_accum))).backward()
            if step_idx % grad_accum == 0 or step_idx == len(train_loader):
                if max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(wrapper.mm_proj.parameters(), max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        train_loss = running_loss / max(1, n_seen)
        val_loss = _eval_projector(wrapper, val_loader) if val_rows else float("nan")
        cur_lr = float(optimizer.param_groups[0]["lr"])
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "lr": cur_lr})
        log.info(f"[{stage_label}] epoch {epoch}/{epochs} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | lr={cur_lr:.2e}")

        if not math.isnan(val_loss) and val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in wrapper.mm_proj.state_dict().items()}

        if resume_path is not None:
            save_epoch_state(resume_path, resume_key, {
                "epoch": epoch,
                "mm_proj": {k: v.detach().cpu().clone() for k, v in wrapper.mm_proj.state_dict().items()},
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "loader_generator": g.get_state(),
                "best_val": best_val,
                "best_state": best_state,
                "history": history,
            })

    last_state = {k: v.detach().cpu().clone() for k, v in wrapper.mm_proj.state_dict().items()}
    return last_state, best_state, history


def run_t2t_stage23(
    cfg: dict[str, Any],
    *,
    no_stage2: bool = False,
    subject_override: int | None = None,
    stage1_ckpt_override: str | Path | None = None,
    llm_and_tok: tuple[torch.nn.Module, Any] | None = None,
    clip_embeddings: torch.Tensor | None = None,
    stage2_only: bool = False,
    force_stage2: bool = False,
    resume: bool = False,
) -> dict[str, Any]:
    """Run Stage 2 (unless `no_stage2`) and Stage 3 projector training for Thought2Text.

    `resume=True`: Stage 2 and Stage 3 each save their state after every finished epoch and continue from it
    when the run is restarted with the same settings (see `resume.py`).
    """
    proto = resolve_protocol(cfg)
    data_cfg = cfg["data"]
    llm_cfg = cfg["llm"]
    tr_cfg = cfg.get("train", {})
    exp_cfg = cfg["experiment"]

    seed = int(exp_cfg.get("seed", 42))
    set_seed(seed)

    dev = pick_device(llm_cfg.get("device", "auto"))
    subject = int(data_cfg.get("subject", 0) if subject_override is None else subject_override)
    split_num = int(data_cfg.get("split_num", 0))
    time_low = int(data_cfg.get("time_low", 20))
    time_high = int(data_cfg.get("time_high", 460))
    len_min = int(data_cfg.get("len_min", 450))
    len_max = int(data_cfg.get("len_max", 600))

    model_name = str(llm_cfg["name"])
    slug = llm_slug(model_name)
    tag = str(exp_cfg["tag"])
    out_root = Path(exp_cfg["output_root"])

    scope = "all" if subject == 0 else f"subject-{subject}"
    mode_name = "no_stage2" if no_stage2 else "all"
    run_dir = out_root / "results" / "t2t" / tag / slug / proto["name"] / scope / mode_name
    ckpt_dir = out_root / "checkpoints" / "t2t" / tag / slug / proto["name"] / scope / mode_name
    stage2_ckpt_dir = out_root / "checkpoints" / "t2t" / tag / slug / proto["name"] / "stage2_shared"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    stage2_ckpt_dir.mkdir(parents=True, exist_ok=True)

    log = get_logger(f"t2t_s23_{slug}_{proto['name']}_{scope}_{mode_name}", run_dir / "train.log")

    # ---- Load Stage-1 EEG encoder checkpoint ----
    s1_ckpt_path = Path(stage1_ckpt_override or cfg["stage1"]["checkpoint"])
    s1_sha = sha256_file(s1_ckpt_path)
    s1_blob = torch.load(s1_ckpt_path, map_location="cpu", weights_only=False)
    eeg_encoder = ChannelNetEncoder.from_config(s1_blob["model_config"])
    eeg_encoder.load_state_dict(s1_blob["model"])
    eeg_encoder.requires_grad_(False)
    id2label = {int(k): str(v) for k, v in s1_blob["id2label"].items()}
    embed_dim = int(s1_blob["model_config"]["embedding_size"])

    # ---- Load frozen LLM + projector ----
    t0 = time.time()
    if llm_and_tok is not None:
        llm, tok = llm_and_tok
    else:
        llm, tok = load_frozen_llm(
            model_name=model_name,
            dtype_name=str(llm_cfg.get("dtype", "bfloat16")),
            device=dev,
            load_in_8bit=bool(llm_cfg.get("load_in_8bit", False)),
            gradient_checkpointing=bool(llm_cfg.get("gradient_checkpointing", True)),
        )
    n_soft_tokens = int(tr_cfg.get("n_soft_tokens", 1))
    wrapper = Thought2TextProjectorLM(llm=llm, tok=tok, embed_dim=embed_dim, n_soft_tokens=n_soft_tokens)
    wrapper.mm_proj.to(wrapper.llm_device)
    if bool(llm_cfg.get("load_in_8bit", False)):
        from ..hf_utils import torch_dtype as _torch_dtype

        wrapper.loss_autocast_dtype = _torch_dtype(str(llm_cfg.get("dtype", "bfloat16")))
        log.info(f"8-bit LLM: loss computed under autocast({wrapper.loss_autocast_dtype})")
    log.info(
        f"Loaded LLM={model_name} ({wrapper.llm_dtype} on {wrapper.llm_device}) | "
        f"protocol={proto['name']} | scope={scope} | mode={mode_name} | "
        f"trainable projector params={sum(p.numel() for p in wrapper.mm_proj.parameters()):,}"
    )

    batch_size = int(tr_cfg.get("batch_size", 16))
    grad_accum = int(tr_cfg.get("gradient_accumulation_steps", 4))
    lr = float(tr_cfg.get("lr", 2.0e-5))
    weight_decay = float(tr_cfg.get("weight_decay", 0.001))
    warmup_ratio = float(tr_cfg.get("warmup_ratio", 0.3))
    scheduler_type = str(tr_cfg.get("lr_scheduler_type", "constant"))
    max_grad_norm = float(tr_cfg.get("max_grad_norm", 0.3))
    epochs_img = int(tr_cfg.get("epochs_image", 5))
    epochs_eeg = int(tr_cfg.get("epochs_eeg", 5))
    select_ckpt = str(tr_cfg.get("select_checkpoint", "last" if proto["name"] == "author" else "best"))

    stage2_meta: dict[str, Any] = {"skipped": bool(no_stage2)}
    stage2_file = stage2_ckpt_dir / f"projector_{select_ckpt}.pt"

    shared_override = tr_cfg.get("shared_image_projector")
    if shared_override:
        stage2_file = Path(shared_override)
        if force_stage2 or not stage2_file.is_file():
            raise ValueError("Expected an existing read-only shared image projector")
        if sha256_file(stage2_file) != tr_cfg["shared_image_projector_sha256"]:
            raise ValueError("Shared image projector changed")

    # ---- Stage 2: Image CLIP Priming (always on all images, shared across subjects) ----
    if not no_stage2:
        if stage2_file.exists() and not force_stage2:
            log.info(f"Reusing cached Stage-2 projector from {stage2_file}")
            s2_blob = torch.load(stage2_file, map_location="cpu", weights_only=False)
            wrapper.mm_proj.load_state_dict(s2_blob["mm_proj"])
            stage2_meta = {"skipped": False, "reused_from": str(stage2_file), "sha256": sha256_file(stage2_file)}
        else:
            raw_all = load_raw_cvpr2017(data_cfg["eeg_dataset"], subject=0)
            if clip_embeddings is None:
                clip_embeddings = extract_or_load_clip_embeddings(
                    image_names=raw_all.images,
                    image_dir=data_cfg["image_dir"],
                    clip_model_name=data_cfg.get("clip_model", "openai/clip-vit-base-patch32"),
                    image_variant=data_cfg.get("image_variant", "sketch"),
                    cache_path=data_cfg.get("clip_cache_path"),
                    device=dev,
                    batch_size=int(data_cfg.get("clip_batch_size", 64)),
                )
            tr_idx, _ = load_split_indices(raw_all, data_cfg["splits_all_path"], "train", split_num, len_min, len_max)
            va_idx, _ = load_split_indices(raw_all, data_cfg["splits_all_path"], "val", split_num, len_min, len_max)
            tr_ds = build_stage2_dataset(
                CVPR2017TrialDataset(raw_all, tr_idx, data_cfg["image_dir"], clip_embeddings, time_low, time_high)
            )
            va_ds = build_stage2_dataset(
                CVPR2017TrialDataset(raw_all, va_idx, data_cfg["image_dir"], clip_embeddings, time_low, time_high)
            )
            tr_rows, s2_tr_audit = _pretokenize_rows(tr_ds, tok, proto, model_name)
            va_rows, s2_va_audit = _pretokenize_rows(va_ds, tok, proto, model_name)
            log.info(f"Stage-2 tokenization audit: train={s2_tr_audit} | val={s2_va_audit}")

            s2_last, s2_best, s2_hist = _train_projector_stage(
                wrapper,
                tr_rows,
                va_rows,
                epochs=epochs_img,
                batch_size=batch_size,
                grad_accum=grad_accum,
                lr=lr,
                weight_decay=weight_decay,
                warmup_ratio=warmup_ratio,
                scheduler_type=scheduler_type,
                max_grad_norm=max_grad_norm,
                seed=seed,
                log=log,
                stage_label="Stage2-Image",
                resume_path=(stage2_ckpt_dir / "resume_state_stage2.pt") if resume else None,
            )
            for name_k, st in (("last", s2_last), ("best", s2_best)):
                torch.save(
                    {
                        "mm_proj": st,
                        "embed_dim": embed_dim,
                        "n_soft_tokens": n_soft_tokens,
                        "hidden_size": wrapper.hidden_size,
                        "llm": model_name,
                        "protocol": proto["name"],
                        "history": s2_hist,
                        "git": git_info(),
                        "created": now_str(),
                    },
                    stage2_ckpt_dir / f"projector_{name_k}.pt",
                )
            chosen_s2 = s2_last if select_ckpt == "last" else s2_best
            wrapper.mm_proj.load_state_dict(chosen_s2)
            stage2_meta = {
                "skipped": False,
                "reused_from": None,
                "train_audit": s2_tr_audit,
                "val_audit": s2_va_audit,
                "history": s2_hist,
                "checkpoint_used": str(stage2_file),
            }

    if stage2_only:
        if no_stage2:
            raise ValueError("stage2_only and no_stage2 conflict")
        return {"stage": "image_teacher", "checkpoint": str(stage2_file), "sha256": sha256_file(stage2_file)}

    # ---- Stage 3: EEG Adaptation ----
    if resume:
        # Under the author protocol the Stage-1 encoder stays in train() while the Stage-3 EEG embeddings are
        # extracted, so they depend on the random-number state at this point - which differs between a call that
        # has just trained Stage 2 and one that loaded it from the cache (e.g. after a cancelled session).
        # Re-seeding here makes the Stage-3 data of a unit the same in both cases.
        set_seed(seed)
    splits_path = data_cfg["splits_all_path"] if subject == 0 else data_cfg["splits_single_path"]
    raw_s3 = load_raw_cvpr2017(data_cfg["eeg_dataset"], subject=subject)
    split_align = str(proto["splits"]["single_split_align"])
    tr_idx3, _ = load_split_indices(raw_s3, splits_path, "train", split_num, len_min, len_max, align=split_align)
    va_idx3, _ = load_split_indices(raw_s3, splits_path, "val", split_num, len_min, len_max, align=split_align)

    filter_correct = bool(proto["stage3"]["filter_correct_only"])
    enc_eval = bool(proto["stage3"]["encoder_eval_during_filter"])

    tr_ds3, tr_filter_stats = build_stage3_dataset(
        CVPR2017TrialDataset(raw_s3, tr_idx3, data_cfg["image_dir"], None, time_low, time_high),
        eeg_encoder=eeg_encoder,
        id2label=id2label,
        device=dev,
        filter_correct_only=filter_correct,
        encoder_eval_mode=enc_eval,
    )
    va_ds3, va_filter_stats = build_stage3_dataset(
        CVPR2017TrialDataset(raw_s3, va_idx3, data_cfg["image_dir"], None, time_low, time_high),
        eeg_encoder=eeg_encoder,
        id2label=id2label,
        device=dev,
        filter_correct_only=filter_correct,
        encoder_eval_mode=enc_eval,
    )
    log.info(f"Stage-3 filter stats: train={tr_filter_stats} | val={va_filter_stats}")
    if len(tr_ds3) == 0:
        raise RuntimeError(
            "Stage 3 Filter retained 0 training samples (Stage-1 classifier predicted 0% on train). "
            "Verify Stage-1 checkpoint or set stage3.filter_correct_only=false."
        )

    # Compute training EEG embedding statistics (used by clean `OBJ+RAND_EMB` matched-norm Gaussian noise).
    tr_embs_mat = torch.stack([tr_ds3[i]["mm_embed"] for i in range(len(tr_ds3))], dim=0)
    eeg_embed_stats = {
        "mean": tr_embs_mat.mean(dim=0).tolist(),
        "std": tr_embs_mat.std(dim=0).clamp_min(1e-6).tolist(),
        "mean_l2_norm": float(tr_embs_mat.norm(dim=-1).mean().item()),
    }

    tr_rows3, s3_tr_audit = _pretokenize_rows(tr_ds3, tok, proto, model_name)
    va_rows3, s3_va_audit = _pretokenize_rows(va_ds3, tok, proto, model_name)
    log.info(f"Stage-3 tokenization audit: train={s3_tr_audit} | val={s3_va_audit}")

    s3_last, s3_best, s3_hist = _train_projector_stage(
        wrapper,
        tr_rows3,
        va_rows3,
        epochs=epochs_eeg,
        batch_size=batch_size,
        grad_accum=grad_accum,
        lr=lr,
        weight_decay=weight_decay,
        warmup_ratio=warmup_ratio,
        scheduler_type=scheduler_type,
        max_grad_norm=max_grad_norm,
        seed=seed + 1,
        log=log,
        stage_label=f"Stage3-EEG({mode_name})",
        resume_path=(ckpt_dir / "resume_state_stage3.pt") if resume else None,
    )

    resolved_cfg = dict(cfg)
    resolved_cfg["resolved_protocol"] = proto
    resolved_cfg["subject_effective"] = subject
    resolved_cfg["no_stage2"] = bool(no_stage2)
    dump_config(resolved_cfg, run_dir / "config.yaml")

    for name_k, st in (("last", s3_last), ("best", s3_best)):
        torch.save(
            {
                "mm_proj": st,
                "embed_dim": embed_dim,
                "n_soft_tokens": n_soft_tokens,
                "hidden_size": wrapper.hidden_size,
                "llm": model_name,
                "protocol": proto["name"],
                "resolved_protocol": proto,
                "subject": subject,
                "no_stage2": bool(no_stage2),
                "stage1_checkpoint": str(s1_ckpt_path),
                "stage1_checkpoint_sha256": s1_sha,
                "id2label": {str(k): v for k, v in id2label.items()},
                "eeg_embed_stats": eeg_embed_stats,
                "history": s3_hist,
                "git": git_info(),
                "created": now_str(),
            },
            ckpt_dir / f"projector_{name_k}.pt",
        )

    with open(run_dir / "metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_loss", "lr"])
        writer.writeheader()
        writer.writerows(s3_hist)

    summary = {
        "stage": "t2t_stage23",
        "tag": tag,
        "llm": model_name,
        "protocol": proto["name"],
        "scope": scope,
        "subject": subject,
        "mode": mode_name,
        "no_stage2": bool(no_stage2),
        "select_checkpoint": select_ckpt,
        "stage1_checkpoint": str(s1_ckpt_path),
        "stage1_checkpoint_sha256": s1_sha,
        "stage2": stage2_meta,
        "stage3": {
            "train_filter": tr_filter_stats,
            "val_filter": va_filter_stats,
            "train_audit": s3_tr_audit,
            "val_audit": s3_va_audit,
            "history": s3_hist,
        },
        "checkpoint_last": str(ckpt_dir / "projector_last.pt"),
        "checkpoint_best": str(ckpt_dir / "projector_best.pt"),
        "checkpoint_selected": str(ckpt_dir / f"projector_{select_ckpt}.pt"),
        "seconds": round(time.time() - t0, 1),
        "git": git_info(),
        "created": now_str(),
    }
    save_json(summary, run_dir / "summary.json")
    if resume:
        (ckpt_dir / "resume_state_stage3.pt").unlink(missing_ok=True)
        (stage2_ckpt_dir / "resume_state_stage2.pt").unlink(missing_ok=True)
    return summary
