"""Instance-contrastive Stage-1 pilot: audit, representation diagnosis, weight calibration, 10-epoch arms.

    python -m b2l.t2t.ic_experiment audit
    python -m b2l.t2t.ic_experiment diagnose                       # groups A-E of the frozen seed-42 manifest
    python -m b2l.t2t.ic_experiment calibrate
    python -m b2l.t2t.ic_experiment train --arm R0|R1|R2
    python -m b2l.t2t.ic_experiment compare                        # epoch-10 checkpoints of R0, R1, R2

Arms (all continue from the selected Stage-1 checkpoint of group A, fresh optimizer and schedule, same seed):
    R0  0.5 CE + 0.5 MSE
    R1  R0 + lambda_global * InfoNCE over every training picture
    R2  R0 + lambda_same   * InfoNCE over the training pictures of the trial's class
Only the training and validation splits are read; the test split is never evaluated here.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..config import REPO_ROOT, load_config
from ..hf_utils import pick_device
from ..utils import git_info, now_str, save_json, set_seed, sha256_file
from .channelnet import ChannelNetConfig
from .dataset import (CVPR2017TrialDataset, extract_or_load_clip_embeddings, load_raw_cvpr2017, load_split_indices,
                      read_caption, resolve_caption_path, resolve_image_path)
from .instance_contrastive import (ImageBank, bootstrap_means, calibrate_weights, cosine_matrix,
                                   derange_within_groups, embed_split, image_means, interval, retrieval_per_trial)
from .kd_controls import load_encoder
from .kd_experiment import fingerprint, run_lock
from .protocol import resolve_protocol
from .resume import stage1_done, write_stage1_key

ARMS = {"R0": "none", "R1": "global", "R2": "same_class"}
KD_RESULTS = Path(os.environ.get("B2L_KD_RESULTS", REPO_ROOT / "results" / "t2t_kd"))   # frozen token-KD manifests
METRICS = ("class_pairwise", "class_top1", "class_mrr", "class_cos_margin", "global_top1", "global_top5",
           "global_mrr", "target_cos", "acc")
CHANCE = ("chance_class_top1", "chance_class_mrr", "chance_global_top1", "chance_global_top5", "chance_global_mrr")
REPEATS = 10000
BOOT_SEED = 2023


# ---------------------------------------------------------------------------------------------------------------
# configuration and data
# ---------------------------------------------------------------------------------------------------------------
def base_config(seed: int) -> dict[str, Any]:
    cfg = load_config("configs/t2t/stage1_clean.yaml")
    if resolve_protocol(cfg)["name"] != "clean" or int(cfg["data"]["subject"]) != 0:
        raise ValueError("The pilot uses the clean all-subject Stage-1 settings")
    cfg["experiment"]["seed"] = int(seed)
    return cfg


def frozen_checkpoints(seed: int) -> dict[str, dict[str, str]]:
    """`{role: {sha256, path}}` from the frozen token-KD manifest of this seed."""
    with open(KD_RESULTS / f"seed{seed}" / "checkpoints_sha256.csv", newline="") as f:
        return {r["role"]: {"sha256": r["sha256"], "path": r["path"]} for r in csv.DictReader(f)}


def out_dir(cfg: dict[str, Any], seed: int) -> Path:
    path = Path(cfg["experiment"]["output_root"]) / "results" / "t2t" / f"ic_seed{seed}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_data(cfg: dict[str, Any], device, splits=("train", "val")):
    d = cfg["data"]
    raw = load_raw_cvpr2017(d["eeg_dataset"], subject=0)
    clip = extract_or_load_clip_embeddings(raw.images, d["image_dir"], d["clip_model"], d["image_variant"],
                                           d["clip_cache_path"], device=device)
    datasets = {}
    for split in splits:
        idx, _ = load_split_indices(raw, d["splits_all_path"], split, d["split_num"], d["len_min"], d["len_max"])
        datasets[split] = CVPR2017TrialDataset(raw, idx, d["image_dir"], clip, d["time_low"], d["time_high"],
                                               load_captions=False)
    return raw, clip, datasets


def bank_sha(bank: ImageBank) -> str:
    h = hashlib.sha256()
    h.update(np.asarray(bank.image_ids, dtype=np.int64).tobytes())
    h.update(bank.labels.cpu().numpy().astype(np.int64).tobytes())
    h.update(bank.raw.cpu().numpy().astype(np.float32).tobytes())
    return h.hexdigest()


def arm_label(arm: str, weight_scale: float = 1.0) -> str:
    return arm if weight_scale == 1 else f"{arm}x{weight_scale:g}"


def arm_config(arm: str, seed: int, epochs: int, weights: dict[str, float] | None, temperature: float,
               target_ratio: float, weight_scale: float = 1.0) -> dict[str, Any]:
    """`weight_scale` multiplies the calibrated weight (exploratory arms only; the three formal arms use 1)."""
    cfg = base_config(seed)
    init = frozen_checkpoints(seed)["A/stage1/best.pt"]
    mode = ARMS[arm]
    if mode == "none" and weight_scale != 1:
        raise ValueError("R0 has no contrastive weight to scale")
    weight = 0.0 if mode == "none" else float(weights[mode]) * float(weight_scale)
    cfg["train"].update(
        epochs=int(epochs), init_checkpoint=init["path"], init_checkpoint_sha256=init["sha256"],
        save_epoch_checkpoints=True, skip_test_eval=True,
        instance_contrastive={"mode": mode, "weight": weight, "temperature": float(temperature), "chunk": 0,
                              "calibration_target_ratio": float(target_ratio)})
    if weight_scale != 1:
        cfg["train"]["instance_contrastive"]["weight_scale"] = float(weight_scale)
    identity = [cfg["data"], sha256_file(cfg["data"]["splits_all_path"]), cfg["train"], cfg["model"]]
    cfg["experiment"]["name"] = f"ic_{arm_label(arm, weight_scale)}_s{seed}_" + fingerprint(identity)
    return cfg


def calibration_path(cfg: dict[str, Any], seed: int) -> Path:
    return out_dir(cfg, seed) / "calibration" / "calibration.json"


# ---------------------------------------------------------------------------------------------------------------
# audit
# ---------------------------------------------------------------------------------------------------------------
def run_audit(args) -> dict[str, Any]:
    cfg = base_config(args.seed)
    d = cfg["data"]
    raw = load_raw_cvpr2017(d["eeg_dataset"], subject=0)
    problems: list[str] = []
    notes: list[str] = []
    report: dict[str, Any] = {"created": now_str(), "git": git_info(), "data": d, "splits": {}, "sha256": {}}
    ids: dict[str, set[int]] = {}
    label_of: dict[int, int] = {}
    for split in ("train", "val", "test"):
        idx, dropped = load_split_indices(raw, d["splits_all_path"], split, d["split_num"], d["len_min"], d["len_max"])
        recs = [raw.records[i] for i in idx]
        images = [int(r["image"]) for r in recs]
        subs = [int(r["subject"]) for r in recs]
        for r in recs:
            if label_of.setdefault(int(r["image"]), int(r["label"])) != int(r["label"]):
                problems.append(f"picture {int(r['image'])} has two classes")
        pairs = list(zip(subs, images))
        per_image: dict[int, int] = {}
        for i in images:
            per_image[i] = per_image.get(i, 0) + 1
        per_class: dict[int, set[int]] = {}
        for i in set(images):
            per_class.setdefault(label_of[i], set()).add(i)
        sizes = sorted(len(v) for v in per_class.values())
        ids[split] = set(images)
        report["splits"][split] = {
            "trials": len(idx), "dropped_by_length": dropped, "unique_pictures": len(set(images)),
            "duplicate_record_indices": len(idx) - len(set(idx)),
            "repeated_subject_picture_pairs": len(pairs) - len(set(pairs)),
            "trials_per_picture": {str(k): int(v) for k, v in sorted(
                {n: list(per_image.values()).count(n) for n in set(per_image.values())}.items())},
            "trials_per_subject": {str(s): subs.count(s) for s in sorted(set(subs))},
            "classes": len(per_class),
            "pictures_per_class": {"min": sizes[0], "max": sizes[-1], "mean": float(np.mean(sizes))},
            "classes_with_one_picture": sum(1 for n in sizes if n < 2),
        }
        if report["splits"][split]["duplicate_record_indices"]:
            problems.append(f"{split}: the same record index appears twice")
        if report["splits"][split]["repeated_subject_picture_pairs"]:
            notes.append(f"{split}: {report['splits'][split]['repeated_subject_picture_pairs']} subject x picture "
                         f"pairs occur more than once")
    report["picture_overlap"] = {f"{a}&{b}": len(ids[a] & ids[b]) for a, b in
                                 (("train", "val"), ("train", "test"), ("val", "test"))}
    for key, n in report["picture_overlap"].items():
        if n:
            problems.append(f"{n} pictures are shared by {key}")
    report["pictures_in_file"] = len(raw.images)
    report["pictures_in_no_split"] = len(set(range(len(raw.images))) - ids["train"] - ids["val"] - ids["test"])
    # picture id <-> file name <-> class
    from .constants import synset_to_label
    by_synset: dict[str, set[int]] = {}
    for i, lab in label_of.items():
        by_synset.setdefault(raw.images[i].split("_")[0], set()).add(lab)
    if any(len(v) != 1 for v in by_synset.values()):
        problems.append("a synset maps to more than one class id")
    if any(raw.id2label[lab] != synset_to_label(raw.images[i]) for i, lab in label_of.items()):
        problems.append("class name derived from the file name differs from id2label for some picture")
    missing = [raw.images[i] for i in sorted(label_of) if not resolve_image_path(d["image_dir"], raw.images[i], "sketch").exists()]
    report["missing_sketch_files"] = len(missing)
    if missing:
        problems.append(f"{len(missing)} sketch files are missing")
    # feature cache
    cache = torch.load(d["clip_cache_path"], map_location="cpu", weights_only=False)
    report["clip_cache"] = {"clip_model": cache.get("clip_model"), "image_variant": cache.get("image_variant"),
                            "rows": int(cache["embeddings"].shape[0]), "dim": int(cache["embeddings"].shape[1]),
                            "names_match_eeg_file": cache.get("image_names") == list(raw.images),
                            "all_finite": bool(torch.isfinite(cache["embeddings"]).all()),
                            "l2_normalised": bool((cache["embeddings"].norm(dim=-1) - 1).abs().max() < 1e-3)}
    if not report["clip_cache"]["names_match_eeg_file"] or cache.get("clip_model") != d["clip_model"]:
        problems.append("CLIP cache does not belong to this picture list / model")
    clip = cache["embeddings"].float()
    bank = ImageBank.from_trials(sorted(ids["train"]), [label_of[i] for i in sorted(ids["train"])], clip)
    report["train_bank"] = {"pictures": len(bank), "sha256": bank_sha(bank),
                            "pictures_outside_train": len(set(bank.image_ids) - ids["train"])}
    for name in ("eeg_dataset", "splits_all_path", "clip_cache_path"):
        report["sha256"][name] = sha256_file(d[name])
    # frozen checkpoints of the five groups and the shared teacher
    man = json.loads((KD_RESULTS / f"seed{args.seed}" / "manifest.json").read_text())
    if report["sha256"]["splits_all_path"] != man["shared"]["split_sha256_on_disk"]:
        problems.append("split file differs from the one in the frozen manifest")
    if man["shared"]["data"] != d:
        problems.append("data section differs from the frozen manifest")
    report["checkpoints"] = {}
    for role, ref in frozen_checkpoints(args.seed).items():
        if not (role.endswith("stage1/best.pt") or role.startswith("teacher") or role.endswith("stage3/projector_best.pt")):
            continue
        path = Path(ref["path"])
        entry = {"path": str(path), "expected_sha256": ref["sha256"], "exists": path.exists()}
        if path.exists():
            entry["sha256"] = sha256_file(path)
            entry["match"] = entry["sha256"] == ref["sha256"]
            if role.endswith("stage1/best.pt"):
                blob = torch.load(path, map_location="cpu", weights_only=False)
                entry.update(epoch=int(blob["epoch"]), protocol=blob["protocol"], git=blob.get("git"),
                             model_config_matches=blob["model_config"] == ChannelNetConfig.from_dict(cfg["model"]).to_dict(),
                             data_matches=blob["config"]["data"] == d)
        if not entry.get("match"):
            problems.append(f"{role}: missing or sha256 differs")
        report["checkpoints"][role] = entry
    report["problems"], report["notes"] = problems, notes
    dest = out_dir(cfg, args.seed) / "audit" / "audit.json"
    save_json(report, dest)
    print(json.dumps({k: report[k] for k in ("splits", "picture_overlap", "clip_cache", "train_bank", "problems", "notes")},
                     indent=1), flush=True)
    print(f"wrote {dest}", flush=True)
    return report


# ---------------------------------------------------------------------------------------------------------------
# diagnosis
# ---------------------------------------------------------------------------------------------------------------
def _summ(table: np.ndarray, keys, draws: np.ndarray | None = None) -> dict[str, Any]:
    point = np.nanmean(table, axis=0)
    if draws is None:
        return {k: {"mean": float(p)} for k, p in zip(keys, point)}
    return {k: interval(p, draws[:, j]) for j, (k, p) in enumerate(zip(keys, point))}


def _per_trial(rep: dict[str, np.ndarray], cand_ids: np.ndarray, cand_vecs: np.ndarray, cand_labels: np.ndarray):
    col = np.searchsorted(cand_ids, rep["image_id"])
    sims = cosine_matrix(rep["z"], cand_vecs)
    out = retrieval_per_trial(sims, col, cand_labels)
    out["acc"] = (rep["pred"] == rep["label"]).astype(np.float64)
    return out, sims, col


def shuffle_control(sims: np.ndarray, rep: dict[str, np.ndarray], cand_ids: np.ndarray, cand_labels: np.ndarray,
                    n_shuffles: int, seed: int):
    """Null reference: inside one subject x one class, give every EEG trial another picture as its 'target'."""
    keys = ("class_pairwise", "class_top1", "class_mrr", "class_cos_margin")
    groups: dict[tuple[int, int], list[int]] = {}
    for s, lab, i in zip(rep["subject"], rep["label"], rep["image_id"]):
        groups.setdefault((int(s), int(lab)), []).append(int(i))
    draws = np.empty((n_shuffles, len(keys)))
    first_mapping = None
    eligible = None
    for k in range(n_shuffles):
        mapping = derange_within_groups(groups, random.Random(seed + k))
        assigned = np.asarray([mapping.get(((int(s), int(lab)), int(i)), -1)
                               for s, lab, i in zip(rep["subject"], rep["label"], rep["image_id"])])
        ok = assigned >= 0
        if eligible is None:
            eligible, first_mapping = ok, assigned.copy()
        col = np.searchsorted(cand_ids, assigned[ok])
        per = retrieval_per_trial(sims[ok], col, cand_labels)
        _, table = image_means(per, assigned[ok], keys)
        draws[k] = np.nanmean(table, axis=0)
    return keys, draws, eligible, first_mapping


def _features(out):
    """`get_text_features` / `get_image_features` return the projected vector, as a tensor or (newer releases)
    as `pooler_output` of an output object."""
    return out if torch.is_tensor(out) else out.pooler_output


def clip_text_reference(cfg, raw, clip, val_ids: np.ndarray, val_labels: np.ndarray, device) -> dict[str, Any]:
    """Can the Stage-1 target vector tell a picture's own reference caption from captions of its classmates?"""
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    d = cfg["data"]
    name = d["clip_model"]
    model = CLIPModel.from_pretrained(name).eval().to(device)
    proc = CLIPProcessor.from_pretrained(name)
    captions = [read_caption(resolve_caption_path(d["image_dir"], raw.images[int(i)])) for i in val_ids]
    lengths = [len(proc.tokenizer(c)["input_ids"]) for c in captions]
    max_len = int(proc.tokenizer.model_max_length)
    with torch.no_grad():
        text = []
        for s in range(0, len(captions), 64):
            tok = proc.tokenizer(captions[s:s + 64], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            text.append(_features(model.get_text_features(**tok.to(device))).float().cpu())
        text = torch.cat(text).numpy()

        def image_features(variant):
            feats = []
            for s in range(0, len(val_ids), 64):
                pics = [Image.open(resolve_image_path(d["image_dir"], raw.images[int(i)], variant)).convert("RGB")
                        for i in val_ids[s:s + 64]]
                pix = proc(images=pics, return_tensors="pt")["pixel_values"].to(device)
                feats.append(_features(model.get_image_features(pixel_values=pix)).float().cpu())
            return torch.cat(feats).numpy()

        sketch_now = image_features(d["image_variant"])
        rgb = image_features("rgb")
    cached = clip[val_ids.tolist()].numpy()
    out: dict[str, Any] = {
        "model": name, "text_tower": "CLIPModel.get_text_features (projected text_embeds, not L2-normalised)",
        "image_vectors": "cached Stage-1 targets: CLIPVisionModelWithProjection image_embeds of the sketch, not L2-normalised",
        "similarity": "cosine (both sides L2-normalised when compared)",
        "pictures": int(len(val_ids)), "distinct_captions": len(set(captions)),
        "caption_tokens": {"max_length": max_len, "longest": int(max(lengths)), "median": float(np.median(lengths)),
                           "truncated": int(sum(n > max_len for n in lengths))},
        "cache_check": {"max_abs_diff_recomputed_vs_cached": float(np.abs(sketch_now - cached).max()),
                        "min_cosine_recomputed_vs_cached": float(np.min(np.sum(sketch_now * cached, 1) /
                                                                 (np.linalg.norm(sketch_now, axis=1) * np.linalg.norm(cached, axis=1))))},
        "directions": {},
    }
    own = np.arange(len(val_ids))
    keys = ("class_pairwise", "class_top1", "class_mrr", "class_cos_margin", "global_top1", "global_top5", "global_mrr")
    for label, vecs in (("sketch_target", cached), ("rgb_same_model", rgb)):
        for direction, (q, c) in (("picture_to_caption", (vecs, text)), ("caption_to_picture", (text, vecs))):
            per = retrieval_per_trial(cosine_matrix(q, c), own, val_labels)
            table = np.stack([per[k] for k in keys], axis=1)
            out["directions"][f"{label}/{direction}"] = _summ(table, keys, bootstrap_means(table, REPEATS, BOOT_SEED))
    return out


def run_diagnose(args, runs: dict[str, str] | None = None, reference: str | None = None, name: str | None = None,
                 with_references: bool = True) -> dict[str, Any]:
    """`args.split` = "val" (default) or "train": on the training split the candidates are the training
    pictures, which shows what the encoder has fitted; it is never used to compare arms for the decision."""
    cfg = base_config(args.seed)
    dev = pick_device("auto")
    split = getattr(args, "split", "val")
    if split not in ("val", "train"):
        raise ValueError("only the training and validation splits are read")
    raw, clip, ds = load_data(cfg, dev)
    frozen = frozen_checkpoints(args.seed)
    if runs is None:
        runs = {g: frozen[f"{g}/stage1/best.pt"]["path"] for g in "ABCDE"}
        reference, name = "A", "baseline_groups"
    dest = out_dir(cfg, args.seed) / f"diagnosis_{name}"
    dest.mkdir(parents=True, exist_ok=True)
    val_bank = ImageBank.from_dataset(ds[split])                      # candidates of the split being scored
    train_bank = ImageBank.from_dataset(ds["train"])
    if split == "train":
        with_references = False
        name = f"{name}_trainsplit"
        dest = out_dir(cfg, args.seed) / f"diagnosis_{name}"
        dest.mkdir(parents=True, exist_ok=True)
    cand_ids = np.asarray(val_bank.image_ids)
    cand_vecs = val_bank.raw.numpy().astype(np.float64)
    cand_labels = val_bank.labels.numpy()
    if split == "val" and set(cand_ids.tolist()) & set(train_bank.image_ids):
        raise ValueError("validation and training pictures overlap")
    class_sizes = np.bincount(cand_labels)
    report: dict[str, Any] = {
        "created": now_str(), "git": git_info(), "split": split, "seed": args.seed, "reference": reference,
        "what": "Class-conditional representation diagnosis: the true class is used only to build the candidate "
                f"set of the within-class metrics. Encoders in eval mode. Candidates: one per {split} picture.",
        "aggregation": "repeated trials of a target picture are averaged first, then pictures are averaged; "
                       f"95% intervals from {REPEATS} resamples of target pictures (seed {BOOT_SEED}), the same "
                       "resamples for every run, so differences are paired",
        "candidates": {"pictures": int(len(cand_ids)), "classes": int((class_sizes > 0).sum()),
                       "pictures_per_class": {"min": int(class_sizes[class_sizes > 0].min()),
                                              "max": int(class_sizes.max()),
                                              "histogram": {str(n): int((class_sizes == n).sum())
                                                            for n in sorted(set(class_sizes[class_sizes > 0].tolist()))}}},
        "train_bank": {"pictures": len(train_bank), "sha256": bank_sha(train_bank)},
        "split_sha256": sha256_file(cfg["data"]["splits_all_path"]),
        "runs": {}, "contrasts": {},
    }
    tables: dict[str, np.ndarray] = {}
    draws: dict[str, np.ndarray] = {}
    reps: dict[str, dict[str, np.ndarray]] = {}
    v_norm_of = {int(i): float(n) for i, n in zip(cand_ids, np.linalg.norm(cand_vecs, axis=1))}
    for run, path in runs.items():
        enc, _ = load_encoder(path, dev)
        rep = embed_split(enc, ds[split], dev)
        reps[run] = rep
        per, sims, col = _per_trial(rep, cand_ids, cand_vecs, cand_labels)
        ids, table = image_means(per, rep["image_id"], METRICS)
        _, chance = image_means(per, rep["image_id"], CHANCE)
        tables[run] = table
        draws[run] = bootstrap_means(table, REPEATS, BOOT_SEED)
        z_norm = np.linalg.norm(rep["z"], axis=1)
        v_norm = np.asarray([v_norm_of[int(i)] for i in rep["image_id"]])
        entry: dict[str, Any] = {
            "checkpoint": str(path), "sha256": sha256_file(path), "trials": int(len(rep["image_id"])),
            "pictures": int(len(ids)), "subjects": sorted(set(rep["subject"].tolist())),
            "metrics": _summ(table, METRICS, draws[run]),
            "chance": {k: float(x) for k, x in zip(CHANCE, chance.mean(axis=0))},
            "trial_mean": {k: float(np.nanmean(per[k])) for k in METRICS},
            "norms": {"eeg_median": float(np.median(z_norm)), "eeg_q1": float(np.quantile(z_norm, .25)),
                      "eeg_q3": float(np.quantile(z_norm, .75)),
                      "ratio_median": float(np.median(z_norm / v_norm)),
                      "ratio_q1": float(np.quantile(z_norm / v_norm, .25)), "ratio_q3": float(np.quantile(z_norm / v_norm, .75)),
                      "target_cos_median": float(np.median(per["target_cos"])),
                      "target_cos_mean_over_trials": float(per["target_cos"].mean())},
            "per_subject": {}, "strata": {},
        }
        for s in sorted(set(rep["subject"].tolist())):
            m = rep["subject"] == s
            sub = {k: v[m] for k, v in per.items()}
            _, t = image_means(sub, rep["image_id"][m], METRICS)
            entry["per_subject"][f"subject-{s}"] = {"trials": int(m.sum()), "pictures": int(t.shape[0]),
                                                    **_summ(t, METRICS, bootstrap_means(t, REPEATS, BOOT_SEED))}
        for label, m in (("classifier right", per["acc"] == 1), ("classifier wrong", per["acc"] == 0)):
            if not m.any():
                entry["strata"][label] = {"trials": 0, "pictures": 0}
                continue
            sub = {k: v[m] for k, v in per.items()}
            _, t = image_means(sub, rep["image_id"][m], METRICS)
            entry["strata"][label] = {"trials": int(m.sum()), "pictures": int(t.shape[0]),
                                      **_summ(t, METRICS, bootstrap_means(t, REPEATS, BOOT_SEED))}
        # shuffled EEG <-> picture correspondence inside subject x class
        keys, sdraws, eligible, first = shuffle_control(sims, rep, cand_ids, cand_labels, args.shuffles, args.shuffle_seed)
        sub = {k: v[eligible] for k, v in per.items()}
        _, t = image_means(sub, rep["image_id"][eligible], keys)
        observed = np.nanmean(t, axis=0)
        entry["shuffle_control"] = {
            "what": "inside one subject x one true class each EEG trial is scored against another picture of that "
                    "group as if it were its target (never its own picture)",
            "shuffles": int(args.shuffles), "first_seed": int(args.shuffle_seed), "eligible_trials": int(eligible.sum()),
            "metrics": {k: {"observed_true_pairing": float(observed[j]), "shuffled_mean": float(sdraws[:, j].mean()),
                            "shuffled_sd": float(sdraws[:, j].std(ddof=1)),
                            "shuffled_q025_q975": [float(x) for x in np.quantile(sdraws[:, j], [.025, .975])],
                            "shuffled_max": float(sdraws[:, j].max()),
                            "share_of_shuffles_at_or_above_observed": float((sdraws[:, j] >= observed[j]).mean())}
                        for j, k in enumerate(keys)}}
        # what the classifier output alone gives: the training-picture mean of the predicted class as the query
        class_mean = np.stack([train_bank.raw[train_bank.labels == c].mean(dim=0).numpy() if (train_bank.labels == c).any()
                               else np.full(cand_vecs.shape[1], np.nan) for c in range(int(max(cand_labels.max(), rep["pred"].max())) + 1)])
        pm = retrieval_per_trial(cosine_matrix(class_mean[rep["pred"]], cand_vecs), col, cand_labels)
        gkeys = ("global_top1", "global_top5", "global_mrr")
        _, t = image_means(pm, rep["image_id"], gkeys)
        entry["predicted_class_mean_query"] = _summ(t, gkeys, bootstrap_means(t, REPEATS, BOOT_SEED))
        report["runs"][run] = entry
        with open(dest / f"per_trial_{run}.csv", "w", newline="") as f:
            cols = ["record_idx", "subject", "image_id", "label", "pred"]
            extra = ["class_n", "class_rank", "global_rank", "class_pairwise", "class_top1", "class_mrr", "class_cos_margin",
                     "global_top1", "global_top5", "global_mrr", "target_cos"]
            w = csv.writer(f)
            w.writerow(cols + extra + ["z_norm", "v_norm", "shuffle_seed0_assigned_image_id"])
            for r in range(len(rep["image_id"])):
                w.writerow([int(rep[c][r]) for c in cols] + [round(float(per[c][r]), 6) for c in extra]
                           + [round(float(z_norm[r]), 4), round(float(v_norm[r]), 4), int(first[r])])
        print(f"{run}: acc {entry['trial_mean']['acc']:.4f}  class_pairwise {entry['metrics']['class_pairwise']['mean']:.4f} "
              f"{entry['metrics']['class_pairwise']['ci95']}  class_top1 {entry['metrics']['class_top1']['mean']:.4f} "
              f"(chance {entry['chance']['chance_class_top1']:.4f})  global_top5 {entry['metrics']['global_top5']['mean']:.4f}",
              flush=True)
    pairs = [(r, reference) for r in runs if r != reference] if reference else []
    pairs += [tuple(p.split("-")) for p in (args.contrast or [])]
    for a, b in pairs:
        diff = tables[a] - tables[b]
        report["contrasts"][f"{a}-{b}"] = _summ(diff, METRICS, draws[a] - draws[b])
    if with_references:
        # class information only: the mean training-picture vector of the true class as the query
        own = np.arange(len(cand_ids))
        true_mean = np.stack([train_bank.raw[train_bank.labels == c].mean(dim=0).numpy() for c in cand_labels])
        per = retrieval_per_trial(cosine_matrix(true_mean, cand_vecs), own, cand_labels)
        keys = ("class_pairwise", "class_top1", "class_mrr", "global_top1", "global_top5", "global_mrr")
        table = np.stack([per[k] for k in keys], axis=1)
        report["class_mean_control"] = {
            "what": "query = mean CLIP vector of the training pictures of the target's true class; one query per "
                    "validation picture. Within a class every picture gets the same query, so the within-class "
                    "numbers equal chance by construction; the global numbers show what class identity alone gives.",
            "train_pictures_per_class": {"min": int(min(train_bank.class_sizes().values())),
                                         "max": int(max(train_bank.class_sizes().values()))},
            "metrics": _summ(table, keys, bootstrap_means(table, REPEATS, BOOT_SEED)),
            "chance": {k: float(per[k].mean()) for k in CHANCE}}
        if not getattr(args, "no_clip_text", False):
            report["clip_text_reference"] = clip_text_reference(cfg, raw, clip, cand_ids, cand_labels, dev)
        norms_file = KD_RESULTS / f"seed{args.seed}" / "val_scoring" / "norms.json"
        if norms_file.exists() and set(runs) <= set("ABCDE"):
            old = json.loads(norms_file.read_text())["groups"]
            report["check_against_earlier_norms"] = {
                g: {"eeg_norm_median": [report["runs"][g]["norms"]["eeg_median"], old[g]["eeg_vector_norm"]["median"]],
                    "ratio_median": [report["runs"][g]["norms"]["ratio_median"], old[g]["ratio_eeg_over_image"]["median"]],
                    "target_cos_median": [report["runs"][g]["norms"]["target_cos_median"], old[g]["cosine_to_image_vector"]["median"]],
                    "agree": bool(abs(report["runs"][g]["norms"]["eeg_median"] - old[g]["eeg_vector_norm"]["median"]) < 1e-3
                                  and abs(report["runs"][g]["norms"]["target_cos_median"] - old[g]["cosine_to_image_vector"]["median"]) < 1e-4)}
                for g in runs}
    save_json(report, dest / "diagnosis.json")
    (dest / "diagnosis.md").write_text(diagnosis_markdown(report), encoding="utf-8")
    print(f"wrote {dest}", flush=True)
    return report


def _fmt(d: dict[str, Any], scale: float = 100.0, digits: int = 1, signed: bool = False) -> str:
    sign = "+" if signed else ""
    text = f"{d['mean'] * scale:{sign}.{digits}f}"
    if "ci95" in d:
        text += f" [{d['ci95'][0] * scale:{sign}.{digits}f}, {d['ci95'][1] * scale:{sign}.{digits}f}]"
    return text


def diagnosis_markdown(rep: dict[str, Any]) -> str:
    runs = list(rep["runs"])
    first = rep["runs"][runs[0]]
    c = first["chance"]
    lines = [f"# EEG-to-picture retrieval on the {rep['split']} split ({rep['created']})", "",
             f"{first['trials']} trials, {first['pictures']} target pictures, {rep['candidates']['classes']} classes, "
             f"{rep['candidates']['pictures_per_class']['min']}-{rep['candidates']['pictures_per_class']['max']} pictures per class. "
             f"{rep['aggregation']}.", "",
             f"Chance: within-class Top-1 {c['chance_class_top1'] * 100:.1f}%, within-class MRR {c['chance_class_mrr']:.3f}, "
             f"pairwise 50%, all-picture Top-1 {c['chance_global_top1'] * 100:.2f}%, Top-5 {c['chance_global_top5'] * 100:.2f}%, "
             f"MRR {c['chance_global_mrr']:.4f}.", "",
             "| run | class acc % | pairwise win % (same class) | Top-1 % (same class) | MRR (same class) | cosine margin | Top-1 % (all) | Top-5 % (all) | MRR (all) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in runs:
        m = rep["runs"][r]["metrics"]
        lines.append(f"| {r} | {_fmt(m['acc'])} | {_fmt(m['class_pairwise'])} | {_fmt(m['class_top1'])} | {_fmt(m['class_mrr'], 1, 3)} | "
                     f"{_fmt(m['class_cos_margin'], 1, 4, True)} | {_fmt(m['global_top1'])} | {_fmt(m['global_top5'])} | {_fmt(m['global_mrr'], 1, 3)} |")
    if rep["contrasts"]:
        lines += ["", "Paired differences (percentage points; MRR and margin in their own units):", "",
                  "| contrast | class acc | pairwise win | Top-1 (same class) | MRR (same class) | cosine margin | Top-5 (all) | MRR (all) |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for k, m in rep["contrasts"].items():
            lines.append(f"| {k} | {_fmt(m['acc'], signed=True)} | {_fmt(m['class_pairwise'], signed=True)} | {_fmt(m['class_top1'], signed=True)} | "
                         f"{_fmt(m['class_mrr'], 1, 3, True)} | {_fmt(m['class_cos_margin'], 1, 4, True)} | {_fmt(m['global_top5'], signed=True)} | "
                         f"{_fmt(m['global_mrr'], 1, 3, True)} |")
    lines += ["", "Shuffled EEG-picture pairing inside subject x class (pairwise win %, same class):", "",
              "| run | true pairing | shuffled mean | shuffled 2.5-97.5% | shuffles at or above true |", "|---|---:|---:|---:|---:|"]
    for r in runs:
        s = rep["runs"][r]["shuffle_control"]["metrics"]["class_pairwise"]
        lines.append(f"| {r} | {s['observed_true_pairing'] * 100:.1f} | {s['shuffled_mean'] * 100:.1f} | "
                     f"{s['shuffled_q025_q975'][0] * 100:.1f}-{s['shuffled_q025_q975'][1] * 100:.1f} | "
                     f"{s['share_of_shuffles_at_or_above_observed'] * 100:.1f}% |")
    lines += ["", "Per subject (pairwise win %, same class):", "",
              "| run | " + " | ".join(first["per_subject"]) + " |", "|---|" + "---:|" * len(first["per_subject"])]
    for r in runs:
        lines.append(f"| {r} | " + " | ".join(_fmt(v["class_pairwise"]) for v in rep["runs"][r]["per_subject"].values()) + " |")
    if "class_mean_control" in rep:
        m = rep["class_mean_control"]["metrics"]
        lines += ["", f"Class-mean query (true class): all-picture Top-1 {_fmt(m['global_top1'])}%, Top-5 {_fmt(m['global_top5'])}%, "
                      f"MRR {_fmt(m['global_mrr'], 1, 3)}; within-class pairwise {_fmt(m['class_pairwise'])}% (chance by construction)."]
    if "clip_text_reference" in rep:
        t = rep["clip_text_reference"]
        lines += ["", f"CLIP ({t['model']}) picture vectors against reference captions, {t['pictures']} pictures, "
                      f"{t['caption_tokens']['truncated']} captions truncated at {t['caption_tokens']['max_length']} tokens:", "",
                  "| vectors / direction | pairwise win % (same class) | Top-1 % (same class) | MRR (same class) | Top-1 % (all) | Top-5 % (all) |",
                  "|---|---:|---:|---:|---:|---:|"]
        for k, m in t["directions"].items():
            lines.append(f"| {k} | {_fmt(m['class_pairwise'])} | {_fmt(m['class_top1'])} | {_fmt(m['class_mrr'], 1, 3)} | "
                         f"{_fmt(m['global_top1'])} | {_fmt(m['global_top5'])} |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------------------------
# calibration, training, comparison
# ---------------------------------------------------------------------------------------------------------------
def run_calibrate(args) -> dict[str, Any]:
    cfg = base_config(args.seed)
    dev = pick_device("auto")
    set_seed(args.seed)
    _, _, ds = load_data(cfg, dev, splits=("train",))
    init = frozen_checkpoints(args.seed)["A/stage1/best.pt"]
    if sha256_file(init["path"]) != init["sha256"]:
        raise ValueError("group-A checkpoint differs from the frozen manifest")
    model, _ = load_encoder(init["path"], dev)
    bank = ImageBank.from_dataset(ds["train"]).to(dev)
    # the first batches of the training order: run_t2t_stage1 seeds its loader generator the same way
    g = torch.Generator()
    g.manual_seed(args.seed)
    bs = int(cfg["train"].get("batch_size", 16))
    loader = DataLoader(ds["train"], batch_size=bs, shuffle=True, drop_last=len(ds["train"]) >= bs, generator=g)
    batches = []
    for batch in loader:
        batches.append(batch)
        if len(batches) == args.calibration_batches:
            break
    from .resume import state_dict_sha
    before = state_dict_sha(model.state_dict())
    mse_weight = float(cfg["train"].get("mse_weight", resolve_protocol(cfg)["stage1"]["mse_weight"]))
    out = calibrate_weights(model, batches, bank, dev, mse_weight=mse_weight,
                            temperature=args.temperature, target_ratio=args.target_ratio)
    out.update(created=now_str(), git=git_info(), seed=args.seed, batch_size=bs,
               init_checkpoint=init["path"], init_checkpoint_sha256=init["sha256"],
               model_state_sha256_before=before, model_state_sha256_after=state_dict_sha(model.state_dict()),
               train_bank={"pictures": len(bank), "sha256": bank_sha(bank), "class_sizes_min_max":
                           [min(bank.class_sizes().values()), max(bank.class_sizes().values())]},
               batch_record_indices=[[int(i) for i in b["record_idx"]] for b in batches],
               what="gradient norms with respect to the encoder output z (train mode) of the first batches of the "
                    "seed's training order; lambda = target_ratio / median(|grad InfoNCE| / |grad mse_weight*MSE|)")
    if out["model_state_sha256_before"] != out["model_state_sha256_after"]:
        raise RuntimeError("calibration changed the model state")
    dest = calibration_path(cfg, args.seed)
    save_json(out, dest)
    with open(dest.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out["batches"][0].keys()))
        w.writeheader()
        w.writerows(out["batches"])
    print(json.dumps(out["weights"], indent=1), flush=True)
    print(f"wrote {dest}", flush=True)
    return out


def _weights(args, cfg) -> dict[str, float]:
    cal = json.loads(calibration_path(cfg, args.seed).read_text())
    if cal["temperature"] != args.temperature or cal["target_ratio"] != args.target_ratio:
        raise ValueError("calibration was made for another temperature or target ratio; run calibrate again")
    return {m: cal["weights"][m]["lambda"] for m in cal["weights"]}


def run_train(args) -> Path:
    from .train_stage1 import run_t2t_stage1

    base = base_config(args.seed)
    weights = None if ARMS[args.arm] == "none" else _weights(args, base)
    cfg = arm_config(args.arm, args.seed, args.epochs, weights, args.temperature, args.target_ratio,
                     getattr(args, "weight_scale", 1.0))
    print(f"arm={arm_label(args.arm, getattr(args, 'weight_scale', 1.0))} name={cfg['experiment']['name']} contrast={cfg['train']['instance_contrastive']}", flush=True)
    with run_lock(cfg["experiment"]["output_root"], cfg["experiment"]["name"]):
        summary = stage1_done(cfg)
        if summary is None:
            summary = run_t2t_stage1(cfg, resume=True)
            write_stage1_key(cfg)
    print(f"results={Path(cfg['experiment']['output_root']) / 'results/t2t/stage1' / cfg['experiment']['name']}", flush=True)
    return Path(summary["checkpoint_last"])


def arm_runs(args, extra: tuple[tuple[str, float], ...] = ()) -> dict[str, dict[str, Any]]:
    """The three formal arms, plus `extra` = ((arm, weight_scale), ...) exploratory arms keyed e.g. 'R2x10'."""
    base = base_config(args.seed)
    weights = _weights(args, base)
    root = Path(base["experiment"]["output_root"])
    out = {}
    for arm, scale in [(a, 1.0) for a in ARMS] + list(extra):
        cfg = arm_config(arm, args.seed, args.epochs, weights, args.temperature, args.target_ratio, scale)
        name = cfg["experiment"]["name"]
        out[arm_label(arm, scale)] = {"name": name, "config": cfg, "checkpoint_dir": root / "checkpoints/t2t/stage1" / name,
                    "results_dir": root / "results/t2t/stage1" / name,
                    "final": root / "checkpoints/t2t/stage1" / name / f"epoch_{args.epochs:02d}.pt"}
    return out


def parse_extra(items) -> tuple[tuple[str, float], ...]:
    """'R2x10 R2x100' -> (('R2', 10.0), ('R2', 100.0))."""
    out = []
    for item in items or []:
        arm, scale = item.split("x", 1)
        if arm not in ARMS:
            raise ValueError(f"unknown arm in {item!r}")
        out.append((arm, float(scale)))
    return tuple(out)


def run_compare(args) -> dict[str, Any]:
    extra = parse_extra(getattr(args, "extra_arms", None))
    arms = arm_runs(args, extra)
    missing = [a for a, r in arms.items() if not r["final"].exists()]
    if missing:
        raise FileNotFoundError(f"epoch-{args.epochs} checkpoint missing for {missing}")
    init = frozen_checkpoints(args.seed)["A/stage1/best.pt"]["path"]
    runs = {"A_init": init, **{a: str(r["final"]) for a, r in arms.items()}}
    args.contrast = (args.contrast or []) + ["R2-R1"]
    name = f"pilot_epoch{args.epochs:02d}" if not extra else f"sensitivity_epoch{args.epochs:02d}"
    return run_diagnose(args, runs=runs, reference="R0", name=name, with_references=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["audit", "diagnose", "calibrate", "train", "compare"])
    parser.add_argument("--arm", choices=list(ARMS), default="R0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--target-ratio", type=float, default=0.2)
    parser.add_argument("--calibration-batches", type=int, default=8)
    parser.add_argument("--shuffles", type=int, default=1000)
    parser.add_argument("--shuffle-seed", type=int, default=2023)
    parser.add_argument("--contrast", nargs="*", help="extra paired differences, e.g. D-B")
    parser.add_argument("--no-clip-text", action="store_true", help="skip the CLIP picture-caption reference")
    parser.add_argument("--weight-scale", type=float, default=1.0,
                        help="train: multiply the calibrated weight (exploratory arms, named e.g. R2x10)")
    parser.add_argument("--extra-arms", nargs="*", help="compare: also include exploratory arms, e.g. R2x10 R2x100")
    parser.add_argument("--split", choices=["val", "train"], default="val",
                        help="diagnose / compare: split to score (train = what the encoder has fitted)")
    args = parser.parse_args()
    if args.action == "audit":
        report = run_audit(args)
        if report["problems"]:
            raise SystemExit("audit found problems: " + "; ".join(report["problems"]))
    elif args.action == "diagnose":
        if args.contrast is None:
            args.contrast = ["D-B", "D-E", "C-B", "E-B"]
        run_diagnose(args)
    elif args.action == "calibrate":
        run_calibrate(args)
    elif args.action == "train":
        run_train(args)
    else:
        run_compare(args)


if __name__ == "__main__":
    main()
