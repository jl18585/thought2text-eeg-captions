"""Paired teacher and EEG interventions using the exact clean caption decoder."""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import random

import torch
import torch.nn.functional as F

from ..hf_utils import pick_device
from ..utils import save_json, sha256_file
from .channelnet import ChannelNetEncoder
from .dataset import CVPR2017TrialDataset, extract_or_load_clip_embeddings, load_raw_cvpr2017, load_split_indices
from .projector_lm import build_inference_prompt, build_training_example
from .protocol import resolve_protocol
from .token_kd import derange_images, load_decoder
from .train_stage23 import llm_slug


def load_encoder(path, dev):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if blob["protocol"] != "clean":
        raise ValueError("Controls require a clean EEG encoder")
    encoder = ChannelNetEncoder.from_config(blob["model_config"]).to(dev)
    encoder.load_state_dict(blob["model"])
    return encoder.eval(), {int(k): v for k, v in blob["id2label"].items()}


def _dataset(cfg, split, device, need_clip):
    d = cfg["data"]
    raw = load_raw_cvpr2017(d["eeg_dataset"], subject=0)
    idx, _ = load_split_indices(raw, d["splits_all_path"], split, d["split_num"], d["len_min"], d["len_max"])
    clip = None
    if need_clip:
        clip = extract_or_load_clip_embeddings(raw.images, d["image_dir"], d["clip_model"],
                                               d["image_variant"], d["clip_cache_path"], device=device)
    return CVPR2017TrialDataset(raw, idx, d["image_dir"], clip, d["time_low"], d["time_high"])


@torch.no_grad()
def generate_controls(cfg, teacher, baseline, action, split, pair_seed, limit, phase_select="both"):
    probe = action == "probe"
    if probe:
        split = "val"
    proto = resolve_protocol(cfg)
    dev = pick_device(cfg["llm"].get("device", "auto"))
    ds = _dataset(cfg, split, dev, probe)
    name = cfg["llm"]["name"]
    root = Path(cfg["experiment"]["output_root"])
    tag = cfg["experiment"]["tag"]
    out = root / "results/t2t" / tag / llm_slug(name) / "clean/all/controls"
    out.mkdir(exist_ok=True, parents=True)
    decoder = load_decoder(teacher, name, dev, cfg["llm"]["dtype"])
    if not probe:
        enc, native_labels = load_encoder(cfg["stage1"]["checkpoint"], dev)
        fixed, labels = load_encoder(baseline, dev)
    rows = []
    by_image = {}
    by_subject = defaultdict(dict)
    for item in ds:
        i = item["image_id"]
        if probe and i in by_image:
            continue
        row = {k: item[k] for k in ("record_idx", "subject", "image_id", "image_path", "label_string", "caption")}
        if probe:
            row["vector"] = item["clip_embed"]
        else:
            vector, logits = enc(item["eeg"][None].to(dev))
            row["vector"] = vector[0].cpu()
            row["native_label"] = native_labels[int(logits.argmax())]
        row["fixed_label"] = item["label_string"] if probe else labels[int(fixed(item["eeg"][None].to(dev))[1].argmax())]
        by_image[i] = row
        by_subject[item["subject"]][i] = row
        rows.append(row)
    foils = derange_images([(i["label_string"], i["image_id"]) for i in rows], pair_seed)
    donors = {s: derange_images([(r["label_string"], i) for i, r in group.items()], pair_seed+s)
              for s, group in by_subject.items()}
    eligible = [r for r in rows if r["image_id"] in foils and
                (probe or r["image_id"] in donors[r["subject"]])]
    rng = random.Random(pair_seed)
    if limit and len(eligible) > limit:
        selected = rng.sample(eligible, limit)
    else:
        selected = eligible
    if not selected:
        raise ValueError(f"No eligible different-image, same-class pairs in {split}")
    suffix = f"{action}_{split}_pairs{pair_seed}_" + (f"limit{limit}" if limit else "full")
    provenance = {"split": split, "pair_seed": pair_seed, "candidates": len(rows), "eligible": len(eligible),
                  "selected": len(selected), "teacher": sha256_file(teacher), "model": name,
                  "split_sha256": sha256_file(cfg["data"]["splits_all_path"])}
    if not probe:
        provenance.update(student=sha256_file(cfg["stage1"]["checkpoint"]), fixed_classifier=sha256_file(baseline))
    phases = ["stage2", "stage3"] if phase_select == "both" else [phase_select]
    if probe:
        phases = ["teacher"]
    for phase in phases:
        if phase == "stage3":
            path = root / "checkpoints/t2t" / tag / llm_slug(name) / "clean/all/all/projector_best.pt"
            blob = torch.load(path, map_location="cpu", weights_only=False)
            if blob["stage1_checkpoint_sha256"] != provenance["student"]:
                raise ValueError("Stage-3 checkpoint belongs to a different encoder")
            decoder.mm_proj.load_state_dict(blob["mm_proj"])
            provenance["stage3_projector"] = sha256_file(path)
        target = out / f"{suffix}_{phase}.jsonl"
        results = []
        for row in selected:
            i, sub = row["image_id"], row["subject"]
            foil = by_image[foils[i]]
            donor = foil if probe else by_subject[sub][donors[sub][i]]
            prompt = build_inference_prompt(decoder.tok, "ALL", row["fixed_label"], proto, name)
            result = {k: v for k, v in row.items() if k != "vector"}
            result.update(foil_id=foil["image_id"], foil_path=foil["image_path"], donor_id=donor["image_id"])
            for cond, source in (("matched", row), ("swapped", donor)):
                v = source["vector"]
                result[cond], _ = decoder.generate_from_embed(v, prompt["pre_ids"], prompt["suf_ids"],
                    max_new_tokens=proto["decoding"]["max_new_tokens"],
                    repetition_penalty=proto["decoding"]["repetition_penalty"], do_sample=False)
                if probe:
                    ex = build_training_example(decoder.tok, row["fixed_label"], row["caption"], proto, name)
                    logits, answer = decoder.answer_logits(v[None], [ex])
                    nll = F.cross_entropy(logits, answer, reduction="none")
                    result[cond + "_logp"] = (-nll).tolist()
                    result["answer_ids"] = answer.tolist()
                    result["answer_tokens"] = decoder.tok.convert_ids_to_tokens(result["answer_ids"])
            if not probe:
                result["standard"] = result["matched"]
                if row["native_label"] != row["fixed_label"]:
                    native = build_inference_prompt(decoder.tok, "ALL", row["native_label"], proto, name)
                    result["standard"], _ = decoder.generate_from_embed(
                        row["vector"], native["pre_ids"], native["suf_ids"],
                        max_new_tokens=proto["decoding"]["max_new_tokens"],
                        repetition_penalty=proto["decoding"]["repetition_penalty"], do_sample=False)
            results.append(result)
        tmp = target.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results))
        tmp.replace(target)
        if probe:
            provenance["mean_image_delta_logp"] = sum(
                (sum(r["matched_logp"]) - sum(r["swapped_logp"])) / len(r["answer_ids"]) for r in results
            ) / len(results)
        save_json(provenance, target.with_suffix(".meta.json"))
        print(target, flush=True)
