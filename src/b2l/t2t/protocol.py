"""Dual-track protocol presets (`author` vs `clean`) for Thought2Text reproduction.

Centralizes every paper-vs-code discrepancy audited in `abhijitmishra/Thought2Text` so
experiments can either reproduce the authors' code line-for-line (`protocol="author"`)
or run a controlled, bug-fixed comparison (`protocol="clean"`), with per-field YAML overrides.
"""
from __future__ import annotations

import copy
from typing import Any

PROTOCOL_PRESETS: dict[str, dict[str, Any]] = {
    "author": {
        "stage1": {
            "lr": 2.0e-5,              # args.py:74 default (paper Section 5.2 writes 1e-4)
            "mse_weight": 1.0,         # train_eeg_classifier.py:65: cls_loss + emb_loss
            "ce_weight": 1.0,
            "val_drop_last": True,     # train_eeg_classifier.py:164
            "val_shuffle": True,       # train_eeg_classifier.py:165
        },
        "prompt": {
            "system": "You are a helpful assistant.",
            "user_with_label": "<image> <label_string> Describe this image in one sentence:",
            "user_only_eeg": "<image> Describe this image in one sentence:",
            "user_only_obj_clean": "<label_string> Describe this image in one sentence:",
            "strip_suffix_on_infer": True,   # inference.py:138 suffix.strip()
        },
        "tokenization": {
            "author_eos_pad_slice": True,    # model.py:241-298 eos==pad length bug
            "max_len": 512,
        },
        "loss": {
            "mask_prompt": False,            # model.py:289-298 computes CE on prompt + caption
        },
        "stage3": {
            "filter_correct_only": True,     # datautils.py:248-278 Filter
            "encoder_eval_during_filter": False,  # finetune_llm.py:166 leaves encoder in train()
        },
        "splits": {
            # datautils.py: the 0..999 indices of block_splits_by_image_single.pth are applied to the record
            # list of one subject. Subject 1 has 11 records fewer than the others, so for it the positions
            # point at other pictures and 87 of its 163 subject-wise test trials lie in the all-subject train
            # split the Stage-1 encoder was trained on (results/t2t/split_audit.json).
            "single_split_align": "position",
        },
        "decoding": {
            "max_new_tokens": 100,
            "repetition_penalty": 1.1,
            "all_do_sample": False,          # inference.py:156
            "ablation_do_sample": None,      # inference_{only_eeg,chance,chance2}.py omit do_sample
            "only_obj_mode": "author_buggy", # inference_chance.py keeps <image> & leaks prompt
            "rand_emb_mode": "uniform_0_1",  # inference_chance2.py torch.rand()
        },
    },
    "clean": {
        "stage1": {
            "lr": 1.0e-4,              # paper Section 5.2
            "mse_weight": 0.5,         # paper Eq. (1), alpha = 0.5
            "ce_weight": 0.5,
            "val_drop_last": False,
            "val_shuffle": False,
        },
        "prompt": {
            "system": "You are a helpful assistant.",
            "user_with_label": "<image> <label_string> Describe this image in one sentence:",
            "user_only_eeg": "<image> Describe this image in one sentence:",
            "user_only_obj_clean": "<label_string> Describe this image in one sentence:",
            "strip_suffix_on_infer": False,  # consistent with training tokenization
        },
        "tokenization": {
            "author_eos_pad_slice": False,   # exact token lengths; fixes Qwen/Mistral label truncation
            "max_len": 512,
        },
        "loss": {
            "mask_prompt": True,             # caption + end-of-turn tokens only (matches paper)
        },
        "stage3": {
            "filter_correct_only": False,    # train on all Stage-3 EEG trials (toggleable via YAML)
            "encoder_eval_during_filter": True,
        },
        "splits": {
            "single_split_align": "picture",  # pick a subject's trials by picture; no overlap with Stage-1 training
        },
        "decoding": {
            "max_new_tokens": 100,
            "repetition_penalty": 1.1,
            "all_do_sample": False,
            "ablation_do_sample": False,     # unified greedy decoding across all 5 variants
            "only_obj_mode": "clean",        # removes <image> and slices off prompt tokens cleanly
            "rand_emb_mode": "matched_norm_gaussian",
        },
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def resolve_protocol(cfg: dict) -> dict[str, Any]:
    """Return resolved protocol settings by merging YAML overrides onto the `author` or `clean` preset."""
    name = str(cfg.get("protocol", "author")).lower()
    if name not in PROTOCOL_PRESETS:
        raise ValueError(f"Unknown Thought2Text protocol {name!r}; expected one of {sorted(PROTOCOL_PRESETS)}")
    preset = copy.deepcopy(PROTOCOL_PRESETS[name])
    overrides = {k: cfg[k] for k in preset if k in cfg and isinstance(cfg[k], dict)}
    resolved = _deep_merge(preset, overrides)
    resolved["name"] = name
    return resolved
