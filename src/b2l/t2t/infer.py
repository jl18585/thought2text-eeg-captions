"""Unified inference for all 5 Thought2Text variants (all-subjects and subject-wise).

Loads the frozen LLM once and runs any requested subset of:
- `ALL`:          Stage 1 + 2 + 3 projector, EEG embedding + predicted object label
- `NO_STAGE2`:    Stage 1 + 3 projector (no Stage 2), EEG embedding + predicted object label
- `ONLY_EEG`:     `ALL` projector, EEG embedding only (no predicted object label in prompt)
- `ONLY_OBJ`:     Stage 1 predicted object label only (text-only LLM, no EEG embedding)
- `OBJ+RAND_EMB`: `ALL` projector, random embedding + predicted object label

Writes CSVs compatible with Thought2Text's official evaluation schema (`Ground Truth Image`,
`Expected object`, `Predicted object`, `Expected Caption`, `Generated Caption`) plus
diagnostic columns (`cls_correct`, `exp_hit`, `pred_hit`, `refuse`, `prompt_leak`, `n_tokens`).
"""
from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Sequence

import pandas as pd
import torch
from tqdm import tqdm

from ..hf_utils import pick_device
from ..utils import get_logger, git_info, now_str, save_json, set_seed, sha256_file
from .channelnet import ChannelNetEncoder
from .constants import VARIANT_NAMES, has_prompt_leak, is_refusal, mentions_object
from .dataset import CVPR2017TrialDataset, load_raw_cvpr2017, load_split_indices
from .projector_lm import Thought2TextProjectorLM, build_inference_prompt, load_frozen_llm
from .protocol import resolve_protocol
from .train_stage23 import llm_slug


def _make_random_embedding(
    emb: torch.Tensor,
    mode: str,
    eeg_embed_stats: dict[str, Any] | None,
    gen: torch.Generator,
) -> torch.Tensor:
    if mode == "uniform_0_1":
        # Exact Thought2Text `inference_chance2.py:152`: torch.rand() in [0, 1].
        return torch.rand(emb.shape, generator=gen, dtype=torch.float32).to(device=emb.device, dtype=emb.dtype)
    if mode == "matched_norm_gaussian":
        noise = torch.randn(emb.shape, generator=gen, dtype=torch.float32)
        if eeg_embed_stats and "mean" in eeg_embed_stats and "std" in eeg_embed_stats:
            mean = torch.tensor(eeg_embed_stats["mean"], dtype=torch.float32)
            std = torch.tensor(eeg_embed_stats["std"], dtype=torch.float32)
            noise = noise * std + mean
            target_norm = float(eeg_embed_stats.get("mean_l2_norm", 0.0))
            if target_norm > 0:
                noise = noise / noise.norm(dim=-1, keepdim=True).clamp_min(1e-6) * target_norm
        else:
            ref_norm = float(emb.float().norm(dim=-1).mean().item())
            if ref_norm > 0:
                noise = noise / noise.norm(dim=-1, keepdim=True).clamp_min(1e-6) * ref_norm
        return noise.to(device=emb.device, dtype=emb.dtype)
    raise ValueError(f"Unknown rand_emb_mode: {mode!r}")


def _variant_ckpt_path(
    out_root: Path,
    tag: str,
    slug: str,
    protocol_name: str,
    scope: str,
    variant: str,
    select_ckpt: str,
) -> Path:
    mode_dir = "no_stage2" if variant == "NO_STAGE2" else "all"
    return out_root / "checkpoints" / "t2t" / tag / slug / protocol_name / scope / mode_dir / f"projector_{select_ckpt}.pt"


def run_t2t_infer(
    cfg: dict[str, Any],
    *,
    variants: Sequence[str] = VARIANT_NAMES,
    subject_override: int | None = None,
    stage1_ckpt_override: str | Path | None = None,
    llm_and_tok: tuple[torch.nn.Module, Any] | None = None,
    max_samples: int | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Run inference for one or more Thought2Text variants and write per-variant CSVs + summary.

    `resume=True` (for sessions that may be cancelled): a variant whose CSV is complete for the same test rows,
    projector, Stage-1 checkpoint and decoding settings is skipped; an unfinished variant continues from the rows
    saved in `<variant>.partial.jsonl`. So that an interrupted run gives the same captions as an uninterrupted
    one, sampled variants (`do_sample` not False) are seeded per row in this mode, and the OBJ+RAND_EMB generator
    is advanced over rows that are already done. Greedy variants are unaffected. With `resume=False` the code
    path is unchanged.
    """
    proto = resolve_protocol(cfg)
    dcfg = proto["decoding"]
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
    select_ckpt = str(tr_cfg.get("select_checkpoint", "last" if proto["name"] == "author" else "best"))

    infer_dir = out_root / "results" / "t2t" / tag / slug / proto["name"] / scope / "infer"
    infer_dir.mkdir(parents=True, exist_ok=True)
    log = get_logger(f"t2t_infer_{slug}_{proto['name']}_{scope}", infer_dir / "infer.log")

    # ---- Load Stage-1 EEG encoder ----
    s1_ckpt_path = Path(stage1_ckpt_override or cfg["stage1"]["checkpoint"])
    s1_sha = sha256_file(s1_ckpt_path)
    s1_blob = torch.load(s1_ckpt_path, map_location="cpu", weights_only=False)
    eeg_encoder = ChannelNetEncoder.from_config(s1_blob["model_config"]).to(dev)
    eeg_encoder.load_state_dict(s1_blob["model"])
    eeg_encoder.eval()
    eeg_encoder.requires_grad_(False)
    id2label = {int(k): str(v) for k, v in s1_blob["id2label"].items()}
    embed_dim = int(s1_blob["model_config"]["embedding_size"])

    # ---- Load test split (never filtered by classifier accuracy!) ----
    splits_path = data_cfg["splits_all_path"] if subject == 0 else data_cfg["splits_single_path"]
    raw = load_raw_cvpr2017(data_cfg["eeg_dataset"], subject=subject)
    split_align = str(proto["splits"]["single_split_align"])
    test_idx, dropped = load_split_indices(raw, splits_path, "test", split_num, len_min, len_max, align=split_align)
    if max_samples is not None:
        test_idx = test_idx[: int(max_samples)]
    test_ds = CVPR2017TrialDataset(raw, test_idx, data_cfg["image_dir"], None, time_low, time_high, load_captions=True)
    log.info(f"Test split ({scope}): n={len(test_ds)} (dropped_by_len={dropped}) | variants={list(variants)}")

    # Pre-run Stage-1 EEG encoder once over all test trials so every variant sees identical embeddings & labels.
    test_records: list[dict[str, Any]] = []
    with torch.no_grad():
        for pos in range(len(test_ds)):
            item = test_ds[pos]
            eeg = item["eeg"].unsqueeze(0).to(dev)
            emb, logits = eeg_encoder(eeg)
            pred_id = int(logits.argmax(dim=1).item())
            pred_label = id2label[pred_id]
            test_records.append(
                {
                    "record_idx": item["record_idx"],
                    "subject": item["subject"],
                    "image_path": item["image_path"],
                    "expected_object": item["label_string"],
                    "predicted_object": pred_label,
                    "expected_caption": item["caption"],
                    "eeg_embed": emb.squeeze(0).detach().float().cpu(),
                    "cls_correct": bool(pred_label == item["label_string"]),
                }
            )
    cls_acc = sum(int(r["cls_correct"]) for r in test_records) / max(1, len(test_records))
    log.info(f"Stage-1 test classification accuracy ({scope}, n={len(test_records)}): {cls_acc:.4f}")

    # ---- Load frozen LLM once ----
    if llm_and_tok is not None:
        llm, tok = llm_and_tok
    else:
        llm, tok = load_frozen_llm(
            model_name=model_name,
            dtype_name=str(llm_cfg.get("dtype", "bfloat16")),
            device=dev,
            load_in_8bit=bool(llm_cfg.get("load_in_8bit", False)),
            gradient_checkpointing=False,
        )

    max_new = int(dcfg.get("max_new_tokens", 100))
    rep_pen = float(dcfg.get("repetition_penalty", 1.1))
    rand_mode = str(dcfg.get("rand_emb_mode", "matched_norm_gaussian"))

    variant_summaries: dict[str, Any] = {}
    t_all = time.time()

    for variant in variants:
        v_norm = variant.strip().upper()
        if v_norm not in VARIANT_NAMES:
            raise ValueError(f"Unknown variant {variant!r}; expected one of {VARIANT_NAMES}")

        t0 = time.time()
        ckpt_path = _variant_ckpt_path(out_root, tag, slug, proto["name"], scope, v_norm, select_ckpt)
        csv_path = infer_dir / f"{v_norm}.csv"
        done_path = infer_dir / f"{v_norm}.done.json"
        part_path = infer_dir / f"{v_norm}.partial.jsonl"
        rows: list[dict[str, Any]] = []
        resume_key = None
        if resume:
            resume_key = json.loads(json.dumps({
                "n": len(test_records),
                "record_idx": [int(r["record_idx"]) for r in test_records],
                "projector_sha256": sha256_file(ckpt_path) if (v_norm != "ONLY_OBJ" and ckpt_path.exists()) else None,
                "stage1_sha256": s1_sha,
                "decoding": dcfg,
                "prompt": proto.get("prompt"),
                "seed": seed,
            }, sort_keys=True, default=str))
            if done_path.exists() and csv_path.exists():
                try:
                    done = json.loads(done_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    done = {}
                if done.get("key") == resume_key:
                    variant_summaries[v_norm] = done["summary"]
                    log.info(f"[{v_norm:12s}] resume: already finished (n={done['summary']['n']}); skipping")
                    continue
            if part_path.exists():
                lines = []
                for x in part_path.read_text(encoding="utf-8", errors="replace").splitlines():
                    try:
                        lines.append(json.loads(x))
                    except ValueError:              # a row cut off by a cancelled session: stop there
                        break
                if lines and lines[0].get("key") == resume_key:
                    rows = [x["row"] for x in lines[1:] if "row" in x][: len(test_records)]
                    log.info(f"[{v_norm:12s}] resume: continuing after {len(rows)}/{len(test_records)} saved rows")
            if not rows:
                part_path.write_text(json.dumps({"key": resume_key}) + "\n", encoding="utf-8")
            else:                                   # rewrite, so a row cut off by a cancelled session is dropped
                part_path.write_text(
                    "".join(json.dumps(x) + "\n" for x in [{"key": resume_key}] + [{"row": r} for r in rows]),
                    encoding="utf-8",
                )
        n_done_before = len(rows)
        eeg_embed_stats = None
        if v_norm != "ONLY_OBJ":
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Missing projector checkpoint for variant {v_norm}: {ckpt_path}")
            p_blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            n_soft = int(p_blob.get("n_soft_tokens", 1))
            wrapper = Thought2TextProjectorLM(llm=llm, tok=tok, embed_dim=embed_dim, n_soft_tokens=n_soft)
            wrapper.mm_proj.load_state_dict(p_blob["mm_proj"])
            wrapper.mm_proj.to(wrapper.llm_device)
            wrapper.mm_proj.eval()
            eeg_embed_stats = p_blob.get("eeg_embed_stats")
            ckpt_sha = sha256_file(ckpt_path)
        else:
            wrapper = Thought2TextProjectorLM(llm=llm, tok=tok, embed_dim=embed_dim, n_soft_tokens=1)
            wrapper.mm_proj.to(wrapper.llm_device)
            wrapper.mm_proj.eval()
            ckpt_sha = None

        do_sample = dcfg["all_do_sample"] if v_norm in ("ALL", "NO_STAGE2") else dcfg["ablation_do_sample"]
        rand_gen = torch.Generator()
        rand_gen.manual_seed(seed + 1009)

        part_f = open(part_path, "a", encoding="utf-8") if resume else None
        for row_i, rec in enumerate(tqdm(test_records, desc=f"{slug}/{proto['name']}/{scope}/{v_norm}", leave=False)):
            if row_i < n_done_before:
                if v_norm == "OBJ+RAND_EMB":        # keep the random-embedding stream aligned with a full run
                    _make_random_embedding(rec["eeg_embed"], rand_mode, eeg_embed_stats, rand_gen)
                continue
            if resume and do_sample is not False:
                torch.manual_seed(seed * 100003 + VARIANT_NAMES.index(v_norm) * 10007 + row_i)
            p_info = build_inference_prompt(tok, v_norm, rec["predicted_object"], proto, model_name=model_name)

            if v_norm == "ONLY_OBJ":
                gen_text, n_tok = wrapper.generate_text_only(
                    input_ids=p_info["input_ids"],
                    pred_label_string=rec["predicted_object"],
                    only_obj_mode=p_info["only_obj_mode"],
                    max_new_tokens=max_new,
                    repetition_penalty=rep_pen,
                    do_sample=do_sample,
                )
            else:
                mm_emb = rec["eeg_embed"]
                if v_norm == "OBJ+RAND_EMB":
                    mm_emb = _make_random_embedding(mm_emb, rand_mode, eeg_embed_stats, rand_gen)
                gen_text, n_tok = wrapper.generate_from_embed(
                    mm_embed=mm_emb,
                    pre_ids=p_info["pre_ids"],
                    suf_ids=p_info["suf_ids"],
                    max_new_tokens=max_new,
                    repetition_penalty=rep_pen,
                    do_sample=do_sample,
                )

            rows.append(
                {
                    "Ground Truth Image": rec["image_path"],
                    "Expected object": rec["expected_object"],
                    "Predicted object": rec["predicted_object"],
                    "Expected Caption": rec["expected_caption"],
                    "Generated Caption": gen_text,
                    "subject": rec["subject"],
                    "cls_correct": int(rec["cls_correct"]),
                    "exp_hit": int(mentions_object(gen_text, rec["expected_object"])),
                    "pred_hit": int(mentions_object(gen_text, rec["predicted_object"])),
                    "refuse": int(is_refusal(gen_text)),
                    "prompt_leak": int(has_prompt_leak(gen_text)),
                    "n_tokens": int(n_tok),
                }
            )
            if part_f is not None:
                part_f.write(json.dumps({"row": rows[-1]}) + "\n")
                part_f.flush()
        if part_f is not None:
            part_f.close()

        df = pd.DataFrame(rows)
        df.to_csv(csv_path, index=False)

        n = len(rows)
        v_sum = {
            "variant": v_norm,
            "csv_path": str(csv_path),
            "n": n,
            "cls_acc": float(df["cls_correct"].mean()) if n else 0.0,
            "exp_hit": float(df["exp_hit"].mean()) if n else 0.0,
            "pred_hit": float(df["pred_hit"].mean()) if n else 0.0,
            "refuse_rate": float(df["refuse"].mean()) if n else 0.0,
            "prompt_leak_rate": float(df["prompt_leak"].mean()) if n else 0.0,
            "mean_tokens": float(df["n_tokens"].mean()) if n else 0.0,
            "do_sample": do_sample,
            "projector_checkpoint": None if v_norm == "ONLY_OBJ" else str(ckpt_path),
            "projector_checkpoint_sha256": ckpt_sha,
            "seconds": round(time.time() - t0, 1),
        }
        variant_summaries[v_norm] = v_sum
        if resume:
            v_sum["resumed_rows"] = int(n_done_before)
            done_path.write_text(json.dumps({"key": resume_key, "summary": v_sum}, indent=2), encoding="utf-8")
            part_path.unlink(missing_ok=True)
        log.info(
            f"[{v_norm:12s}] n={n} cls_acc={v_sum['cls_acc']:.3f} exp_hit={v_sum['exp_hit']:.3f} "
            f"pred_hit={v_sum['pred_hit']:.3f} refuse={v_sum['refuse_rate']:.3f} "
            f"leak={v_sum['prompt_leak_rate']:.3f} ({v_sum['seconds']}s)"
        )

    summary = {
        "stage": "t2t_infer",
        "tag": tag,
        "llm": model_name,
        "protocol": proto["name"],
        "resolved_protocol": proto,
        "scope": scope,
        "subject": subject,
        "stage1_checkpoint": str(s1_ckpt_path),
        "stage1_checkpoint_sha256": s1_sha,
        "variants": variant_summaries,
        "seconds": round(time.time() - t_all, 1),
        "git": git_info(),
        "created": now_str(),
    }
    save_json(summary, infer_dir / "summary.json")
    return summary
