#!/usr/bin/env python3
"""Train Thought2Text Stage 2 (CLIP priming) and Stage 3 (EEG adaptation) projector.

Supports loading the frozen LLM once and training multiple subjects and both modes
(`all` with Stage 2 and `no_stage2` without Stage 2) in a single GPU session.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from b2l.config import load_config
from b2l.hf_utils import pick_device
from b2l.t2t.projector_lm import load_frozen_llm
from b2l.t2t.train_stage23 import run_t2t_stage23


def _parse_int_list(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description="Thought2Text Stage 2 & Stage 3 projector training")
    ap.add_argument("--config", required=True, help="YAML config (e.g. configs/t2t/qwen25_7b_author.yaml)")
    ap.add_argument("--subjects", default=None, help="Comma-separated subjects, e.g. '0' or '1,2,3,4,5,6'")
    ap.add_argument("--modes", default="all,no_stage2", help="Comma-separated subset of 'all,no_stage2'")
    ap.add_argument("--stage1-ckpt", default=None, help="Override Stage-1 ChannelNet checkpoint path")
    ap.add_argument("--force-stage2", action="store_true", help="Re-run Stage 2 even if cached projector exists")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--resume", action="store_true",
                    help="Skip (subject, mode) units that are finished and match the current configuration")
    args = ap.parse_args()

    cfg = load_config(args.config, overrides=args.set)
    subjects = _parse_int_list(args.subjects) if args.subjects is not None else [int(cfg["data"].get("subject", 0))]
    modes = [m.strip().lower() for m in args.modes.split(",") if m.strip()]
    for m in modes:
        if m not in ("all", "no_stage2"):
            raise ValueError(f"Unknown mode {m!r}; expected 'all' or 'no_stage2'")

    todo = [(sub, mode) for sub in subjects for mode in modes]
    if args.resume:
        from b2l.t2t.resume import stage23_done

        pending = []
        for sub, mode in todo:
            if stage23_done(cfg, subject=sub, no_stage2=(mode == "no_stage2"), stage1_ckpt_override=args.stage1_ckpt):
                print(f"[resume] subject={sub} mode={mode}: already finished; skipping")
            else:
                pending.append((sub, mode))
        todo = pending
        if not todo:
            print("[resume] nothing left to train for this config")
            return 0

    llm_cfg = cfg["llm"]
    dev = pick_device(llm_cfg.get("device", "auto"))
    llm, tok = load_frozen_llm(
        model_name=str(llm_cfg["name"]),
        dtype_name=str(llm_cfg.get("dtype", "bfloat16")),
        device=dev,
        load_in_8bit=bool(llm_cfg.get("load_in_8bit", False)),
        gradient_checkpointing=bool(llm_cfg.get("gradient_checkpointing", True)),
    )

    first_stage2 = True
    for sub, mode in todo:
        summary = run_t2t_stage23(
            cfg,
            no_stage2=(mode == "no_stage2"),
            subject_override=sub,
            stage1_ckpt_override=args.stage1_ckpt,
            llm_and_tok=(llm, tok),
            force_stage2=(args.force_stage2 and first_stage2 and mode == "all"),
            resume=args.resume,
        )
        if mode == "all":
            first_stage2 = False
        print(
            f"Done llm={summary['llm']} proto={summary['protocol']} scope={summary['scope']} "
            f"mode={summary['mode']} -> {summary['checkpoint_selected']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
