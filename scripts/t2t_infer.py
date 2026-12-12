#!/usr/bin/env python3
"""Run Thought2Text inference across variants (`ALL,NO_STAGE2,ONLY_EEG,ONLY_OBJ,OBJ+RAND_EMB`).

Loads the frozen LLM once and executes across all requested subjects and variants.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from b2l.config import load_config
from b2l.hf_utils import pick_device
from b2l.t2t.constants import VARIANT_NAMES
from b2l.t2t.infer import run_t2t_infer
from b2l.t2t.projector_lm import load_frozen_llm


def _parse_int_list(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description="Thought2Text 5-variant inference")
    ap.add_argument("--config", required=True, help="LLM YAML config (e.g. configs/t2t/qwen25_7b_author.yaml)")
    ap.add_argument("--subjects", default=None, help="Comma-separated subjects, e.g. '0' or '1,2,3,4,5,6'")
    ap.add_argument(
        "--variants",
        default=",".join(VARIANT_NAMES),
        help="Comma-separated variants from ALL,NO_STAGE2,ONLY_EEG,ONLY_OBJ,OBJ+RAND_EMB",
    )
    ap.add_argument("--stage1-ckpt", default=None, help="Override Stage-1 ChannelNet checkpoint path")
    ap.add_argument("--max-samples", type=int, default=None, help="Optional cap for quick debugging")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--resume", action="store_true",
                    help="Skip finished variants and continue unfinished ones from their saved rows")
    args = ap.parse_args()

    cfg = load_config(args.config, overrides=args.set)
    subjects = _parse_int_list(args.subjects) if args.subjects is not None else [int(cfg["data"].get("subject", 0))]
    variants = [v.strip().upper() for v in args.variants.split(",") if v.strip()]

    llm_cfg = cfg["llm"]
    dev = pick_device(llm_cfg.get("device", "auto"))
    llm, tok = load_frozen_llm(
        model_name=str(llm_cfg["name"]),
        dtype_name=str(llm_cfg.get("dtype", "bfloat16")),
        device=dev,
        load_in_8bit=bool(llm_cfg.get("load_in_8bit", False)),
        gradient_checkpointing=False,
    )

    for sub in subjects:
        summary = run_t2t_infer(
            cfg,
            variants=variants,
            subject_override=sub,
            stage1_ckpt_override=args.stage1_ckpt,
            llm_and_tok=(llm, tok),
            max_samples=args.max_samples,
            resume=args.resume,
        )
        print(f"Inference done: llm={summary['llm']} proto={summary['protocol']} scope={summary['scope']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
