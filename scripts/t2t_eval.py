#!/usr/bin/env python3
"""Evaluate Thought2Text generated captions (all-subjects, subject-wise, or author predictions.zip)."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from b2l.config import load_config
from b2l.t2t.constants import VARIANT_NAMES
from b2l.t2t.evaluate import (
    evaluate_author_predictions_zip,
    evaluate_infer_directory,
    render_comparison_markdown,
)
from b2l.t2t.resume import eval_done
from b2l.t2t.train_stage23 import llm_slug
from b2l.utils import save_json


def _parse_int_list(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate Thought2Text predictions")
    ap.add_argument("--eval-config", default="configs/t2t/eval.yaml", help="Eval YAML config")
    ap.add_argument("--llm-config", default=None, help="LLM YAML config (required unless --author-zip is set)")
    ap.add_argument("--subjects", default="0", help="Comma-separated subjects, e.g. '0' or '0,1,2,3,4,5,6'")
    ap.add_argument("--variants", default=",".join(VARIANT_NAMES), help="Comma-separated variants to evaluate")
    ap.add_argument("--judge", default=None, choices=["none", "phi4", "gpt4o", "both"], help="Override judge_mode")
    ap.add_argument("--no-bert", action="store_true", help="Skip BERTScore (useful for fast CPU checks)")
    ap.add_argument("--author-zip", default=None, help="Path to Thought2Text official eval/predictions.zip")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--resume", action="store_true",
                    help="Skip scopes whose evaluation is newer than all of their prediction CSVs")
    args = ap.parse_args()

    ecfg = load_config(args.eval_config, overrides=args.set)
    ev = ecfg["eval"]
    judge_mode = args.judge or str(ev.get("judge_mode", "none"))
    compute_bert = (not args.no_bert) and bool(ev.get("compute_bert", True))
    bert_device = None if ev.get("bert_device") in (None, "auto") else str(ev["bert_device"])
    phi4_cfg = ev.get("phi4", {})
    openai_cfg = ev.get("openai", {})
    out_root = Path(ecfg["experiment"]["output_root"])

    if args.author_zip:
        eval_dir = out_root / "results" / "t2t" / "author_zip_anchor"
        summary = evaluate_author_predictions_zip(
            zip_path=args.author_zip,
            eval_dir=eval_dir,
            compute_bert=compute_bert,
            bert_device=bert_device,
            judge_mode=judge_mode,
            phi4_cfg=phi4_cfg,
            openai_model=str(openai_cfg.get("model", "gpt-4o")),
            openai_workers=int(openai_cfg.get("max_workers", 8)),
        )
        print(f"Author zip anchor evaluation written to {eval_dir / 'comparison.md'} ({len(summary['systems'])} systems)")
        return 0

    if not args.llm_config:
        raise ValueError("Provide --llm-config or --author-zip")

    lcfg = load_config(args.llm_config, overrides=args.set)
    tag = str(lcfg["experiment"]["tag"])
    slug = llm_slug(str(lcfg["llm"]["name"]))
    proto_name = str(lcfg.get("protocol", "author")).lower()
    subjects = _parse_int_list(args.subjects)
    variants = [v.strip().upper() for v in args.variants.split(",") if v.strip()]

    subject_rows: list[tuple[str, dict]] = []
    for sub in subjects:
        scope = "all" if sub == 0 else f"subject-{sub}"
        base_dir = out_root / "results" / "t2t" / tag / slug / proto_name / scope
        infer_dir = base_dir / "infer"
        eval_dir = base_dir / "eval"
        if not infer_dir.exists():
            print(f"Skipping {scope}: {infer_dir} does not exist")
            continue
        summary = eval_done(infer_dir, eval_dir, variants, judge_mode, compute_bert) if args.resume else None
        if summary is not None:
            print(f"[resume] {scope}: evaluation already finished; skipping")
        else:
            summary = evaluate_infer_directory(
                infer_dir=infer_dir,
                eval_dir=eval_dir,
                title=f"Thought2Text ({slug}, protocol={proto_name}, scope={scope})",
                variants=variants,
                compute_bert=compute_bert,
                bert_device=bert_device,
                judge_mode=judge_mode,
                phi4_cfg=phi4_cfg,
                openai_model=str(openai_cfg.get("model", "gpt-4o")),
                openai_workers=int(openai_cfg.get("max_workers", 8)),
            )
        print(f"Evaluated {scope} -> {eval_dir / 'comparison.md'}")
        if sub != 0:
            for v, m in summary["variants"].items():
                subject_rows.append((f"{scope}:{v}", m))

    if subject_rows:
        agg_dir = out_root / "results" / "t2t" / tag / slug / proto_name
        md = render_comparison_markdown(f"Thought2Text Subject-Wise ({slug}, protocol={proto_name})", subject_rows)
        (agg_dir / "subject_wise_comparison.md").write_text(md, encoding="utf-8")
        save_json(
            {"llm": lcfg["llm"]["name"], "protocol": proto_name, "rows": {k: v for k, v in subject_rows}},
            agg_dir / "subject_wise_summary.json",
        )
        print(f"Subject-wise aggregate written to {agg_dir / 'subject_wise_comparison.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
