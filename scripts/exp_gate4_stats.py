#!/usr/bin/env python
"""Compute Gate 4 extended causal intervention statistics, CLIPScore, and paired bootstrap 95% CIs.

Supports both validation Gate 4 (`results/exp_nvol/<sub-01>/<tag>/gate4/causal_captions.csv`)
and test Gate 4 (`results/exp_nvol/<sub-01>/<tag>/test_eval/gate4/causal_captions.csv`).

Usage:
    python scripts/exp_gate4_stats.py --config configs/exp_gate3_dual_llm_v3.yaml --split val
    python scripts/exp_gate4_stats.py --config configs/exp_gate3_dual_llm_v3.yaml --split test
    python scripts/exp_gate4_stats.py --config configs/exp_gate3_dual_llm_v3.yaml --split both
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from b2l.config import load_config, repo_path  # noqa: E402
from b2l.gate4_analysis import analyze_gate4_captions  # noqa: E402
from b2l.temporal_nvol import load_named_features  # noqa: E402
from b2l.utils import load_json  # noqa: E402


def _run_one(cfg: dict, split_kind: str, probe_json: Path | None, no_clip: bool, n_boot: int) -> None:
    G3 = cfg["gate3"]
    subject = cfg["subject"]
    tag = str(G3["tag"])
    root = Path(cfg["experiment"]["output_root"])
    seed = int(cfg["experiment"]["seed"])

    if split_kind == "val":
        g4_dir = root / "results" / "exp_nvol" / subject / tag / "gate4"
        if not (g4_dir / "causal_captions.csv").exists():
            # Fallback to repo copy if running CPU-only locally
            g4_dir = repo_path("results") / "exp_nvol" / subject / tag / "gate4"
        split_label = "val_concept_740"
    else:
        g4_dir = root / "results" / "exp_nvol" / subject / tag / "test_eval" / "gate4"
        if not (g4_dir / "causal_captions.csv").exists():
            g4_dir = repo_path("results") / "exp_nvol" / subject / tag / "test_eval" / "gate4"
        split_label = "test_200"

    csv_path = g4_dir / "causal_captions.csv"
    if not csv_path.exists():
        print(f"[Gate4Stats] Skipping {split_kind}: {csv_path} not found")
        return

    img_feats = None
    if not no_clip:
        try:
            proc = Path(cfg["paths"]["processed_dir"])
            if split_kind == "val":
                man = pd.read_csv(proc / "manifest_train.csv").sort_values("cond_idx").reset_index(drop=True)
                split = load_json(repo_path(cfg["split"]["split_file"]))
                va_idx = np.asarray(split["val_idx"], dtype=np.int64)
                feats = load_named_features(cfg, "clip_vitl14", man, part="train")
                img_feats = feats[va_idx]
            else:
                man = pd.read_csv(proc / "manifest_test.csv").sort_values("cond_idx").reset_index(drop=True)
                img_feats = load_named_features(cfg, "clip_vitl14", man, part="test")
        except Exception as exc:
            print(f"[Gate4Stats] Warning: CLIP image features unavailable for {split_kind} ({exc}); running lexical stats only")
            img_feats = None

    clip_model = str((G3.get("clip_eval") or {}).get("model_name", "openai/clip-vit-large-patch14"))
    analyze_gate4_captions(
        causal_csv=csv_path,
        out_dir=g4_dir,
        tag=tag,
        subject=subject,
        split_label=split_label,
        image_features=img_feats,
        clip_model_name=clip_model,
        probe_json=probe_json,
        n_boot=n_boot,
        seed=seed,
    )
    print(f"[Gate4Stats] {split_kind} done -> {g4_dir / 'gate4_extended_report.md'}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/exp_gate3_dual_llm_v3.yaml")
    ap.add_argument("--split", choices=["val", "test", "both"], default="both")
    ap.add_argument("--probe-json", default=None)
    ap.add_argument("--no-clip", action="store_true", help="Skip CLIPScore/Cap2Img (CPU-only lexical + bootstrap)")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    pjson = Path(args.probe_json) if args.probe_json else None

    splits = ["val", "test"] if args.split == "both" else [args.split]
    for sp in splits:
        _run_one(cfg, sp, pjson, args.no_clip, args.n_boot)
    return 0


if __name__ == "__main__":
    sys.exit(main())
