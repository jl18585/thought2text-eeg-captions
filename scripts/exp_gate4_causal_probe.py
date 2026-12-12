#!/usr/bin/env python
"""Gate 4 CLI: Causal Token Masking & Attribute/Relation Double-Dissociation Probe (connects to probe_annotation.md).

Generates three matched captions per validation sample for G3-4 (Disentangled-Dual):
    - full:           [Early->Mid tokens ; Late->High tokens]
    - mask_early_mid: [Mean Mid tokens   ; Late->High tokens]   (ablates early visual attributes)
    - mask_late_high: [Early->Mid tokens ; Mean High tokens]    (ablates late semantics / relations)

If `--probe-json` (exported from annotation/annotate_val.html, see docs/probe_annotation.md) is supplied,
also scores phrase-pair accuracy on visual attributes (color/material/shape/count) vs semantic/relation items
and saves a side-by-side causal intervention table for human/automatic verification.

Usage:
    python scripts/exp_gate4_causal_probe.py --config configs/exp_gate3_dual_llm.yaml [--probe-json metadata/probes/...]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from b2l.caption_utils import mentions_concept, unigram_f1  # noqa: E402
from b2l.config import load_config, repo_path  # noqa: E402
from b2l.data.captions import load_captions_checked  # noqa: E402
from b2l.dual_caption import run_causal_token_masking  # noqa: E402
from b2l.hf_utils import from_pretrained_dtype, pick_device, torch_dtype  # noqa: E402
from b2l.models import adapter_from_checkpoint  # noqa: E402
from b2l.train_adapter import CaptionLM, build_prompt  # noqa: E402
from b2l.utils import load_json, now_str, save_json  # noqa: E402

ATTRIBUTE_TYPES = {"color", "material", "shape", "size", "count", "颜色", "材质", "形状/大小", "数量"}
SEMANTIC_TYPES = {"scene", "relation", "state", "action", "场景/背景", "关系", "状态/动作"}


def _phrase_hit(text: str, phrase: str) -> bool:
    return phrase.strip().lower() in text.strip().lower()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/exp_gate3_dual_llm.yaml")
    ap.add_argument("--probe-json", default=None, help="Optional exported probe_annotations_*.json (docs/probe_annotation.md)")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    G3 = cfg["gate3"]
    subject = cfg["subject"]
    tag = str(G3["tag"])
    root = Path(cfg["experiment"]["output_root"])
    g2_root = root / "results" / "exp_nvol" / subject / str(G3["gate2_tag"]) / "gate2"
    g3_root = root / "results" / "exp_nvol" / subject / tag / "gate3"
    out_root = root / "results" / "exp_nvol" / subject / tag / "gate4"
    out_root.mkdir(parents=True, exist_ok=True)

    g2_summary = load_json(g2_root / "summary.json")
    g3_summary = load_json(g3_root / "summary.json")
    split = load_json(repo_path(cfg["split"]["split_file"]))
    va_idx = np.asarray(split["val_idx"], dtype=np.int64)
    man_tr = pd.read_csv(Path(cfg["paths"]["processed_dir"]) / "manifest_train.csv").sort_values("cond_idx").reset_index(drop=True)
    cap_cfg = {**cfg, "captions": {"name": G3["captions_name"]}}
    caps_all = load_captions_checked(cap_cfg, "train", man_tr)
    concepts_va = man_tr["concept_name"].to_numpy()[va_idx].tolist()
    cond_va = man_tr["cond_idx"].to_numpy()[va_idx]
    refs_va = [caps_all[i] for i in va_idx]

    Lcfg = G3["llm"]
    dev = pick_device(Lcfg.get("device", "auto"))
    dtype = torch_dtype(Lcfg["dtype"]) if dev.type == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(Lcfg["name"])
    prompt = build_prompt(tok, G3["prompt"])
    llm = from_pretrained_dtype(AutoModelForCausalLM, Lcfg["name"], dtype).to(dev)
    llm.requires_grad_(False)
    llm.eval()
    lm = CaptionLM(llm, tok, prompt, dev)

    ck = torch.load(Path(g3_summary["adapters"]["dual"]["checkpoint"]), map_location=dev, weights_only=False)
    adapter = adapter_from_checkpoint(ck).to(dev).eval()

    flow_key = str(G3.get("bridge_vector_key", "flow_m4"))
    npz_mid = np.load(g2_summary["pairs"]["early_to_mid"]["val_mapped_npz"])
    npz_high = np.load(g2_summary["pairs"]["late_to_high"]["val_mapped_npz"])
    k_m = flow_key if flow_key in npz_mid else "flow_1"
    k_h = flow_key if flow_key in npz_high else "flow_1"
    z_mid = F.normalize(torch.from_numpy(npz_mid[k_m]).float(), dim=-1).to(dev)
    z_high = F.normalize(torch.from_numpy(npz_high[k_h]).float(), dim=-1).to(dev)
    mean_mid = torch.from_numpy(npz_mid["pic_mean"]).float().to(dev)
    mean_high = torch.from_numpy(npz_high["pic_mean"]).float().to(dev)

    caps_by_mode = run_causal_token_masking(
        adapter, lm, z_mid, z_high, mean_mid, mean_high,
        max_new_tokens=int(G3.get("max_new_tokens", 24)),
        batch_size=int(G3["train"]["eval_batch_size"]),
    )

    df = pd.DataFrame({
        "cond_idx": cond_va,
        "concept": concepts_va,
        "reference": refs_va,
        "gen_full": caps_by_mode["full"],
        "gen_mask_early_mid": caps_by_mode["mask_early_mid"],
        "gen_mask_late_high": caps_by_mode["mask_late_high"],
    })
    stats = {}
    for mode, col in (("full", "gen_full"), ("mask_early_mid", "gen_mask_early_mid"), ("mask_late_high", "gen_mask_late_high")):
        hits = [mentions_concept(g, c) for g, c in zip(df[col], concepts_va)]
        f1s = [unigram_f1(g, r) for g, r in zip(df[col], refs_va)]
        stats[mode] = {
            "object_named": int(sum(hits)),
            "object_rate": float(np.mean(hits)),
            "unigram_f1": float(np.mean(f1s)),
            "n_distinct": int(df[col].nunique()),
        }
    df.to_csv(out_root / "causal_captions.csv", index=False)

    probe_summary = None
    if args.probe_json and Path(args.probe_json).exists():
        pdata = json.loads(Path(args.probe_json).read_text())
        by_cond = {int(r["cond_idx"]): r for _, r in df.iterrows()}
        bucket = {m: {"attr_hit": 0, "attr_tot": 0, "sem_hit": 0, "sem_tot": 0} for m in stats}
        for s in pdata.get("samples", []):
            row = by_cond.get(int(s["cond_idx"]))
            if row is None:
                continue
            for item in s.get("items", []):
                if item.get("guessable", False):
                    continue
                tp = str(item.get("type", "")).lower()
                correct_phrase = str(item.get("correct", ""))
                is_attr = tp in ATTRIBUTE_TYPES
                for mode, col in (("full", "gen_full"), ("mask_early_mid", "gen_mask_early_mid"), ("mask_late_high", "gen_mask_late_high")):
                    hit = int(_phrase_hit(str(row[col]), correct_phrase))
                    if is_attr:
                        bucket[mode]["attr_hit"] += hit
                        bucket[mode]["attr_tot"] += 1
                    else:
                        bucket[mode]["sem_hit"] += hit
                        bucket[mode]["sem_tot"] += 1
        probe_summary = bucket

    lines = [
        f"# Gate 4 — Causal Token Masking & Double Dissociation (`{tag}`, `{subject}`)",
        "",
        "| Intervention | Object Named | Object Rate | Unigram F1 | Distinct Captions |",
        "|---|---:|---:|---:|---:|",
    ]
    for mode, st in stats.items():
        lines.append(
            f"| `{mode}` | {st['object_named']} / {len(va_idx)} | {100*st['object_rate']:.1f}% | "
            f"{st['unigram_f1']:.3f} | {st['n_distinct']} |"
        )
    if probe_summary:
        lines += ["", "## Probe Phrase-Match Breakdown (non-guessable items)", ""]
        for mode, b in probe_summary.items():
            ar = f"{b['attr_hit']}/{b['attr_tot']}" if b["attr_tot"] else "0/0"
            sr = f"{b['sem_hit']}/{b['sem_tot']}" if b["sem_tot"] else "0/0"
            lines.append(f"- `{mode}`: visual attributes `{ar}`, semantic/relations `{sr}`")
    (out_root / "gate4_report.md").write_text("\n".join(lines) + "\n")
    save_json({"tag": tag, "subject": subject, "stats": stats, "probe_summary": probe_summary, "finished": now_str()},
              out_root / "summary.json")
    print(f"[Gate4] done -> {out_root / 'gate4_report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
