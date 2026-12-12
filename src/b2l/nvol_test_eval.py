"""Independent 200-condition test-split evaluation for `feat/temporal-nvol-flow` (Gates 1-4 + Thought2Text suite).

Evaluates the finalized model (`nvol_v3_method4` reusing `nvol_v2_soft_nvol` Gate 1 & Gate 2 checkpoints)
ONCE on the 200 held-out test conditions (80-trial averaged EEG):
  1. Gate 1 test retrieval (200-way Raw + CSLS Top-1/3/5/10, MRR, Hubness Gini, 95% bootstrap CI, cyclic shift).
  2. Gate 2 test manifold bridge (Flow Matching Heun ODE, MapHead rescaled, Recentered, Two-Stage VisualNVOLBridge).
  3. Gate 3 test caption generation + NLL across all controlled groups + Gate 4 test causal masking (4 modes).
  4. Full Thought2Text Stage 8 evaluation suite (BLEU-1/4, ROUGE-1/2/L, METEOR, BERTScore, Phi-4 Fluency/Adequacy,
     CLIPScore = 2.5*max(cos, 0), Cap2Img Top-1/Top-5/CSLS/MRR, Object Named, Unigram F1) + paired bootstrap 95% CIs.

All parts (`generate`, `metrics`, `clipscore`, `judge`, `report`) write standalone intermediate files so individual
parts can be re-run without repeating generation or judging.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .caption_utils import caption_stats, concept_derangement, mentions_concept, unigram_f1
from .config import dump_config, load_config
from .data.captions import load_captions_checked
from .dual_caption import score_captions_clip_from_embeddings, eval_soft_loss, generate_from_soft
from .evaluate_captions import HEAD, ORDER, part_judge, part_metrics
from .gate4_analysis import analyze_gate4_captions
from .hf_utils import from_pretrained_dtype, pick_device, torch_dtype
from .losses import csls_similarity, embedding_stats, hubness_gini, retrieval_metrics_from_sim
from .models import ConditionalFlowPrior, EEGAligner, MapHead, VisualNVOLBridge, adapter_from_checkpoint
from .retrieval_stats import bootstrap_ci, null_summary, permutation_null, rank_matrix, shift_curve
from .temporal_nvol import load_named_features
from .text_eval import (
    JUDGE_METRICS,
    TEXT_METRICS,
    T2T_SOURCE,
    clean_caption_t2t,
    fmt_metric,
    package_versions,
    paired_difference,
    summarise,
)
from .train_adapter import CaptionLM, build_prompt, tokenize_captions
from .utils import get_logger, git_info, load_json, now_str, save_json, sha256_file


# ----------------------------------------------------------------------------------------------------------
# Model reconstruction helpers (exact match to Gate 1/2 checkpoint schemas)
# ----------------------------------------------------------------------------------------------------------
def load_gate1_encoder(ckpt_path: Path, dev: torch.device) -> tuple[EEGAligner, dict]:
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    model = EEGAligner.from_config(ck["model_config"]).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck


def prepare_test_eeg_for_cell(eeg_test: np.ndarray, ck: dict, dev: torch.device) -> torch.Tensor:
    """Apply exact training norm_stats (channel_zscore) and time_slice stored in a Gate 1 checkpoint."""
    x = np.asarray(eeg_test, dtype=np.float32).copy()
    ns = ck.get("norm_stats")
    if ns is not None:
        mean = np.asarray(ns["mean"], dtype=np.float32)
        std = np.asarray(ns["std"], dtype=np.float32)
        x = (x - mean[None, None, :, None]) / std[None, None, :, None]
    t0, t1 = int(ck["time_slice"][0]), int(ck["time_slice"][1])
    return torch.from_numpy(np.ascontiguousarray(x[:, :, :, t0:t1])).to(dev)


def load_gate2_pair_bridge(ckpt_path: Path, dev: torch.device) -> tuple[ConditionalFlowPrior, MapHead, torch.Tensor, float, dict]:
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    fc = ck["flow_config"]
    flow = ConditionalFlowPrior(
        target_dim=int(fc["target_dim"]),
        cond_dim=int(fc["cond_dim"]),
        hidden_dim=int(fc["hidden_dim"]),
        depth=int(fc["depth"]),
        dropout=float(fc.get("dropout", 0.1)),
    ).to(dev)
    flow.load_state_dict(ck["flow"])
    flow.eval()

    mh_sd = ck["map_head"]
    hidden_m = int(mh_sd["net.0.weight"].shape[0])
    map_head = MapHead(int(fc["cond_dim"]), int(fc["target_dim"]), hidden=hidden_m, dropout=0.0).to(dev)
    map_head.load_state_dict(mh_sd)
    map_head.eval()

    pic_mean = ck["pic_mean"].float().to(dev).reshape(1, -1)
    pic_radius = float(ck["pic_radius"])
    return flow, map_head, pic_mean, pic_radius, ck


def load_visual_nvol_bridge(ckpt_path: Path, dev: torch.device) -> tuple[VisualNVOLBridge, dict]:
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    bc = ck["bridge_config"]
    bridge = VisualNVOLBridge(
        in_dims=bc["in_dims"],
        out_dim=int(bc["out_dim"]),
        hidden_dim=int(bc["hidden_dim"]),
        depth=int(bc["depth"]),
        dropout=float(bc.get("dropout", 0.2)),
    ).to(dev)
    bridge.load_state_dict(ck["bridge"])
    bridge.eval()
    return bridge, ck


@torch.no_grad()
def _eval_retrieval_200(z: torch.Tensor, y_true: torch.Tensor, csls_k: int = 10, seed: int = 2023) -> dict:
    z_u = F.normalize(z, dim=-1)
    y_u = F.normalize(y_true, dim=-1)
    sim = z_u @ y_u.t()
    sim_csls = csls_similarity(sim, k=csls_k)
    raw_m = retrieval_metrics_from_sim(sim, ks=(1, 3, 5, 10))
    csls_m = retrieval_metrics_from_sim(sim_csls, ks=(1, 3, 5, 10))
    ranks_raw = ((sim > sim.diag().unsqueeze(1)).sum(dim=1) + 1).cpu().numpy()
    ranks_csls = ((sim_csls > sim_csls.diag().unsqueeze(1)).sum(dim=1) + 1).cpu().numpy()
    st = embedding_stats(z_u)
    return {
        "cos_to_true": float(sim.diag().mean().item()),
        "pair_cos": st["pair_cos"],
        "emb_mean_norm": st["emb_mean_norm"],
        "top1": raw_m["top1"],
        "top3": raw_m["top3"],
        "top5": raw_m["top5"],
        "top10": raw_m["top10"],
        "mrr": raw_m["mrr"],
        "median_rank": raw_m["median_rank"],
        "csls_top1": csls_m["top1"],
        "csls_top5": csls_m["top5"],
        "csls_mrr": csls_m["mrr"],
        "hubness_gini": hubness_gini(sim, k=5),
        "csls_hubness_gini": hubness_gini(sim_csls, k=5),
        "ci95_top1": bootstrap_ci((ranks_raw <= 1).astype(float), n_boot=5000, seed=seed),
        "ci95_top5": bootstrap_ci((ranks_raw <= 5).astype(float), n_boot=5000, seed=seed),
        "ci95_mrr": bootstrap_ci(1.0 / ranks_raw.astype(float), n_boot=5000, seed=seed),
        "ci95_csls_top1": bootstrap_ci((ranks_csls <= 1).astype(float), n_boot=5000, seed=seed),
        "ci95_csls_top5": bootstrap_ci((ranks_csls <= 5).astype(float), n_boot=5000, seed=seed),
        "_sim": sim.cpu().numpy().astype(np.float32),
        "_ranks_raw": ranks_raw.astype(np.int32),
    }


# ----------------------------------------------------------------------------------------------------------
# Part 1 + 2: Gate 1/2 Test Retrieval & Bridging + Gate 3/4 Test Generation
# ----------------------------------------------------------------------------------------------------------
@torch.no_grad()
def part_generate_test(
    cfg: dict,
    out_dir: Path,
    dev: torch.device,
    log,
) -> dict:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    G3 = cfg["gate3"]
    subject = cfg["subject"]
    tag = str(G3["tag"])
    g2_tag = str(G3["gate2_tag"])
    seed = int(cfg["experiment"]["seed"])
    root = Path(cfg["experiment"]["output_root"])

    g2_root = root / "results" / "exp_nvol" / subject / g2_tag / "gate2"
    g3_root = root / "results" / "exp_nvol" / subject / tag / "gate3"
    g2_summary = load_json(g2_root / "summary.json")
    g3_summary = load_json(g3_root / "summary.json")
    g1_tag = str(g2_summary["gate1_tag"])
    g1_root = root / "results" / "exp_nvol" / subject / g1_tag / "gate1"
    g1_summary = load_json(g1_root / "summary.json")
    g2_cfg = load_config(g2_root / "config.yaml") if (g2_root / "config.yaml").exists() else {}
    Fcfg = (g2_cfg.get("gate2") or {}).get("flow") or {}
    n_steps = int(Fcfg.get("sample_steps", 12))
    n_samples = int(Fcfg.get("n_samples", 4))
    sample_method = str(Fcfg.get("sample_method", "heun"))
    csls_k = int((g2_cfg.get("gate2") or {}).get("csls_k", 10))

    # Load test manifest, averaged 80-rep EEG, test reference captions, and test CLIP multi-layer features
    proc = Path(cfg["paths"]["processed_dir"])
    man_te = pd.read_csv(proc / "manifest_test.csv").sort_values("cond_idx").reset_index(drop=True)
    eeg_test = np.asarray(np.load(proc / "eeg_test_avg.npy"), dtype=np.float32)  # (200, 1, 63, 250)
    if len(eeg_test) != len(man_te):
        raise ValueError(f"eeg_test_avg rows {len(eeg_test)} != manifest_test {len(man_te)}")

    cap_cfg = {**cfg, "captions": {"name": G3["captions_name"]}}
    refs_te = load_captions_checked(cap_cfg, "test", man_te)
    concepts_te = man_te["concept_name"].astype(str).tolist()
    cond_te = man_te["cond_idx"].to_numpy()

    mid_target = g2_summary["mid_target"]
    high_target = g2_summary["high_target"]
    high_nvol_target = g2_summary.get("high_nvol_target", high_target)
    final_target = g2_summary["final_target"]
    use_two_stage = bool(g2_summary.get("use_two_stage_nvol_bridge", False))

    targets_map = g1_summary["targets"]
    y_test: dict[str, torch.Tensor] = {}
    for tname in dict.fromkeys([mid_target, high_nvol_target, high_target, final_target]):
        arr = load_named_features(cfg, targets_map[tname], man_te, part="test")
        y_test[tname] = F.normalize(torch.from_numpy(np.ascontiguousarray(arr)).float(), dim=-1).to(dev)

    # ---- Step A: Gate 1 test encoding & 200-way retrieval ----
    g1_cells_by_key = {f"{c['window']}__{c['target']}": c for c in g1_summary["cells"]}
    needed_pairs = [
        ("early_to_mid", "early", mid_target),
        ("late_to_mid_swap", "late", mid_target),
        ("full_to_mid", "full", mid_target),
    ]
    if use_two_stage:
        needed_pairs += [
            ("late_to_high_nvol", "late", high_nvol_target),
            ("early_to_high_nvol_swap", "early", high_nvol_target),
            ("full_to_high_nvol", "full", high_nvol_target),
            ("full_to_final", "full", final_target),
        ]
    else:
        needed_pairs += [
            ("late_to_high", "late", high_target),
            ("early_to_high_swap", "early", high_target),
            ("full_to_high", "full", high_target),
        ]

    z_test_by_cell: dict[str, torch.Tensor] = {}
    z_train_mean_by_cell: dict[str, torch.Tensor] = {}
    retrieval_rows: list[dict] = []
    controls_by_cell: dict[str, dict] = {}

    for _, win, tgt in needed_pairs:
        key = f"{win}__{tgt}"
        if key in z_test_by_cell or key not in g1_cells_by_key:
            continue
        cell = g1_cells_by_key[key]
        model, ck = load_gate1_encoder(Path(cell["checkpoint_best"]), dev)
        x_te = prepare_test_eeg_for_cell(eeg_test, ck, dev)
        z_te = model.embed(x_te)
        z_test_by_cell[key] = z_te

        # Retrieve training EEG embedding mean for exact Step-0 recentering
        pred_npz = Path(cell["predictions_npz"])
        if pred_npz.exists():
            z_tr = torch.from_numpy(np.load(pred_npz)["z_eeg_train"]).float().to(dev)
            z_train_mean_by_cell[key] = F.normalize(z_tr, dim=-1).mean(dim=0, keepdim=True)
        else:
            z_train_mean_by_cell[key] = z_te.mean(dim=0, keepdim=True)

        rm = _eval_retrieval_200(z_te, y_test[tgt], csls_k=csls_k, seed=seed)
        sim_np = rm.pop("_sim")
        rm.pop("_ranks_raw")
        R_np = rank_matrix(sim_np)
        pnull = permutation_null(R_np, ks=(1, 5), n_perm=5000, seed=seed)
        shuf_top1 = null_summary(pnull["top1"], rm["top1"])
        sc = shift_curve(R_np, k=1)
        best_other = float(sc[1:].max()) if len(sc) > 1 else 0.0
        controls_by_cell[key] = {
            "shuffled_top1_p": float(shuf_top1["p_value"]),
            "cyclic_strict_max": bool(sc[0] > best_other),
            "cyclic_best_other_top1": best_other,
        }
        retrieval_rows.append({"stage": "gate1_raw", "pair": key, "method": "raw", **{k: v for k, v in rm.items() if not k.startswith("ci95_")}})
        log.info(
            f"[Test/Gate1] {key:18s} | Top1={100*rm['top1']:5.2f}% Top5={100*rm['top5']:5.2f}% "
            f"CSLS5={100*rm['csls_top5']:5.2f}% MRR={rm['mrr']:.4f} cos={rm['cos_to_true']:.3f}"
        )
        del model

    # ---- Step B: Gate 2 manifold bridging on test EEG ----
    mapped_test: dict[str, dict[str, torch.Tensor]] = {}
    unc_test: dict[str, np.ndarray] = {}
    for pair_name, win, tgt in needed_pairs:
        pinfo = g2_summary["pairs"].get(pair_name)
        cell_key = f"{win}__{tgt}"
        if not pinfo or cell_key not in z_test_by_cell or "checkpoint" not in pinfo:
            continue
        flow, map_head, mu, radius, _ = load_gate2_pair_bridge(Path(pinfo["checkpoint"]), dev)
        z_te = z_test_by_cell[cell_key]
        z_bar = z_train_mean_by_cell[cell_key]
        v_rec = F.normalize(mu + radius * F.normalize(z_te - z_bar, dim=-1), dim=-1)
        r_hat = map_head(z_te)
        v_map_plain = F.normalize(mu + r_hat, dim=-1)
        v_map_res = F.normalize(mu + radius * F.normalize(r_hat, dim=-1), dim=-1)
        v_flow1, _ = flow.sample(z_te, n_steps=n_steps, n_samples=1, method=sample_method, seed=seed)
        v_flowm, unc = flow.sample(z_te, n_steps=n_steps, n_samples=n_samples, method=sample_method, seed=seed)

        mapped_test[pair_name] = {
            "raw": z_te,
            "recentered": v_rec,
            "map_plain": v_map_plain,
            "map_rescaled": v_map_res,
            "flow_1": v_flow1,
            f"flow_m{n_samples}": v_flowm,
        }
        unc_test[pair_name] = unc.detach().cpu().numpy().astype(np.float32)

        for vname in ("recentered", "map_rescaled", f"flow_m{n_samples}"):
            rm = _eval_retrieval_200(mapped_test[pair_name][vname], y_test[tgt], csls_k=csls_k, seed=seed)
            rm.pop("_sim")
            rm.pop("_ranks_raw")
            retrieval_rows.append({"stage": "gate2_bridge", "pair": pair_name, "method": vname, **{k: v for k, v in rm.items() if not k.startswith("ci95_")}})
        del flow, map_head

    # Two-stage VisualNVOLBridge projection onto final_768
    if use_two_stage:
        nvol_br = g2_summary.get("nvol_bridge") or {}
        if "single" in nvol_br:
            br_single, _ = load_visual_nvol_bridge(Path(nvol_br["single"]["checkpoint"]), dev)
            for dst_name, src_name in (
                ("late_to_high", "late_to_high_nvol"),
                ("early_to_high_swap", "early_to_high_nvol_swap"),
                ("full_to_high", "full_to_high_nvol"),
            ):
                if src_name not in mapped_test:
                    continue
                mapped_test[dst_name] = {k: br_single([v]) for k, v in mapped_test[src_name].items()}
                unc_test[dst_name] = unc_test[src_name]
                for vname in ("recentered", "map_rescaled", f"flow_m{n_samples}"):
                    rm = _eval_retrieval_200(mapped_test[dst_name][vname], y_test[high_target], csls_k=csls_k, seed=seed)
                    rm.pop("_sim")
                    rm.pop("_ranks_raw")
                    retrieval_rows.append({"stage": "gate2_nvol_bridge", "pair": dst_name, "method": vname, **{k: v for k, v in rm.items() if not k.startswith("ci95_")}})
            del br_single

        if "dual" in nvol_br and "full_to_mid" in mapped_test and "full_to_high_nvol" in mapped_test:
            br_dual, _ = load_visual_nvol_bridge(Path(nvol_br["dual"]["checkpoint"]), dev)
            common = [k for k in mapped_test["full_to_mid"] if k in mapped_test["full_to_high_nvol"]]
            mapped_test["full_to_final_nvol_dual"] = {
                k: br_dual([mapped_test["full_to_mid"][k], mapped_test["full_to_high_nvol"][k]]) for k in common
            }
            for vname in ("recentered", "map_rescaled", f"flow_m{n_samples}"):
                rm = _eval_retrieval_200(mapped_test["full_to_final_nvol_dual"][vname], y_test[high_target], csls_k=csls_k, seed=seed)
                rm.pop("_sim")
                rm.pop("_ranks_raw")
                retrieval_rows.append({"stage": "gate2_nvol_bridge", "pair": "full_to_final_nvol_dual", "method": vname, **{k: v for k, v in rm.items() if not k.startswith("ci95_")}})
            del br_dual

    # Save test retrieval table & mapped vectors cache (cache stays under $B2L_ROOT, excluded from git)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(retrieval_rows).to_csv(out_dir / "test_retrieval.csv", index=False)
    rlines = [
        f"# Test-Split Retrieval & Manifold Bridge (`{tag}`, `{subject}`, N=200, 80-rep EEG)",
        "",
        "| Stage | Pair | Method | cos(v̂, v) | pair_cos | Top-1 | Top-3 | Top-5 | Top-10 | MRR | CSLS Top-5 | Gini (Raw → CSLS) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in retrieval_rows:
        rlines.append(
            f"| `{r['stage']}` | `{r['pair']}` | `{r['method']}` | {r['cos_to_true']:.3f} | {r['pair_cos']:.3f} | "
            f"{100*r['top1']:.1f}% | {100*r['top3']:.1f}% | {100*r['top5']:.1f}% | {100*r['top10']:.1f}% | "
            f"{r['mrr']:.4f} | {100*r['csls_top5']:.1f}% | {r['hubness_gini']:.3f} → {r['csls_hubness_gini']:.3f} |"
        )
    (out_dir / "test_retrieval.md").write_text("\n".join(rlines) + "\n")

    flat_npz = {f"{p}__{k}": v.detach().cpu().numpy().astype(np.float32) for p, d in mapped_test.items() for k, v in d.items()}
    for p, u in unc_test.items():
        flat_npz[f"{p}__uncertainty"] = u
    np.savez_compressed(out_dir / "test_mapped.npz", **flat_npz)

    # ---- Step C: Gate 3 & Gate 4 test caption generation via frozen Qwen2.5-7B ----
    Lcfg = G3["llm"]
    dtype = torch_dtype(Lcfg["dtype"]) if dev.type == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(Lcfg["name"])
    prompt = build_prompt(tok, G3["prompt"])
    t_load = time.time()
    llm = from_pretrained_dtype(AutoModelForCausalLM, Lcfg["name"], dtype).to(dev)
    llm.requires_grad_(False)
    llm.eval()
    lm = CaptionLM(llm, tok, prompt, dev)
    log.info(f"[Test/Gate3] Loaded frozen {Lcfg['name']} in {time.time() - t_load:.1f}s")

    max_cap_tok = int(G3["prompt"].get("max_caption_tokens", 32))
    cap_te, len_te, _ = tokenize_captions(tok, refs_te, prompt["end_id"], max_cap_tok)
    cap_te, len_te = cap_te.to(dev), len_te.to(dev)

    ad_dual = adapter_from_checkpoint(torch.load(Path(g3_summary["adapters"]["dual"]["checkpoint"]), map_location=dev, weights_only=False)).to(dev).eval()
    ad_sfin = adapter_from_checkpoint(torch.load(Path(g3_summary["adapters"]["single_final"]["checkpoint"]), map_location=dev, weights_only=False)).to(dev).eval()
    ad_smid = adapter_from_checkpoint(torch.load(Path(g3_summary["adapters"]["single_mid"]["checkpoint"]), map_location=dev, weights_only=False)).to(dev).eval()

    flow_key = str(G3.get("bridge_vector_key", f"flow_m{n_samples}"))

    def _get(pair_name: str, key: str | None = None) -> torch.Tensor | None:
        d = mapped_test.get(pair_name)
        if not d:
            return None
        want = key or flow_key
        return d.get(want, d.get("flow_1"))

    perm_te, _ = concept_derangement(concepts_te, seed + 101)
    perm_t = torch.tensor(perm_te, dtype=torch.long, device=dev)

    e_mid, l_high = _get("early_to_mid"), _get("late_to_high")
    e_high_swap, l_mid_swap = _get("early_to_high_swap"), _get("late_to_mid_swap")
    f_mid, f_high = _get("full_to_mid"), _get("full_to_high")
    f_fin = _get("full_to_final")
    if f_fin is None:
        f_fin = f_high
    f_fin_nvol_dual = _get("full_to_final_nvol_dual")

    groups: list[tuple[str, str, torch.Tensor]] = [
        ("G3-0_upper_image", "true CLIP image features (upper bound)", ad_dual(y_test[mid_target], y_test[high_target])),
    ]
    if f_fin is not None:
        groups.append(("G3-1_single_final", "EEG full -> final_768 (single stream)", ad_sfin(f_fin)))
    if use_two_stage and f_high is not None and f_high is not f_fin:
        groups.append(("G3-1_final_via_nvol", "EEG full -> l14 -> VisualNVOLBridge -> final_768", ad_sfin(f_high)))
    if f_fin_nvol_dual is not None:
        groups.append(("G3-1_final_via_nvol_dual", "EEG full -> [l10,l14] -> VisualNVOLBridge -> final_768", ad_sfin(f_fin_nvol_dual)))
    if f_mid is not None:
        groups.append(("G3-2_single_mid", "EEG full -> l10 (single mid stream)", ad_smid(f_mid)))
    if f_mid is not None and f_high is not None:
        groups.append(("G3-3_entangled_dual", "EEG full -> l10 + full -> final_via_nvol (entangled dual)", ad_dual(f_mid, f_high)))
    if e_mid is not None and l_high is not None:
        groups.append(("G3-4_disentangled_dual", "EEG early -> l10 + late -> final_via_nvol (Ours, Flow)", ad_dual(e_mid, l_high)))
    if l_mid_swap is not None and e_high_swap is not None:
        groups.append(("G3-5_swapped_control", "EEG late -> l10 + early -> final_via_nvol (swapped control)", ad_dual(l_mid_swap, e_high_swap)))
    if e_mid is not None and l_high is not None:
        groups.append(("G3-6_shuffled_control", "shuffled EEG -> dual adapter (null control)", ad_dual(e_mid[perm_t], l_high[perm_t])))
    for alt_key in ("recentered", "map_rescaled"):
        a_em, a_lh = _get("early_to_mid", alt_key), _get("late_to_high", alt_key)
        if a_em is not None and a_lh is not None:
            groups.append((f"G3-4_{alt_key}", f"EEG early -> l10 + late -> final_via_nvol ({alt_key})", ad_dual(a_em, a_lh)))

    ebs = int(G3["train"].get("eval_batch_size", 32))
    max_new = int(G3.get("max_new_tokens", 24))
    wide = {"cond_idx": cond_te, "concept": concepts_te, "img_relpath": man_te["img_relpath"].tolist(), "reference": refs_te}
    sys_meta: list[dict] = []
    long_rows: list[dict] = []

    for gname, gdesc, soft in groups:
        res, per_nll = eval_soft_loss(lm, soft, cap_te, len_te, ebs)
        nll_tok = (per_nll / len_te.float()).cpu().numpy()
        gens = generate_from_soft(lm, soft, max_new, ebs)
        wide[f"gen__{gname}"] = gens
        wide[f"nll__{gname}"] = nll_tok
        sys_meta.append({"system": gname, "description": gdesc, "test_nll": res["loss"], "test_tok_acc": res["tok_acc"]})
        for i, (ci, co, rf, gn, nl) in enumerate(zip(cond_te, concepts_te, refs_te, gens, nll_tok)):
            long_rows.append({
                "system": gname,
                "cond_idx": int(ci),
                "concept": co,
                "reference": rf,
                "candidate_raw": gn,
                "candidate": clean_caption_t2t(gn),
                "nll_per_tok": float(nl),
                "object_hit": int(mentions_concept(gn, co)),
                "unigram_f1": float(unigram_f1(gn, rf)),
            })
        obj_n = sum(mentions_concept(g, c) for g, c in zip(gens, concepts_te))
        log.info(f"[Test/Gate3] {gname:26s} | NLL={res['loss']:.4f} | obj={obj_n:3d}/200 | ex={gens[0]!r}")

    # Add Stage-8 style reference anchors
    perm_ref, _ = concept_derangement(concepts_te, seed)
    for gname, gdesc, caps in (
        ("anchor:reference_shuffled", "reference caption of another test picture", [refs_te[int(j)] for j in perm_ref]),
        ("anchor:reference", "the reference caption itself (oracle ceiling)", list(refs_te)),
    ):
        sys_meta.append({"system": gname, "description": gdesc, "test_nll": float("nan"), "test_tok_acc": float("nan")})
        for ci, co, rf, gn in zip(cond_te, concepts_te, refs_te, caps):
            long_rows.append({
                "system": gname,
                "cond_idx": int(ci),
                "concept": co,
                "reference": rf,
                "candidate_raw": gn,
                "candidate": clean_caption_t2t(gn),
                "nll_per_tok": float("nan"),
                "object_hit": int(mentions_concept(gn, co)),
                "unigram_f1": float(unigram_f1(gn, rf)),
            })

    # ---- Step D: Gate 4 Causal Token Masking on 200 Test Conditions ----
    if e_mid is not None and l_high is not None:
        g4_dir = out_dir / "gate4"
        g4_dir.mkdir(parents=True, exist_ok=True)
        # Load training picture means from Gate 2 checkpoints/val_mapped.npz
        mu_mid = torch.from_numpy(np.load(g2_summary["pairs"]["early_to_mid"]["val_mapped_npz"])["pic_mean"]).float().to(dev)
        mu_high = torch.from_numpy(np.load(g2_summary["pairs"]["late_to_high"]["val_mapped_npz"])["pic_mean"]).float().to(dev)
        mu_mid = F.normalize(mu_mid.reshape(1, -1), dim=-1).expand_as(e_mid)
        mu_high = F.normalize(mu_high.reshape(1, -1), dim=-1).expand_as(l_high)

        g4_df = pd.DataFrame({"cond_idx": cond_te, "concept": concepts_te, "reference": refs_te})
        for mode, zm, zh in (
            ("full", e_mid, l_high),
            ("mask_early_mid", mu_mid, l_high),
            ("mask_late_high", e_mid, mu_high),
            ("mask_both_mean", mu_mid, mu_high),
        ):
            soft_m = ad_dual(zm, zh)
            _, per_nll_m = eval_soft_loss(lm, soft_m, cap_te, len_te, ebs)
            g4_df[f"gen_{mode}"] = generate_from_soft(lm, soft_m, max_new, ebs)
            g4_df[f"nll_{mode}"] = (per_nll_m / len_te.float()).cpu().numpy()
        g4_df.to_csv(g4_dir / "causal_captions.csv", index=False)
        log.info(f"[Test/Gate4] Generated 4 causal masking modes (N=200) -> {g4_dir / 'causal_captions.csv'}")

    pd.DataFrame(wide).to_csv(out_dir / "test_captions.csv", index=False)
    pd.DataFrame(long_rows).to_csv(out_dir / "base_captions.csv", index=False)

    # Free Qwen2.5-7B before downstream CLIP/Phi-4 evaluation
    del llm, lm, ad_dual, ad_sfin, ad_smid
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    gen_meta = {
        "tag": tag,
        "gate2_tag": g2_tag,
        "gate1_tag": g1_tag,
        "subject": subject,
        "n_test": len(man_te),
        "captions_name": G3["captions_name"],
        "flow_sample_steps": n_steps,
        "flow_n_samples": n_samples,
        "systems": sys_meta,
        "gate1_controls": controls_by_cell,
        "git": git_info(),
        "generated_at": now_str(),
    }
    save_json(gen_meta, out_dir / "generation_meta.json")
    return gen_meta


# ----------------------------------------------------------------------------------------------------------
# Part 3: CLIPScore (2.5 * max(cos, 0)) + Cap2Img Top-1/Top-5/CSLS/MRR
# ----------------------------------------------------------------------------------------------------------
@torch.no_grad()
def part_clip_and_cap2img(
    base: pd.DataFrame,
    cfg: dict,
    man_te: pd.DataFrame,
    model_name: str,
    device: str,
    log,
    clip_weight: float = 2.5,
    csls_k: int = 10,
) -> tuple[pd.DataFrame, dict, dict]:
    from transformers import CLIPModel, CLIPTokenizer

    img_arr = load_named_features(cfg, "clip_vitl14", man_te, part="test").astype(np.float32)
    img_t = F.normalize(torch.from_numpy(np.ascontiguousarray(img_arr)), dim=-1)
    row_map = {int(c): i for i, c in enumerate(man_te["cond_idx"])}

    clip_model = CLIPModel.from_pretrained(model_name).to(device).eval()
    tk = CLIPTokenizer.from_pretrained(model_name)
    texts = sorted(set(base["candidate_raw"].astype(str)))
    emb_map: dict[str, torch.Tensor] = {}
    bs = 128
    for s in range(0, len(texts), bs):
        batch = [t if t.strip() else "An image." for t in texts[s : s + bs]]
        enc = tk(batch, padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
        pooled = clip_model.text_model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).pooler_output
        f = F.normalize(clip_model.text_projection(pooled).float(), dim=-1).cpu()
        for t_raw, vec in zip(texts[s : s + bs], f):
            emb_map[t_raw] = vec
    del clip_model
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()

    out_rows = []
    cap2img_by_sys: dict[str, dict] = {}
    for sys_name, grp in base.groupby("system", sort=False):
        g = grp.sort_values("cond_idx").reset_index(drop=True)
        t_embs = torch.stack([emb_map[t] for t in g["candidate_raw"].astype(str)], dim=0)
        # Reorder img_t to match g['cond_idx'] (already sorted 0..199)
        img_ord = img_t[[row_map[int(c)] for c in g["cond_idx"]]]
        sm, per = score_captions_clip_from_embeddings(t_embs, img_ord, csls_k=csls_k)
        cap2img_by_sys[str(sys_name)] = sm
        cos = per["clip_cos"]
        cscore = clip_weight * np.clip(cos, 0.0, None)
        for ci, cc, cs, t5, rr in zip(g["cond_idx"], cos, cscore, per["cap2img_top5_hit"], per["cap2img_rr"]):
            out_rows.append({
                "system": sys_name,
                "cond_idx": int(ci),
                "clip_cos": float(cc),
                "clipscore": float(cs),
                "cap2img_top5_hit": float(t5),
                "cap2img_rr": float(rr),
            })
    log.info(f"[Test/CLIP] Computed CLIPScore & Cap2Img for {len(out_rows)} captions ({len(texts)} distinct)")
    return pd.DataFrame(out_rows), cap2img_by_sys, {"model": model_name, "weight": clip_weight, "csls_k": csls_k}


# ----------------------------------------------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------------------------------------------
def run_nvol_test_eval(
    cfg: dict,
    eval8_cfg: dict,
    parts: list[str] | None = None,
    force: bool = False,
) -> int:
    G3 = cfg["gate3"]
    E = eval8_cfg["eval8"]
    subject = cfg["subject"]
    tag = str(G3["tag"])
    seed = int(E.get("seed", cfg["experiment"]["seed"]))
    n_boot = int(E.get("n_boot", 10000))
    root = Path(cfg["experiment"]["output_root"])

    ledger_dir = root / "results" / "exp_nvol" / subject
    ledger_path = ledger_dir / "test_evaluations.jsonl"
    out_dir = ledger_dir / tag / "test_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    log = get_logger(f"nvol_test.{tag}", out_dir / "evaluate.log")

    parts = list(parts or ["generate", "metrics", "clipscore", "judge", "report"])
    if "generate" in parts and not force and ledger_path.exists():
        prev = [json.loads(line) for line in ledger_path.read_text().splitlines() if line.strip()]
        if any(r.get("tag") == tag and "generate" in (r.get("parts") or []) for r in prev):
            log.info(f"Test evaluation for tag `{tag}` already logged in {ledger_path}. Pass --force to rerun.")
            return 3

    dev = pick_device(G3["llm"].get("device", "auto"))
    man_te = pd.read_csv(Path(cfg["paths"]["processed_dir"]) / "manifest_test.csv").sort_values("cond_idx").reset_index(drop=True)

    parts_info = load_json(out_dir / "parts_info.json") if (out_dir / "parts_info.json").exists() else {}

    if "generate" in parts:
        gen_meta = part_generate_test(cfg, out_dir, dev, log)
        parts_info["generate"] = gen_meta
        save_json(parts_info, out_dir / "parts_info.json")

    base = pd.read_csv(out_dir / "base_captions.csv", keep_default_na=False)
    base["cond_idx"] = pd.to_numeric(base["cond_idx"]).astype(int)
    gen_meta = load_json(out_dir / "generation_meta.json")

    if "metrics" in parts:
        df_m, info_m = part_metrics(base, E, str(dev), log)
        df_m.to_csv(out_dir / "text_metrics.csv", index=False)
        parts_info["metrics"] = info_m
        save_json(parts_info, out_dir / "parts_info.json")

    if "clipscore" in parts:
        clip_model_name = str(E["clipscore"]["model_name"])
        df_c, cap2img_by_sys, info_c = part_clip_and_cap2img(
            base, cfg, man_te, clip_model_name, str(dev), log,
            clip_weight=float(E["clipscore"].get("weight", 2.5)),
        )
        df_c.to_csv(out_dir / "clipscore.csv", index=False)
        parts_info["clipscore"] = {**info_c, "cap2img_by_system": cap2img_by_sys}
        save_json(parts_info, out_dir / "parts_info.json")

        # Also run extended Gate 4 stats on test Gate 4 with CLIP features
        g4_csv = out_dir / "gate4" / "causal_captions.csv"
        if g4_csv.exists():
            img_feats_te = load_named_features(cfg, "clip_vitl14", man_te, part="test")
            analyze_gate4_captions(
                causal_csv=g4_csv,
                out_dir=out_dir / "gate4",
                tag=tag,
                subject=subject,
                split_label="test_200",
                image_features=img_feats_te,
                clip_model_name=clip_model_name,
                n_boot=n_boot,
                seed=seed,
            )

    if "judge" in parts:
        df_j, info_j = part_judge(base, E, log)
        df_j.to_csv(out_dir / "judge.csv", index=False)
        parts_info["judge"] = info_j
        save_json(parts_info, out_dir / "parts_info.json")

    if "report" in parts:
        per = base.copy()
        for fname in ("text_metrics.csv", "clipscore.csv", "judge.csv"):
            p = out_dir / fname
            if p.exists():
                sub = pd.read_csv(p, keep_default_na=False)
                sub["cond_idx"] = pd.to_numeric(sub["cond_idx"]).astype(int)
                per = per.merge(sub, on=["system", "cond_idx"], how="left")
        num_cols = (
            "nll_per_tok", "object_hit", "unigram_f1",
            "bleu1", "bleu4", "rouge1", "rouge2", "rougeL", "meteor", "bertscore_f1",
            "fluency", "adequacy", "clip_cos", "clipscore", "cap2img_top5_hit", "cap2img_rr",
        )
        for col in num_cols:
            if col in per.columns:
                per[col] = pd.to_numeric(per[col], errors="coerce")
        per.to_csv(out_dir / "per_caption.csv", index=False)

        all_m = [m for m in ORDER + ["cap2img_top5_hit", "nll_per_tok", "unigram_f1"] if m in per.columns]
        sm = summarise(per, all_m)
        cap2img_sys = (parts_info.get("clipscore") or {}).get("cap2img_by_system") or {}

        # Metrics table
        t2t_cols = [m for m in ORDER if m in per.columns]
        head_ext = {**HEAD, "cap2img_top5_hit": "Cap2Img@5", "nll_per_tok": "Test NLL ↓"}
        cols = t2t_cols + [c for c in ("cap2img_top5_hit", "nll_per_tok") if c in per.columns]
        tbl = [
            "| System | " + " | ".join(head_ext[m] for m in cols) + " | Obj Named | Distinct |",
            "|---|" + "---:|" * (len(cols) + 2),
        ]
        sys_order = [s["system"] for s in gen_meta["systems"] if s["system"] in sm]
        for sname in sys_order:
            g = per[per["system"] == sname]
            cells = []
            for m in cols:
                v = sm[sname].get(m, {}).get("mean", float("nan"))
                if m == "cap2img_top5_hit":
                    csls5 = cap2img_sys.get(sname, {}).get("cap2img_csls_top5", float("nan"))
                    cells.append(f"{100*v:.1f}% ({100*csls5:.1f}%)" if np.isfinite(csls5) else (f"{100*v:.1f}%" if np.isfinite(v) else "–"))
                elif m == "nll_per_tok":
                    cells.append(f"{v:.3f}" if np.isfinite(v) else "–")
                else:
                    cells.append(fmt_metric(m, v))
            obj_n = int(g["object_hit"].sum())
            ndist = int(g["candidate_raw"].nunique())
            tbl.append(f"| `{sname}` | " + " | ".join(cells) + f" | {obj_n} / {len(g)} | {ndist} |")
        metrics_md = "\n".join(tbl)
        (out_dir / "metrics_table.md").write_text(f"# Test-Split Thought2Text Evaluation (`{tag}`, `{subject}`, N=200)\n\n{metrics_md}\n")

        # Paired bootstrap comparisons
        n = int(per["cond_idx"].nunique())
        idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
        wide_sys = {s: per[per["system"] == s].sort_values("cond_idx").reset_index(drop=True) for s in sys_order}
        pair_list = [
            ("G3-4_disentangled_dual", "G3-6_shuffled_control"),
            ("G3-4_disentangled_dual", "G3-1_single_final"),
            ("G3-4_disentangled_dual", "G3-1_final_via_nvol_dual"),
            ("G3-4_disentangled_dual", "G3-3_entangled_dual"),
            ("G3-4_disentangled_dual", "G3-5_swapped_control"),
            ("G3-4_recentered", "G3-6_shuffled_control"),
            ("G3-4_disentangled_dual", "G3-4_recentered"),
            ("G3-1_final_via_nvol_dual", "G3-1_single_final"),
            ("G3-0_upper_image", "G3-4_disentangled_dual"),
        ]
        pair_cols = [m for m in ("rouge1", "bleu4", "meteor", "bertscore_f1", "adequacy", "clipscore", "cap2img_top5_hit", "nll_per_tok") if m in per.columns]
        pstats: dict[str, dict] = {}
        plines = [
            "| Comparison (same 200 test conditions) | " + " | ".join(head_ext[m] for m in pair_cols) + " |",
            "|---|" + "---|" * len(pair_cols),
        ]
        for a, b in pair_list:
            if a not in wide_sys or b not in wide_sys:
                continue
            key = f"{a} − {b}"
            pstats[key] = {m: paired_difference(wide_sys[a][m], wide_sys[b][m], idx) for m in pair_cols}
            cells = []
            for m in pair_cols:
                d = pstats[key][m]
                mult = 100.0 if m in ("rouge1", "bleu4", "meteor", "cap2img_top5_hit") else 1.0
                prec = 1 if mult == 100.0 else (3 if m in ("bertscore_f1", "nll_per_tok") else 2)
                star = "" if (not np.isfinite(d["value"]) or d["ci95"][0] <= 0 <= d["ci95"][1]) else " \\*"
                cells.append(f"{mult*d['value']:+.{prec}f} [{mult*d['ci95'][0]:+.{prec}f}, {mult*d['ci95'][1]:+.{prec}f}]{star}" if np.isfinite(d["value"]) else "–")
            plines.append(f"| `{key}` | " + " | ".join(cells) + " |")
        paired_md = "\n".join(plines)
        save_json(pstats, out_dir / "paired_stats.json")
        (out_dir / "paired_stats.md").write_text(f"# Test-Split Paired Bootstrap Differences (`{tag}`, `{subject}`, N=200)\n\n{paired_md}\n")

        # Combined final report
        ret_md = (out_dir / "test_retrieval.md").read_text() if (out_dir / "test_retrieval.md").exists() else ""
        g4_ext = (out_dir / "gate4" / "gate4_extended_report.md").read_text() if (out_dir / "gate4" / "gate4_extended_report.md").exists() else ""
        final_md = "\n".join([
            f"# Independent Test-Split Final Report — `{tag}` (`{subject}`, N=200 unseen concepts, 80-rep EEG)",
            "",
            f"Evaluated once with frozen Gate 1 (`{gen_meta['gate1_tag']}`), Gate 2 (`{gen_meta['gate2_tag']}`), "
            f"and Gate 3 (`{tag}`) checkpoints. Reference captions: `{gen_meta['captions_name']}`. "
            f"Thought2Text metrics follow {T2T_SOURCE}; BLEU/ROUGE/METEOR shown ×100; CLIPScore = 2.5 × max(cos, 0).",
            "",
            "## 1. Caption Quality (Thought2Text Suite + CLIPScore + Cap2Img)",
            "",
            metrics_md,
            "",
            "## 2. Paired Bootstrap Differences (95% CI, `*` = excludes 0)",
            "",
            paired_md,
            "",
            "## 3. 200-Way Retrieval & Manifold Bridge",
            "",
            ret_md,
            "",
            g4_ext,
        ])
        (out_dir / "final_report.md").write_text(final_md + "\n")

        summary = {
            "tag": tag,
            "subject": subject,
            "n_test": n,
            "generation": gen_meta,
            "summary": sm,
            "cap2img": cap2img_sys,
            "paired_bootstrap": pstats,
            "packages": package_versions(),
            "parts_info": parts_info,
            "git": git_info(),
            "finished": now_str(),
        }
        save_json(summary, out_dir / "summary.json")

        # Append to test evaluation ledger
        ledger_entry = {
            "time": now_str(),
            "tag": tag,
            "subject": subject,
            "parts": parts,
            "git": git_info(),
            "captions_sha256": sha256_file(out_dir / "test_captions.csv") if (out_dir / "test_captions.csv").exists() else None,
        }
        with open(ledger_path, "a") as f:
            f.write(json.dumps(ledger_entry) + "\n")
        log.info(f"[Test/Report] Done -> {out_dir / 'final_report.md'}")

    return 0
