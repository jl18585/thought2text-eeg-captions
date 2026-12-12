"""Export qualitative stimulus images and a single-sample full-pipeline trace for `notebooks/trace_one_eeg_to_caption.ipynb`.

Produces two compact, git-friendly asset bundles under
`$B2L_ROOT/results/exp_nvol/<subject>/<tag>/report_assets/`:
  1. `qual_images/` + `qual_manifest.json`:
     Resized JPEGs (max 384px) for 6 auto-selected test samples (2 success, 2 partial, 2 failure)
     plus notable concept-val samples, paired with reference / image-upper / EEG captions and scores.
  2. `trace/` (`trace_sample.npz`, `trace_sample.json`, `trace_image.jpg`, `stage1_audit.json`):
     Complete instrumented forward pass for ONE fixed real sample from raw single-trial EEG waveform
     through Gate 1 SoftTemporalGate + TSConv + Projector, Gate 2 12-step Heun Rectified Flow ODE +
     VisualNVOLBridge, Gate 3 DualStreamAdapter (8 Mid + 8 High tokens), to step-by-step Qwen2.5-7B
     autoregressive greedy decoding (with Top-5 token probabilities & entropy at every step).
"""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from .caption_utils import concept_derangement, mentions_concept, postprocess_caption
from .config import load_config, repo_path
from .data.captions import load_captions_checked
from .data.things_eeg2 import find_partition_dir, load_eeg_dict
from .hf_utils import from_pretrained_dtype, pick_device, torch_dtype
from .losses import csls_similarity
from .models import EEGAligner, adapter_from_checkpoint
from .nvol_test_eval import (
    load_gate1_encoder,
    load_gate2_pair_bridge,
    load_visual_nvol_bridge,
    prepare_test_eeg_for_cell,
)
from .temporal_nvol import load_named_features
from .train_adapter import CaptionLM, build_prompt
from .utils import get_logger, git_info, load_json, now_str, save_json

DEFAULT_VAL_QUAL_CONDS = [15322, 15329, 10897, 11041, 7036, 13867, 14853, 927]


def _save_resized_jpeg(src: Path, dst: Path, max_side: int = 384, quality: int = 88) -> tuple[int, int]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        im = im.convert("RGB")
        w, h = im.size
        scale = min(1.0, float(max_side) / max(w, h))
        if scale < 1.0:
            im = im.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.LANCZOS)
        im.save(dst, format="JPEG", quality=quality, optimize=True)
        return im.size


def _resolve_img_path(images_root: Path, img_relpath: str, pdirs: dict[str, Path]) -> Path:
    part = img_relpath.split("/", 1)[0]
    return pdirs[part].parent / img_relpath


@torch.no_grad()
def _instrument_gate1_encoder(model: EEGAligner, x_one: torch.Tensor) -> dict:
    """Run one sample `(1, 1, 63, T)` through EEGAligner, recording every intermediate tensor & shape."""
    model.eval()
    out: dict = {"input_shape": list(x_one.shape)}
    if model.temporal_gate is not None:
        w = model.temporal_gate.weights().detach().float()
        w_prior = model.temporal_gate.prior_weights.detach().float()
        x_gated = model.temporal_gate(x_one)
        out["soft_gate_weights"] = w.cpu().numpy().astype(np.float32)
        out["soft_gate_prior"] = w_prior.cpu().numpy().astype(np.float32)
        out["gated_eeg"] = x_gated[0, 0].detach().float().cpu().numpy().astype(np.float32)
    else:
        x_gated = x_one
        out["gated_eeg"] = x_gated[0, 0].detach().float().cpu().numpy().astype(np.float32)

    ts = model.encoder.tsconv
    # ts[0]: temporal conv (1, 40, 63, T-24); ts[1:4]: pool+BN+ELU (1, 40, 63, P); ts[4:]: spatial conv+BN+ELU+Drop
    h_temp = ts[0](x_gated)
    h_pool = ts[3](ts[2](ts[1](h_temp)))
    h_spat = ts[7](ts[6](ts[5](ts[4](h_pool))))
    h_proj = model.encoder.projection(h_spat)
    h_flat = h_proj.flatten(1)
    e_raw = model.projector(h_flat)
    z_unit = F.normalize(e_raw, dim=-1)

    out["shapes"] = {
        "input": list(x_one.shape),
        "gated": list(x_gated.shape),
        "after_temporal_conv": list(h_temp.shape),
        "after_temporal_pool_elu": list(h_pool.shape),
        "after_spatial_conv": list(h_spat.shape),
        "after_1x1_proj": list(h_proj.shape),
        "flattened": list(h_flat.shape),
        "projector_raw": list(e_raw.shape),
        "unit_embed": list(z_unit.shape),
    }
    # Compact interpretable summaries for large intermediate 4D maps + full small tensors
    out["temporal_conv_ch_mean"] = h_temp[0].mean(dim=1).detach().float().cpu().numpy().astype(np.float32)  # (40, T')
    out["temporal_conv_ch_energy"] = h_temp[0].abs().mean(dim=(0, 2)).detach().float().cpu().numpy().astype(np.float32)  # (63,)
    out["pooled_ch_mean"] = h_pool[0].mean(dim=1).detach().float().cpu().numpy().astype(np.float32)  # (40, P)
    out["spatial_feature_map"] = h_proj[0, :, 0, :].detach().float().cpu().numpy().astype(np.float32)  # (40, P)
    out["h_flat"] = h_flat[0].detach().float().cpu().numpy().astype(np.float32)
    out["z_unit"] = z_unit[0].detach().float().cpu().numpy().astype(np.float32)
    out["z_raw_norm"] = float(e_raw.norm(dim=-1).item())
    return out


@torch.no_grad()
def _instrument_flow_ode(
    flow,
    cond_one: torch.Tensor,
    y_true_one: torch.Tensor,
    pic_mean: torch.Tensor,
    n_steps: int = 12,
    n_samples: int = 4,
    method: str = "heun",
    seed: int = 2023,
) -> dict:
    """Integrate ConditionalFlowPrior for one sample while recording ODE trajectory cosmetics at every step."""
    flow.eval()
    device, dtype = cond_one.device, cond_one.dtype
    m = int(n_samples)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    c_rep = F.normalize(cond_one.reshape(1, -1), dim=-1).expand(m, -1)
    y_u = F.normalize(y_true_one.reshape(1, -1), dim=-1)
    mu_u = F.normalize(pic_mean.reshape(1, -1), dim=-1)

    x = torch.randn((m, flow.target_dim), generator=gen, dtype=dtype).to(device)

    ts = [0.0]
    cos_true_hist = []
    cos_mean_hist = []
    mean_dir_cos_true = []
    norms_hist = []

    def _record(xt: torch.Tensor) -> None:
        xu = F.normalize(xt, dim=-1)
        cos_true_hist.append((xu @ y_u.t()).squeeze(-1).cpu().numpy().astype(np.float32))
        cos_mean_hist.append((xu @ mu_u.t()).squeeze(-1).cpu().numpy().astype(np.float32))
        md = F.normalize(xu.mean(dim=0, keepdim=True), dim=-1)
        mean_dir_cos_true.append(float((md @ y_u.t()).item()))
        norms_hist.append(xt.norm(dim=-1).cpu().numpy().astype(np.float32))

    _record(x)
    dt = 1.0 / max(int(n_steps), 1)
    for s in range(int(n_steps)):
        t0 = s * dt
        t_vec0 = torch.full((m,), t0, device=device, dtype=dtype)
        u0 = flow.forward(x, t_vec0, c_rep)
        if method == "heun" and s < int(n_steps) - 1:
            x_e = x + dt * u0
            t_vec1 = torch.full((m,), t0 + dt, device=device, dtype=dtype)
            u1 = flow.forward(x_e, t_vec1, c_rep)
            x = x + 0.5 * dt * (u0 + u1)
        else:
            x = x + dt * u0
        ts.append(min(1.0, (s + 1) * dt))
        _record(x)

    samples = F.normalize(x, dim=-1)  # (M, D)
    v_hat = F.normalize(samples.mean(dim=0, keepdim=True), dim=-1)
    sim_m = samples @ samples.t()
    unc = float(max(0.0, 1.0 - (sim_m.sum().item() - m) / max(m * (m - 1), 1))) if m > 1 else 0.0

    return {
        "v_hat": v_hat,
        "uncertainty": unc,
        "ode_t": np.asarray(ts, dtype=np.float32),
        "ode_cos_to_true": np.stack(cos_true_hist, axis=1),      # (M, n_steps+1)
        "ode_cos_to_mean": np.stack(cos_mean_hist, axis=1),      # (M, n_steps+1)
        "ode_mean_dir_cos_to_true": np.asarray(mean_dir_cos_true, dtype=np.float32),
        "ode_norms": np.stack(norms_hist, axis=1),
        "cos_final_to_true": float((v_hat @ y_u.t()).item()),
        "cos_mean_baseline_to_true": float((mu_u @ y_u.t()).item()),
    }


@torch.no_grad()
def trace_greedy_decode(lm: CaptionLM, soft_one: torch.Tensor, max_new_tokens: int = 24, topk: int = 5) -> dict:
    """Explicit step-by-step greedy decoding for one sample `(1, k, H)` recording Top-k probabilities & entropy."""
    ctx = torch.cat(lm._context(soft_one, 1), dim=1)  # (1, L_ctx, H)
    ctx_shape = list(ctx.shape)
    gen_ids: list[int] = []
    steps: list[dict] = []
    stop_reason = "length_limit"

    cur = ctx
    for step_idx in range(int(max_new_tokens)):
        attn = torch.ones(cur.shape[:2], dtype=torch.long, device=cur.device)
        logits = lm.llm(inputs_embeds=cur, attention_mask=attn, use_cache=False).logits[0, -1].float()
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        entropy = float(-(probs * log_probs.clamp(min=-1e4)).sum().item())

        tk_vals, tk_ids = probs.topk(int(topk))
        top_list = [
            {
                "id": int(tid),
                "token": lm.tok.decode([int(tid)], skip_special_tokens=False),
                "prob": round(float(pv), 5),
            }
            for tid, pv in zip(tk_ids.tolist(), tk_vals.tolist())
        ]
        chosen_id = int(tk_ids[0].item())
        chosen_prob = float(tk_vals[0].item())
        chosen_lp = float(log_probs[chosen_id].item())
        is_end = chosen_id == lm.end_id

        steps.append({
            "step": step_idx,
            "chosen_id": chosen_id,
            "chosen_token": lm.tok.decode([chosen_id], skip_special_tokens=False),
            "chosen_prob": round(chosen_prob, 5),
            "chosen_logprob": round(chosen_lp, 5),
            "entropy_nats": round(entropy, 4),
            "is_end": bool(is_end),
            "top5": top_list,
        })
        if is_end:
            stop_reason = "end_token"
            break
        gen_ids.append(chosen_id)
        nxt_emb = lm.emb(torch.tensor([[chosen_id]], dtype=torch.long, device=cur.device))
        cur = torch.cat([cur, nxt_emb], dim=1)

    caption = postprocess_caption(lm.tok.decode(gen_ids, skip_special_tokens=True))
    return {
        "inputs_embeds_shape": ctx_shape,
        "caption": caption,
        "n_tokens": len(gen_ids),
        "stop_reason": stop_reason,
        "steps": steps,
    }


def _select_qualitative_test_samples(per_cap: pd.DataFrame, n_per_bucket: int = 2) -> list[dict]:
    """Auto-select 2 success, 2 partial, 2 failure test conditions with clean image-upper reference."""
    dual = per_cap[per_cap["system"] == "G3-4_disentangled_dual"].set_index("cond_idx")
    img = per_cap[per_cap["system"] == "G3-0_upper_image"].set_index("cond_idx")
    rec = per_cap[per_cap["system"] == "G3-4_recentered"].set_index("cond_idx") if "G3-4_recentered" in set(per_cap["system"]) else None

    rows = []
    for cid in dual.index:
        r_d = dual.loc[cid]
        r_i = img.loc[cid]
        adeq_d = float(r_d.get("adequacy", float("nan")))
        adeq_i = float(r_i.get("adequacy", float("nan")))
        cs_d = float(r_d.get("clipscore", float("nan")))
        cs_i = float(r_i.get("clipscore", float("nan")))
        obj_d = int(r_d.get("object_hit", 0))
        obj_i = int(r_i.get("object_hit", 0))
        rows.append({
            "cond_idx": int(cid),
            "concept": str(r_d["concept"]),
            "adeq_d": adeq_d if math.isfinite(adeq_d) else 0.0,
            "adeq_i": adeq_i if math.isfinite(adeq_i) else 0.0,
            "cs_d": cs_d if math.isfinite(cs_d) else 0.0,
            "cs_i": cs_i if math.isfinite(cs_i) else 0.0,
            "obj_d": obj_d,
            "obj_i": obj_i,
            "has_rec_hit": int(rec.loc[cid]["object_hit"]) if rec is not None else 0,
        })
    df = pd.DataFrame(rows)
    picked: list[dict] = []
    used: set[int] = set()

    # Success: object hit or highest adequacy + clipscore (with clean image upper bound)
    succ_df = df.sort_values(["obj_d", "adeq_d", "cs_d", "adeq_i"], ascending=False)
    for _, r in succ_df.iterrows():
        if len([p for p in picked if p["category"] == "success"]) >= n_per_bucket:
            break
        picked.append({"cond_idx": int(r["cond_idx"]), "category": "success"})
        used.add(int(r["cond_idx"]))

    # Partial: medium adequacy (or clipscore in 50th-85th percentile), not exact object hit, good image upper bound
    rem = df[~df["cond_idx"].isin(used)].copy()
    part_df = rem[(rem["obj_d"] == 0)].sort_values(["adeq_d", "cs_d", "adeq_i"], ascending=[False, False, False])
    # Take mid-high partial examples
    for _, r in part_df.iterrows():
        if len([p for p in picked if p["category"] == "partial"]) >= n_per_bucket:
            break
        picked.append({"cond_idx": int(r["cond_idx"]), "category": "partial"})
        used.add(int(r["cond_idx"]))

    # Failure: low EEG adequacy/clipscore where image upper bound succeeded cleanly (highlights EEG bottleneck)
    rem = df[~df["cond_idx"].isin(used)].copy()
    fail_df = rem.sort_values(["obj_i", "adeq_i", "adeq_d", "cs_d"], ascending=[False, False, True, True])
    for _, r in fail_df.iterrows():
        if len([p for p in picked if p["category"] == "failure"]) >= n_per_bucket:
            break
        picked.append({"cond_idx": int(r["cond_idx"]), "category": "failure"})
        used.add(int(r["cond_idx"]))

    return picked


@torch.no_grad()
def export_report_assets(
    cfg: dict,
    trace_split: str = "test",
    trace_cond_idx: int | None = None,
    val_qual_conds: list[int] | None = None,
) -> dict:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    G3 = cfg["gate3"]
    P = cfg["paths"]
    subject = cfg["subject"]
    tag = str(G3["tag"])
    g2_tag = str(G3["gate2_tag"])
    seed = int(cfg["experiment"]["seed"])
    root = Path(cfg["experiment"]["output_root"])

    g2_root = root / "results" / "exp_nvol" / subject / g2_tag / "gate2"
    g3_root = root / "results" / "exp_nvol" / subject / tag / "gate3"
    test_eval_root = root / "results" / "exp_nvol" / subject / tag / "test_eval"
    assets_root = root / "results" / "exp_nvol" / subject / tag / "report_assets"
    qual_dir = assets_root / "qual_images"
    trace_dir = assets_root / "trace"
    qual_dir.mkdir(parents=True, exist_ok=True)
    trace_dir.mkdir(parents=True, exist_ok=True)
    log = get_logger(f"export_assets.{tag}", assets_root / "export.log")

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

    proc = Path(P["processed_dir"])
    man_tr = pd.read_csv(proc / "manifest_train.csv").sort_values("cond_idx").reset_index(drop=True)
    man_te = pd.read_csv(proc / "manifest_test.csv").sort_values("cond_idx").reset_index(drop=True)
    pdirs = {p: find_partition_dir(P["images_root"], p) for p in ("training_images", "test_images")}

    # Copy stage1_audit.json (contains ch_names & times)
    audit_src = proc / "stage1_audit.json"
    audit_data = load_json(audit_src) if audit_src.exists() else {}
    if audit_src.exists():
        shutil.copy2(audit_src, trace_dir / "stage1_audit.json")

    # ======================================================================================================
    # Part A: Qualitative stimulus images (test auto-selected + notable concept-val samples)
    # ======================================================================================================
    qual_entries: list[dict] = []
    per_test_path = test_eval_root / "per_caption.csv"
    if per_test_path.exists():
        per_te = pd.read_csv(per_test_path, keep_default_na=False)
        per_te["cond_idx"] = pd.to_numeric(per_te["cond_idx"]).astype(int)
        for col in ("adequacy", "fluency", "clipscore", "clip_cos", "rouge1", "bertscore_f1", "object_hit"):
            if col in per_te.columns:
                per_te[col] = pd.to_numeric(per_te[col], errors="coerce")
        picked_te = _select_qualitative_test_samples(per_te, n_per_bucket=2)
        te_by_cond = man_te.set_index("cond_idx")
        for item in picked_te:
            cid = item["cond_idx"]
            mrow = te_by_cond.loc[cid]
            concept = str(mrow["concept_name"])
            fname = f"test_{cid:03d}_{concept}.jpg"
            src_img = _resolve_img_path(Path(P["images_root"]), str(mrow["img_relpath"]), pdirs)
            _save_resized_jpeg(src_img, qual_dir / fname)
            sub = per_te[per_te["cond_idx"] == cid].set_index("system")
            entry = {
                "split": "test",
                "cond_idx": cid,
                "concept": concept,
                "category": item["category"],
                "image_file": f"qual_images/{fname}",
                "reference": str(sub.loc["G3-4_disentangled_dual"]["reference"]),
                "captions": {s: str(sub.loc[s]["candidate_raw"]) for s in sub.index},
                "adequacy": {s: float(sub.loc[s]["adequacy"]) if "adequacy" in sub.columns and pd.notna(sub.loc[s]["adequacy"]) else None for s in sub.index},
                "clipscore": {s: float(sub.loc[s]["clipscore"]) if "clipscore" in sub.columns and pd.notna(sub.loc[s]["clipscore"]) else None for s in sub.index},
            }
            qual_entries.append(entry)
        log.info(f"[Export/Qual] Exported {len(picked_te)} test qualitative images -> {qual_dir}")

    # Also export notable concept-val qualitative images
    val_caps_path = g3_root / "val_captions.csv"
    if val_caps_path.exists():
        vdf = pd.read_csv(val_caps_path, keep_default_na=False)
        vdf["cond_idx"] = pd.to_numeric(vdf["cond_idx"]).astype(int)
        vdf = vdf.set_index("cond_idx")
        tr_by_cond = man_tr.set_index("cond_idx")
        want_val = val_qual_conds if val_qual_conds is not None else DEFAULT_VAL_QUAL_CONDS
        n_v = 0
        for cid in want_val:
            if cid not in vdf.index or cid not in tr_by_cond.index:
                continue
            mrow = tr_by_cond.loc[cid]
            vrow = vdf.loc[cid]
            concept = str(mrow["concept_name"])
            fname = f"val_{cid:05d}_{concept}.jpg"
            src_img = _resolve_img_path(Path(P["images_root"]), str(mrow["img_relpath"]), pdirs)
            _save_resized_jpeg(src_img, qual_dir / fname)
            qual_entries.append({
                "split": "val_concept",
                "cond_idx": int(cid),
                "concept": concept,
                "category": "val_highlight",
                "image_file": f"qual_images/{fname}",
                "reference": str(vrow["reference"]),
                "captions": {
                    c.replace("gen__", ""): str(vrow[c])
                    for c in vdf.columns
                    if c.startswith("gen__")
                },
            })
            n_v += 1
        log.info(f"[Export/Qual] Exported {n_v} concept-val qualitative images -> {qual_dir}")

    save_json({"tag": tag, "subject": subject, "entries": qual_entries, "created": now_str()}, assets_root / "qual_manifest.json")

    # ======================================================================================================
    # Part B: Instrumented Single-Sample Full-Pipeline Trace
    # ======================================================================================================
    dev = pick_device(G3["llm"].get("device", "auto"))
    mid_target = g2_summary["mid_target"]
    high_target = g2_summary["high_target"]
    high_nvol_target = g2_summary.get("high_nvol_target", high_target)
    targets_map = g1_summary["targets"]
    use_two_stage = bool(g2_summary.get("use_two_stage_nvol_bridge", False))

    if trace_split == "test":
        man = man_te
        part_name = "test"
        eeg_avg = np.asarray(np.load(proc / "eeg_test_avg.npy"), dtype=np.float32)  # (200, 1, 63, 250)
        raw_eeg_path = Path(P["eeg_dir"]) / P["eeg_test_file"]
        cap_cfg = {**cfg, "captions": {"name": G3["captions_name"]}}
        refs = load_captions_checked(cap_cfg, "test", man)
        pool_indices = np.arange(len(man), dtype=np.int64)
        # Auto-pick best interpretable test sample if not specified
        if trace_cond_idx is None:
            if per_test_path.exists():
                per_te = pd.read_csv(per_test_path, keep_default_na=False)
                per_te["cond_idx"] = pd.to_numeric(per_te["cond_idx"]).astype(int)
                for col in ("adequacy", "clipscore", "object_hit"):
                    if col in per_te.columns:
                        per_te[col] = pd.to_numeric(per_te[col], errors="coerce").fillna(0.0)
                dual_df = per_te[per_te["system"] == "G3-4_disentangled_dual"].set_index("cond_idx")
                img_df = per_te[per_te["system"] == "G3-0_upper_image"].set_index("cond_idx")
                scored = dual_df.copy()
                scored["img_obj"] = img_df["object_hit"]
                scored["img_adeq"] = img_df["adequacy"]
                best_row = scored.sort_values(["object_hit", "adequacy", "clipscore", "img_obj", "img_adeq"], ascending=False).iloc[0]
                trace_cond_idx = int(best_row.name)
            else:
                trace_cond_idx = 0
        pos_in_pool = int(np.where(man["cond_idx"].to_numpy() == trace_cond_idx)[0][0])
        raw_row_idx = pos_in_pool
    else:
        man = man_tr
        part_name = "train"
        split = load_json(repo_path(cfg["split"]["split_file"]))
        pool_indices = np.asarray(split["val_idx"], dtype=np.int64)
        eeg_avg_all = np.asarray(np.load(proc / "eeg_train_avg.npy"), dtype=np.float32)
        eeg_avg = eeg_avg_all[pool_indices]
        raw_eeg_path = Path(P["eeg_dir"]) / P["eeg_train_file"]
        cap_cfg = {**cfg, "captions": {"name": G3["captions_name"]}}
        refs_all = load_captions_checked(cap_cfg, "train", man)
        refs = [refs_all[i] for i in pool_indices]
        if trace_cond_idx is None:
            trace_cond_idx = 15322 if 15322 in set(man["cond_idx"].to_numpy()[pool_indices]) else int(man["cond_idx"].to_numpy()[pool_indices[0]])
        pos_in_pool = int(np.where(man["cond_idx"].to_numpy()[pool_indices] == trace_cond_idx)[0][0])
        raw_row_idx = int(pool_indices[pos_in_pool])
        man = man.iloc[pool_indices].reset_index(drop=True)

    sample_row = man.iloc[pos_in_pool]
    sample_concept = str(sample_row["concept_name"])
    sample_ref = str(refs[pos_in_pool])
    src_img = _resolve_img_path(Path(P["images_root"]), str(sample_row["img_relpath"]), pdirs)
    _save_resized_jpeg(src_img, trace_dir / "trace_image.jpg")
    log.info(f"[Export/Trace] Tracing split={trace_split} cond_idx={trace_cond_idx} concept={sample_concept!r} ref={sample_ref!r}")

    # Raw trials + channel names + times
    raw_trials_subset = None
    trial_std = None
    n_reps_total = 0
    audit_ch = ((audit_data.get("info") or {}).get("eeg_test") or {}).get("ch_names") or audit_data.get("ch_names")
    ch_names = list(audit_ch) if audit_ch else [f"ch{i}" for i in range(eeg_avg.shape[2])]
    times = None
    if raw_eeg_path.exists():
        ed = load_eeg_dict(raw_eeg_path)
        raw_all = np.asarray(ed["preprocessed_eeg_data"], dtype=np.float32)
        if ed.get("ch_names") is not None:
            ch_names = [str(c) for c in ed["ch_names"]]
        if ed.get("times") is not None:
            t_arr = np.asarray(ed["times"], dtype=np.float32)
            # THINGS-EEG2 stores 300 times (-0.2..0.996s) while data has 250 samples (0..0.996s)
            times = t_arr[-eeg_avg.shape[-1]:].tolist() if len(t_arr) >= eeg_avg.shape[-1] else t_arr.tolist()
        trials_one = raw_all[raw_row_idx]  # (R, 63, 250)
        n_reps_total = int(trials_one.shape[0])
        raw_trials_subset = trials_one[: min(8, n_reps_total)].astype(np.float32)
        trial_std = trials_one.std(axis=0).astype(np.float32)
        del raw_all
    if times is None:
        times = (np.arange(eeg_avg.shape[-1], dtype=np.float32) / 250.0).tolist()

    # Load CLIP features for the pool
    y_pool: dict[str, torch.Tensor] = {}
    for tname in dict.fromkeys([mid_target, high_nvol_target, high_target]):
        arr = load_named_features(cfg, targets_map[tname], man_te if part_name == "test" else man_tr, part=part_name)
        if part_name == "train":
            arr = arr[pool_indices]
        y_pool[tname] = F.normalize(torch.from_numpy(np.ascontiguousarray(arr)).float(), dim=-1).to(dev)

    # Gate 1 instrumentation (early__l10, late__l14, full__final_768)
    g1_cells = {f"{c['window']}__{c['target']}": c for c in g1_summary["cells"]}
    g1_trace: dict = {}
    z_pool_by_cell: dict[str, torch.Tensor] = {}
    z_bar_by_cell: dict[str, torch.Tensor] = {}
    concepts_pool = man["concept_name"].astype(str).tolist()

    for ckey, tgt in (
        (f"early__{mid_target}", mid_target),
        (f"late__{high_nvol_target}", high_nvol_target),
        (f"full__{high_target}", high_target),
    ):
        if ckey not in g1_cells:
            continue
        cell = g1_cells[ckey]
        model, ck = load_gate1_encoder(Path(cell["checkpoint_best"]), dev)
        x_pool = prepare_test_eeg_for_cell(eeg_avg, ck, dev)
        inst = _instrument_gate1_encoder(model, x_pool[pos_in_pool : pos_in_pool + 1])
        z_all = torch.cat([model.embed(x_pool[i : i + 256]) for i in range(0, len(x_pool), 256)], dim=0)
        z_pool_by_cell[ckey] = z_all

        pred_npz = Path(cell["predictions_npz"])
        if pred_npz.exists():
            z_tr = torch.from_numpy(np.load(pred_npz)["z_eeg_train"]).float().to(dev)
            z_bar_by_cell[ckey] = F.normalize(z_tr, dim=-1).mean(dim=0, keepdim=True)
        else:
            z_bar_by_cell[ckey] = z_all.mean(dim=0, keepdim=True)

        sim_raw = z_all @ y_pool[tgt].t()
        sim_csls = csls_similarity(sim_raw, k=min(10, max(1, sim_raw.size(0) - 1)))
        row_raw = sim_raw[pos_in_pool].cpu().numpy()
        row_csls = sim_csls[pos_in_pool].cpu().numpy()
        rank_raw = int((row_raw > row_raw[pos_in_pool]).sum() + 1)
        rank_csls = int((row_csls > row_csls[pos_in_pool]).sum() + 1)
        top10_raw = np.argsort(-row_raw)[:10]
        top10_csls = np.argsort(-row_csls)[:10]

        g1_trace[ckey] = {
            "target": tgt,
            "target_feature": targets_map[tgt],
            "time_slice": ck["time_slice"],
            "shapes": inst["shapes"],
            "z_raw_norm": inst["z_raw_norm"],
            "cos_to_true": float(row_raw[pos_in_pool]),
            "rank_raw": rank_raw,
            "rank_csls": rank_csls,
            "pool_size": len(man),
            "top10_raw": [
                {"rank": r_i + 1, "cond_idx": int(man.iloc[int(j)]["cond_idx"]), "concept": concepts_pool[int(j)],
                 "sim": round(float(row_raw[int(j)]), 4), "is_true": bool(int(j) == pos_in_pool)}
                for r_i, j in enumerate(top10_raw)
            ],
            "top10_csls": [
                {"rank": r_i + 1, "cond_idx": int(man.iloc[int(j)]["cond_idx"]), "concept": concepts_pool[int(j)],
                 "sim": round(float(row_csls[int(j)]), 4), "is_true": bool(int(j) == pos_in_pool)}
                for r_i, j in enumerate(top10_csls)
            ],
            "_arrays": {
                k: inst[k]
                for k in ("soft_gate_weights", "soft_gate_prior", "gated_eeg", "temporal_conv_ch_mean",
                          "temporal_conv_ch_energy", "pooled_ch_mean", "spatial_feature_map", "h_flat", "z_unit")
                if k in inst
            },
            "_sim_row_raw": row_raw.astype(np.float32),
            "_sim_row_csls": row_csls.astype(np.float32),
        }
        del model

    # Gate 2 ODE + VisualNVOLBridge instrumentation
    g2_trace: dict = {}
    p_mid_key = "early_to_mid"
    p_hn_key = "late_to_high_nvol" if use_two_stage else "late_to_high"
    flow_mid, mh_mid, mu_mid, rad_mid, _ = load_gate2_pair_bridge(Path(g2_summary["pairs"][p_mid_key]["checkpoint"]), dev)
    flow_hn, mh_hn, mu_hn, rad_hn, _ = load_gate2_pair_bridge(Path(g2_summary["pairs"][p_hn_key]["checkpoint"]), dev)

    z_mid_pool = z_pool_by_cell[f"early__{mid_target}"]
    z_hn_pool = z_pool_by_cell[f"late__{high_nvol_target}"]
    z_mid_one = z_mid_pool[pos_in_pool : pos_in_pool + 1]
    z_hn_one = z_hn_pool[pos_in_pool : pos_in_pool + 1]

    ode_mid = _instrument_flow_ode(flow_mid, z_mid_one, y_pool[mid_target][pos_in_pool], mu_mid, n_steps, n_samples, sample_method, seed)
    ode_hn = _instrument_flow_ode(flow_hn, z_hn_one, y_pool[high_nvol_target][pos_in_pool], mu_hn, n_steps, n_samples, sample_method, seed)

    # Alternative bridge outputs for the same sample (recentered & map_rescaled)
    v_mid_flow = ode_mid["v_hat"]
    v_mid_rec = F.normalize(mu_mid + rad_mid * F.normalize(z_mid_one - z_bar_by_cell[f"early__{mid_target}"], dim=-1), dim=-1)
    v_mid_map = F.normalize(mu_mid + rad_mid * F.normalize(mh_mid(z_mid_one), dim=-1), dim=-1)

    v_hn_flow = ode_hn["v_hat"]
    v_hn_rec = F.normalize(mu_hn + rad_hn * F.normalize(z_hn_one - z_bar_by_cell[f"late__{high_nvol_target}"], dim=-1), dim=-1)
    v_hn_map = F.normalize(mu_hn + rad_hn * F.normalize(mh_hn(z_hn_one), dim=-1), dim=-1)

    # Shuffled-EEG partner (same derangement as test/val evaluation)
    perm_pool, _ = concept_derangement(concepts_pool, seed + 101)
    shuf_pos = int(perm_pool[pos_in_pool])
    v_mid_shuf, _ = flow_mid.sample(z_mid_pool[shuf_pos : shuf_pos + 1], n_steps=n_steps, n_samples=n_samples, method=sample_method, seed=seed)
    v_hn_shuf, _ = flow_hn.sample(z_hn_pool[shuf_pos : shuf_pos + 1], n_steps=n_steps, n_samples=n_samples, method=sample_method, seed=seed)

    if use_two_stage:
        br_single, _ = load_visual_nvol_bridge(Path(g2_summary["nvol_bridge"]["single"]["checkpoint"]), dev)
        v_high_flow = br_single([v_hn_flow])
        v_high_rec = br_single([v_hn_rec])
        v_high_map = br_single([v_hn_map])
        v_high_shuf = br_single([v_hn_shuf])
        v_high_oracle = br_single([y_pool[high_nvol_target][pos_in_pool : pos_in_pool + 1]])
        del br_single
    else:
        v_high_flow, v_high_rec, v_high_map, v_high_shuf = v_hn_flow, v_hn_rec, v_hn_map, v_hn_shuf
        v_high_oracle = y_pool[high_target][pos_in_pool : pos_in_pool + 1]

    y_mid_one = y_pool[mid_target][pos_in_pool : pos_in_pool + 1]
    y_high_one = y_pool[high_target][pos_in_pool : pos_in_pool + 1]
    g2_trace = {
        "mid_pair": p_mid_key,
        "high_nvol_pair": p_hn_key,
        "use_two_stage_nvol_bridge": use_two_stage,
        "n_steps": n_steps,
        "n_samples": n_samples,
        "mid": {
            "cos_raw": float((z_mid_one @ y_mid_one.t()).item()),
            "cos_recentered": float((v_mid_rec @ y_mid_one.t()).item()),
            "cos_map_rescaled": float((v_mid_map @ y_mid_one.t()).item()),
            "cos_flow": ode_mid["cos_final_to_true"],
            "cos_mean_baseline": ode_mid["cos_mean_baseline_to_true"],
            "uncertainty": ode_mid["uncertainty"],
        },
        "high_nvol": {
            "cos_raw": float((z_hn_one @ y_pool[high_nvol_target][pos_in_pool : pos_in_pool + 1].t()).item()),
            "cos_recentered": float((v_hn_rec @ y_pool[high_nvol_target][pos_in_pool : pos_in_pool + 1].t()).item()),
            "cos_map_rescaled": float((v_hn_map @ y_pool[high_nvol_target][pos_in_pool : pos_in_pool + 1].t()).item()),
            "cos_flow": ode_hn["cos_final_to_true"],
            "cos_mean_baseline": ode_hn["cos_mean_baseline_to_true"],
            "uncertainty": ode_hn["uncertainty"],
        },
        "high_final_768": {
            "cos_flow_via_bridge": float((v_high_flow @ y_high_one.t()).item()),
            "cos_recentered_via_bridge": float((v_high_rec @ y_high_one.t()).item()),
            "cos_map_via_bridge": float((v_high_map @ y_high_one.t()).item()),
            "cos_oracle_bridge": float((v_high_oracle @ y_high_one.t()).item()),
        },
        "shuffled_partner": {
            "cond_idx": int(man.iloc[shuf_pos]["cond_idx"]),
            "concept": concepts_pool[shuf_pos],
        },
    }
    del flow_mid, flow_hn, mh_mid, mh_hn

    # Gate 3 DualStreamAdapter + step-by-step Qwen2.5-7B greedy decoding trace
    Lcfg = G3["llm"]
    dtype = torch_dtype(Lcfg["dtype"]) if dev.type == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(Lcfg["name"])
    prompt = build_prompt(tok, G3["prompt"])
    llm = from_pretrained_dtype(AutoModelForCausalLM, Lcfg["name"], dtype).to(dev)
    llm.requires_grad_(False)
    llm.eval()
    lm = CaptionLM(llm, tok, prompt, dev)
    embed_norm_median = float(lm.emb.weight.detach().float().norm(dim=-1).median().item())

    ad_dual = adapter_from_checkpoint(torch.load(Path(g3_summary["adapters"]["dual"]["checkpoint"]), map_location=dev, weights_only=False)).to(dev).eval()
    soft_eeg = ad_dual(v_mid_flow, v_high_flow)          # (1, 16, 3584)
    soft_rec = ad_dual(v_mid_rec, v_high_rec)
    soft_img = ad_dual(y_mid_one, y_high_one)
    soft_shuf = ad_dual(v_mid_shuf, v_high_shuf)

    def _soft_stats(s: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        u = F.normalize(s[0].float(), dim=-1)
        return s[0].float().norm(dim=-1).cpu().numpy().astype(np.float32), (u @ u.t()).cpu().numpy().astype(np.float32)

    norms_eeg, pcos_eeg = _soft_stats(soft_eeg)
    norms_img, pcos_img = _soft_stats(soft_img)
    cross_cos_eeg_img = (F.normalize(soft_eeg[0].float(), dim=-1) @ F.normalize(soft_img[0].float(), dim=-1).t()).cpu().numpy().astype(np.float32)

    max_new = int(G3.get("max_new_tokens", 24))
    decode_traces = {
        "G3-4_disentangled_dual": trace_greedy_decode(lm, soft_eeg, max_new_tokens=max_new, topk=5),
        "G3-4_recentered": trace_greedy_decode(lm, soft_rec, max_new_tokens=max_new, topk=5),
        "G3-0_upper_image": trace_greedy_decode(lm, soft_img, max_new_tokens=max_new, topk=5),
        "G3-6_shuffled_control": trace_greedy_decode(lm, soft_shuf, max_new_tokens=max_new, topk=5),
    }

    del llm, lm, ad_dual
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Assemble compact .npz (< 2.5 MB) and rich .json
    npz_payload: dict[str, np.ndarray] = {
        "eeg_avg": eeg_avg[pos_in_pool, 0].astype(np.float32),               # (63, 250)
        "times": np.asarray(times, dtype=np.float32),
        "clip_mid_true": y_mid_one[0].float().cpu().numpy().astype(np.float32),
        "clip_high_nvol_true": y_pool[high_nvol_target][pos_in_pool].float().cpu().numpy().astype(np.float32),
        "clip_final_true": y_high_one[0].float().cpu().numpy().astype(np.float32),
        "v_hat_mid_flow": v_mid_flow[0].float().cpu().numpy().astype(np.float32),
        "v_hat_mid_recentered": v_mid_rec[0].float().cpu().numpy().astype(np.float32),
        "v_hat_high_nvol_flow": v_hn_flow[0].float().cpu().numpy().astype(np.float32),
        "v_hat_final_flow": v_high_flow[0].float().cpu().numpy().astype(np.float32),
        "v_hat_final_recentered": v_high_rec[0].float().cpu().numpy().astype(np.float32),
        "ode_mid_t": ode_mid["ode_t"],
        "ode_mid_cos_to_true": ode_mid["ode_cos_to_true"],
        "ode_mid_cos_to_mean": ode_mid["ode_cos_to_mean"],
        "ode_mid_mean_dir_cos": ode_mid["ode_mean_dir_cos_to_true"],
        "ode_hn_t": ode_hn["ode_t"],
        "ode_hn_cos_to_true": ode_hn["ode_cos_to_true"],
        "ode_hn_cos_to_mean": ode_hn["ode_cos_to_mean"],
        "ode_hn_mean_dir_cos": ode_hn["ode_mean_dir_cos_to_true"],
        "soft_norms_eeg": norms_eeg,
        "soft_norms_img": norms_img,
        "soft_pair_cos_eeg": pcos_eeg,
        "soft_pair_cos_img": pcos_img,
        "soft_cross_cos_eeg_img": cross_cos_eeg_img,
    }
    if raw_trials_subset is not None:
        npz_payload["eeg_raw_trials_subset"] = raw_trials_subset.astype(np.float16)  # <= (8, 63, 250) ~ 250 KB
    if trial_std is not None:
        npz_payload["eeg_trial_std"] = trial_std.astype(np.float32)

    g1_json = {}
    for ckey, ginfo in g1_trace.items():
        arrays = ginfo.pop("_arrays")
        sim_r = ginfo.pop("_sim_row_raw")
        sim_c = ginfo.pop("_sim_row_csls")
        prefix = f"g1_{ckey}"
        for ak, av in arrays.items():
            npz_payload[f"{prefix}__{ak}"] = av
        npz_payload[f"{prefix}__sim_raw"] = sim_r
        npz_payload[f"{prefix}__sim_csls"] = sim_c
        g1_json[ckey] = ginfo

    npz_path = trace_dir / "trace_sample.npz"
    np.savez_compressed(npz_path, **npz_payload)
    npz_mb = npz_path.stat().st_size / (1024 * 1024)

    trace_meta = {
        "tag": tag,
        "gate2_tag": g2_tag,
        "gate1_tag": g1_tag,
        "subject": subject,
        "split": trace_split,
        "cond_idx": int(trace_cond_idx),
        "concept": sample_concept,
        "img_relpath": str(sample_row["img_relpath"]),
        "reference_caption": sample_ref,
        "n_reps_total": n_reps_total,
        "ch_names": ch_names,
        "n_channels": int(eeg_avg.shape[2]),
        "n_times_raw": int(eeg_avg.shape[3]),
        "gate1": g1_json,
        "gate2": g2_trace,
        "gate3": {
            "llm_name": Lcfg["name"],
            "n_mid_tokens": int(G3.get("n_mid_tokens", 8)),
            "n_high_tokens": int(G3.get("n_high_tokens", 8)),
            "soft_prompt_shape": list(soft_eeg.shape),
            "embed_norm_median": embed_norm_median,
            "prompt": {
                "rendered": prompt["rendered"],
                "pre_tokens": prompt["pre_tokens"],
                "post_tokens": prompt["post_tokens"],
                "n_pre_tokens": len(prompt["pre_ids"]),
                "n_post_tokens": len(prompt["post_ids"]),
                "end_token": prompt["end_token"],
            },
            "decoding": decode_traces,
        },
        "npz_size_mb": round(npz_mb, 3),
        "git": git_info(),
        "created": now_str(),
    }
    save_json(trace_meta, trace_dir / "trace_sample.json")
    log.info(
        f"[Export/Trace] Saved trace_sample.npz ({npz_mb:.2f} MB) + trace_sample.json | "
        f"EEG={decode_traces['G3-4_disentangled_dual']['caption']!r} | "
        f"IMG={decode_traces['G3-0_upper_image']['caption']!r}"
    )
    return trace_meta
