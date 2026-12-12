"""Gate 3 & Gate 4 engine: CapDec noise-injected single/dual-stream adapters, zero-finetune 7-group EEG
ablation (including the Swapped-Window falsification control), and causal double-dissociation probing.

Strictly operates on train + unseen-concept validation split (never touches the 200 held-out test conditions).
"""
from __future__ import annotations

import csv
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .caption_utils import caption_stats, concept_derangement, mentions_concept, unigram_f1
from .config import dump_config, repo_path
from .data.captions import load_captions_checked
from .data.preprocess import validate_split
from .hf_utils import from_pretrained_dtype, pick_device, torch_dtype
from .models import DualStreamAdapter, LinearAdapter, adapter_from_checkpoint
from .retrieval_stats import paired_bootstrap_diff
from .temporal_nvol import load_named_features
from .train_adapter import CaptionLM, build_prompt, tokenize_captions
from .training_utils import EarlyStopper, lr_factor
from .utils import get_logger, git_info, load_json, now_str, save_json, set_seed


def _atomic_save(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


from .losses import csls_similarity, retrieval_metrics_from_sim


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fieldnames: list[str] = []
    seen: set[str] = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                fieldnames.append(k)
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def inject_capdec_noise(
    z: torch.Tensor,
    sigma_min: float,
    sigma_max: float,
    prob: float = 0.75,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Spherical CapDec noise injection: z_tilde = normalize(z + sigma * eps), applied per sample with `prob`."""
    if prob <= 0.0 or sigma_max <= 0.0:
        return z
    b = z.size(0)
    if generator is not None:
        u_sig = torch.rand((b, 1), generator=generator, dtype=z.dtype).to(z.device)
        u_app = torch.rand((b, 1), generator=generator, dtype=z.dtype).to(z.device)
        eps = torch.randn(z.shape, generator=generator, dtype=z.dtype).to(z.device)
    else:
        u_sig = torch.rand((b, 1), device=z.device, dtype=z.dtype)
        u_app = torch.rand((b, 1), device=z.device, dtype=z.dtype)
        eps = torch.randn_like(z)
    sigma = float(sigma_min) + (float(sigma_max) - float(sigma_min)) * u_sig
    apply = (u_app < float(prob)).to(z.dtype)
    eps = F.normalize(eps, dim=-1)
    return F.normalize(z + (sigma * apply) * eps, dim=-1)


def apply_stream_dropout(
    z_mid: torch.Tensor,
    z_high: torch.Tensor,
    mu_mid: torch.Tensor,
    mu_high: torch.Tensor,
    drop_mid_prob: float = 0.0,
    drop_high_prob: float = 0.0,
    mode: str = "mean",
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mutually exclusive per-sample Stream Dropout for DualStreamAdapter training.

    Prevents the stronger clean-image stream (`high`) from monopolizing the adapter by muting either `high`
    (prob=`drop_high_prob`) or `mid` (prob=`drop_mid_prob`) to its training mean (or zeros), never both at once.
    """
    p_hi = max(0.0, float(drop_high_prob))
    p_mi = max(0.0, float(drop_mid_prob))
    if p_hi + p_mi <= 0.0:
        return z_mid, z_high
    if p_hi + p_mi > 1.0:
        raise ValueError(f"drop_high_prob ({p_hi}) + drop_mid_prob ({p_mi}) must be <= 1.0")
    b = z_mid.size(0)
    if generator is not None:
        u = torch.rand((b, 1), generator=generator, dtype=z_mid.dtype).to(z_mid.device)
    else:
        u = torch.rand((b, 1), device=z_mid.device, dtype=z_mid.dtype)
    drop_hi = u < p_hi
    drop_mi = (u >= p_hi) & (u < (p_hi + p_mi))
    if mode == "zero":
        rep_mid = torch.zeros_like(z_mid)
        rep_high = torch.zeros_like(z_high)
    else:
        rep_mid = F.normalize(mu_mid.reshape(1, -1), dim=-1).to(z_mid.device, z_mid.dtype).expand_as(z_mid)
        rep_high = F.normalize(mu_high.reshape(1, -1), dim=-1).to(z_high.device, z_high.dtype).expand_as(z_high)
    out_mid = torch.where(drop_mi, rep_mid, z_mid)
    out_high = torch.where(drop_hi, rep_high, z_high)
    return out_mid, out_high


@torch.no_grad()
def eval_soft_loss(lm: CaptionLM, soft: torch.Tensor, cap_ids: torch.Tensor, cap_len: torch.Tensor, batch_size: int):
    """Token-averaged NLL and per-sample NLL for precomputed soft prompts `(N, k, H)`."""
    n = cap_ids.size(0)
    per = torch.zeros(n, device=cap_ids.device, dtype=torch.float32)
    n_corr = 0
    for s in range(0, n, batch_size):
        nll, rows, corr = lm.nll(soft[s : s + batch_size], cap_ids[s : s + batch_size], cap_len[s : s + batch_size])
        per.index_add_(0, rows + s, nll)
        n_corr += int(corr.sum())
    n_tok = int(cap_len.sum())
    loss = float(per.sum()) / max(n_tok, 1)
    return {"loss": loss, "ppl": math.exp(min(loss, 50.0)), "tok_acc": n_corr / max(n_tok, 1)}, per


@torch.no_grad()
def generate_from_soft(lm: CaptionLM, soft: torch.Tensor, max_new_tokens: int, batch_size: int) -> list[str]:
    out: list[str] = []
    for s in range(0, soft.size(0), batch_size):
        out += lm.generate(soft[s : s + batch_size], max_new_tokens)
    return out


def _train_capdec_adapter(
    name: str,
    kind: str,
    z_tr_pair: tuple[torch.Tensor, torch.Tensor | None],
    z_va_pair: tuple[torch.Tensor, torch.Tensor | None],
    cap_tr: torch.Tensor,
    len_tr: torch.Tensor,
    cap_va: torch.Tensor,
    len_va: torch.Tensor,
    lm: CaptionLM,
    prompt: dict,
    embed_norm_median: float,
    tcfg: dict,
    n_tokens: int,
    n_mid_tokens: int,
    n_high_tokens: int,
    seed: int,
    out_dir: Path,
    ckpt_path: Path,
    log,
    stream_noise: tuple[tuple[float, float, float], tuple[float, float, float] | None] | None = None,
) -> tuple[LinearAdapter | DualStreamAdapter, dict]:
    """Train a CapDec noise-injected picture-vector adapter (linear or dual-stream) and freeze best checkpoint.

    Supports calibrated per-stream asymmetric CapDec noise (`stream_noise`) and mutually-exclusive Stream Dropout
    (`tcfg.stream_dropout`) to cure high-stream dominance in `DualStreamAdapter`.
    """
    dev = lm.dev
    set_seed(seed)
    z1_tr, z2_tr = z_tr_pair
    z1_va, z2_va = z_va_pair

    if kind == "dual_stream":
        assert z2_tr is not None and z2_va is not None
        adapter: LinearAdapter | DualStreamAdapter = DualStreamAdapter(
            z1_tr.size(1), z2_tr.size(1), lm.hidden, n_mid_tokens=n_mid_tokens, n_high_tokens=n_high_tokens
        ).to(dev)
        adapter.match_norm(z1_tr[: min(2048, len(z1_tr))], z2_tr[: min(2048, len(z2_tr))], embed_norm_median)
    else:
        adapter = LinearAdapter(z1_tr.size(1), lm.hidden, n_tokens=n_tokens).to(dev)
        adapter.match_norm(z1_tr[: min(2048, len(z1_tr))], embed_norm_median)

    n_params = sum(p.numel() for p in adapter.parameters())
    bs = int(tcfg["batch_size"])
    epochs = int(tcfg["epochs"])
    ebs = int(tcfg["eval_batch_size"])
    n_tr = z1_tr.size(0)
    spe = max(1, n_tr // bs)
    total = epochs * spe
    opt = torch.optim.AdamW(
        adapter.parameters(),
        lr=float(tcfg["lr"]),
        betas=tuple(float(b) for b in tcfg.get("betas", [0.9, 0.999])),
        weight_decay=float(tcfg.get("weight_decay", 0.01)),
    )
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: lr_factor(s, total, int(tcfg.get("warmup_steps", 100)), float(tcfg.get("min_lr_ratio", 0.01)), "cosine"),
    )
    eval_every = int(tcfg.get("eval_every_steps") or 0) or spe
    clip = float(tcfg.get("grad_clip", 1.0))
    es = tcfg.get("early_stop", {}) or {}
    stopper = EarlyStopper("min", int(es.get("patience", 4)), int(es.get("min_evals", 4)), float(es.get("min_delta", 0.0)))

    ncfg = tcfg.get("capdec_noise", {}) or {}
    noise_prob = float(ncfg.get("prob", 0.75))
    def_min = float(ncfg.get("sigma_min", 0.15))
    def_max = float(ncfg.get("sigma_max", 0.55))
    def_ev = 0.5 * (def_min + def_max)
    if stream_noise is not None:
        s1_min, s1_max, s1_ev = stream_noise[0]
        s2_min, s2_max, s2_ev = stream_noise[1] if stream_noise[1] is not None else stream_noise[0]
    else:
        s1_min, s1_max, s1_ev = def_min, def_max, def_ev
        s2_min, s2_max, s2_ev = def_min, def_max, def_ev

    sdcfg = tcfg.get("stream_dropout", {}) or {}
    drop_mid_p = float(sdcfg.get("drop_mid_prob", 0.0)) if kind == "dual_stream" else 0.0
    drop_high_p = float(sdcfg.get("drop_high_prob", 0.0)) if kind == "dual_stream" else 0.0
    drop_mode = str(sdcfg.get("mode", "mean"))
    mu1 = F.normalize(z1_tr.mean(dim=0, keepdim=True), dim=-1)
    mu2 = F.normalize(z2_tr.mean(dim=0, keepdim=True), dim=-1) if z2_tr is not None else None

    # Fixed noisy validation probe so noisy-val checkpoint selection has zero random jitter
    val_gen = torch.Generator(device="cpu").manual_seed(seed + 313)
    z1_va_noisy = inject_capdec_noise(z1_va, s1_ev, s1_ev, prob=1.0, generator=val_gen)
    z2_va_noisy = inject_capdec_noise(z2_va, s2_ev, s2_ev, prob=1.0, generator=val_gen) if z2_va is not None else None

    def _forward(a, b):
        return adapter(a, b) if kind == "dual_stream" else adapter(a)

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(seed)
    history = []
    step = 0
    t0 = time.time()

    def _eval(ev_idx: int) -> tuple[bool, bool]:
        adapter.eval()
        with torch.no_grad():
            res_clean, _ = eval_soft_loss(lm, _forward(z1_va, z2_va), cap_va, len_va, ebs)
            res_noisy, _ = eval_soft_loss(lm, _forward(z1_va_noisy, z2_va_noisy), cap_va, len_va, ebs)
        select_loss = res_noisy["loss"] if bool(tcfg.get("select_on_noisy_val", True)) else res_clean["loss"]
        improved, stop = stopper.update(ev_idx, select_loss)
        row = {
            "eval": ev_idx,
            "step": step,
            "val_loss_clean": res_clean["loss"],
            "val_loss_noisy": res_noisy["loss"],
            "val_tok_acc_clean": res_clean["tok_acc"],
            "select_loss": select_loss,
            "is_best": int(improved),
            "elapsed_s": round(time.time() - t0, 1),
        }
        history.append(row)
        if improved:
            ck = {
                "kind": kind,
                "adapter": {k: v.detach().cpu() for k, v in adapter.state_dict().items()},
                "out_dim": lm.hidden,
                "step": step,
                "metrics": row,
                "prompt": prompt,
                "capdec_noise": {
                    "prob": noise_prob,
                    "s1": [s1_min, s1_max, s1_ev],
                    "s2": [s2_min, s2_max, s2_ev],
                },
                "stream_dropout": {"drop_mid_prob": drop_mid_p, "drop_high_prob": drop_high_p, "mode": drop_mode},
                "git": git_info(),
            }
            if kind == "dual_stream":
                ck.update({"mid_dim": z1_tr.size(1), "high_dim": z2_tr.size(1),
                           "n_mid_tokens": n_mid_tokens, "n_high_tokens": n_high_tokens})
            else:
                ck.update({"in_dim": z1_tr.size(1), "n_tokens": n_tokens})
            _atomic_save(ck, ckpt_path)
        log.info(
            f"[CapDec:{name}] step {step:5d} | val_clean {res_clean['loss']:.4f} | val_noisy {res_noisy['loss']:.4f} "
            f"| {'BEST' if improved else f'no_gain x{stopper.bad_epochs}'}"
        )
        return improved, stop

    ev = 0
    _eval(ev)
    ev += 1
    stop = False
    for ep in range(1, epochs + 1):
        perm = torch.randperm(n_tr, generator=g).to(dev)
        for bi in range(spe):
            idx = perm[bi * bs : (bi + 1) * bs]
            adapter.train()
            a_in = inject_capdec_noise(z1_tr[idx], s1_min, s1_max, prob=noise_prob)
            b_in = inject_capdec_noise(z2_tr[idx], s2_min, s2_max, prob=noise_prob) if z2_tr is not None else None
            if kind == "dual_stream" and b_in is not None and (drop_mid_p > 0.0 or drop_high_p > 0.0):
                a_in, b_in = apply_stream_dropout(a_in, b_in, mu1, mu2, drop_mid_p, drop_high_p, mode=drop_mode)
            soft = _forward(a_in, b_in)
            nll, _, _ = lm.nll(soft, cap_tr[idx], len_tr[idx])
            loss = nll.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if clip > 0:
                torch.nn.utils.clip_grad_norm_(adapter.parameters(), clip)
            opt.step()
            sched.step()
            step += 1
            if step % eval_every == 0 or step == total:
                _, stop = _eval(ev)
                ev += 1
                if stop:
                    break
        if stop:
            break

    _write_csv(out_dir / f"capdec_{name}_metrics.csv", history)
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    best_adapter = adapter_from_checkpoint(ck).to(dev).eval()
    return best_adapter, {"name": name, "kind": kind, "n_params": n_params, "best": ck["metrics"], "checkpoint": str(ckpt_path)}


def score_captions_clip_from_embeddings(
    text_embs: torch.Tensor,
    img_embs: torch.Tensor,
    csls_k: int = 10,
) -> tuple[dict, dict[str, np.ndarray]]:
    """Compute CLIPScore (text-image cosine) and Caption-to-Image Retrieval Top-5/MRR/CSLS from embeddings."""
    t_u = F.normalize(text_embs.float(), dim=-1)
    v_u = F.normalize(img_embs.float(), dim=-1)
    sim = t_u @ v_u.t()
    diag = sim.diag()
    ranks = (sim > diag.unsqueeze(1)).sum(dim=1) + 1  # 1-indexed
    top5_hit = (ranks <= 5).float()
    rr = 1.0 / ranks.float()

    sim_csls = csls_similarity(sim, k=min(int(csls_k), max(1, sim.size(0) - 1)))
    csls_m = retrieval_metrics_from_sim(sim_csls)
    raw_m = retrieval_metrics_from_sim(sim)

    summary = {
        "clip_cos": float(diag.mean().item()),
        "cap2img_top1": raw_m["top1"],
        "cap2img_top5": raw_m["top5"],
        "cap2img_mrr": raw_m["mrr"],
        "cap2img_csls_top5": csls_m["top5"],
    }
    per_sample = {
        "clip_cos": diag.cpu().numpy().astype(np.float64),
        "cap2img_top5_hit": top5_hit.cpu().numpy().astype(np.float64),
        "cap2img_rr": rr.cpu().numpy().astype(np.float64),
    }
    return summary, per_sample


@torch.no_grad()
def _encode_captions_clip(
    captions_by_group: dict[str, list[str]],
    model_name: str,
    dev: torch.device,
    batch_size: int = 64,
    log=None,
) -> dict[str, torch.Tensor] | None:
    """Encode generated captions for all groups using a cached CLIP text encoder (returns None if unavailable)."""
    try:
        from transformers import CLIPModel, CLIPTokenizer

        dtype = torch.float16 if dev.type == "cuda" else torch.float32
        tok = CLIPTokenizer.from_pretrained(model_name)
        clip_model = CLIPModel.from_pretrained(model_name).to(dev, dtype).eval()
    except Exception as exc:
        if log is not None:
            log.warning(f"Skipping CLIP caption evaluation ({model_name} unavailable): {exc}")
        return None

    out: dict[str, torch.Tensor] = {}
    for gname, caps in captions_by_group.items():
        embs = []
        for s in range(0, len(caps), batch_size):
            batch = [c if isinstance(c, str) and c.strip() else "An image." for c in caps[s : s + batch_size]]
            inp = tok(batch, padding=True, truncation=True, max_length=77, return_tensors="pt").to(dev)
            tout = clip_model.text_model(**inp).pooler_output
            feat = clip_model.text_projection(tout)
            embs.append(F.normalize(feat.float(), dim=-1).cpu())
        out[gname] = torch.cat(embs, dim=0)
    del clip_model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return out


def _score_captions_light(gens: list[str], refs: list[str], concepts: list[str]) -> tuple[dict, pd.DataFrame]:
    """Always-available fast lexical metrics + optional ROUGE/BLEU/METEOR if packages are installed."""
    obj_hits = np.array([float(mentions_concept(g, c)) for g, c in zip(gens, concepts)], dtype=np.float64)
    f1s = np.array([float(unigram_f1(g, r)) for g, r in zip(gens, refs)], dtype=np.float64)
    df = pd.DataFrame({"object_hit": obj_hits, "unigram_f1": f1s})
    out = {
        "object_named": int(obj_hits.sum()),
        "object_rate": float(obj_hits.mean()),
        "unigram_f1": float(f1s.mean()),
        "n_distinct": caption_stats(gens, concepts)["n_distinct"],
    }
    try:
        from .text_eval import score_texts

        tm = score_texts(refs, gens)
        for col in ("rouge1", "rougeL", "bleu1", "bleu4", "meteor"):
            if col in tm.columns:
                df[col] = tm[col].to_numpy(dtype=np.float64)
                out[col] = float(tm[col].mean())
    except Exception:
        pass
    return out, df


def run_gate3_dual_llm(cfg: dict) -> dict:
    """Run Gate 3: CapDec noise-injected adapters + zero-finetune 7-group controlled evaluation (concept val split)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    G3 = cfg["gate3"]
    subject = cfg["subject"]
    tag = str(G3["tag"])
    seed = int(cfg["experiment"]["seed"])
    root = Path(cfg["experiment"]["output_root"])
    g2_root = root / "results" / "exp_nvol" / subject / str(G3["gate2_tag"]) / "gate2"
    g2_summary = load_json(g2_root / "summary.json")
    res_root = root / "results" / "exp_nvol" / subject / tag / "gate3"
    ckpt_root = root / "checkpoints" / "exp_nvol" / subject / tag / "gate3"
    res_root.mkdir(parents=True, exist_ok=True)
    log = get_logger(f"gate3.{tag}", res_root / "gate3.log")
    dump_config(cfg, res_root / "config.yaml")

    # ---- Load split + captions + true visual features (train & unseen-concept val ONLY) ----
    man_tr = pd.read_csv(Path(cfg["paths"]["processed_dir"]) / "manifest_train.csv").sort_values("cond_idx").reset_index(drop=True)
    split = load_json(repo_path(cfg["split"]["split_file"]))
    errs = validate_split(split, len(man_tr), int(cfg["split"]["n_val"]))
    if errs:
        raise ValueError(f"Invalid split: {errs}")
    tr_idx = np.asarray(split["train_idx"], dtype=np.int64)
    va_idx = np.asarray(split["val_idx"], dtype=np.int64)

    cap_cfg = {**cfg, "captions": {"name": G3["captions_name"]}}
    caps_all = load_captions_checked(cap_cfg, "train", man_tr)
    concepts_all = man_tr["concept_name"].to_numpy()
    refs_tr = [caps_all[i] for i in tr_idx]
    refs_va = [caps_all[i] for i in va_idx]
    concepts_va = [str(concepts_all[i]) for i in va_idx]

    Lcfg = G3["llm"]
    dev = pick_device(Lcfg.get("device", "auto"))
    dtype = torch_dtype(Lcfg["dtype"]) if dev.type == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(Lcfg["name"])
    prompt = build_prompt(tok, G3["prompt"])
    t_load = time.time()
    llm = from_pretrained_dtype(AutoModelForCausalLM, Lcfg["name"], dtype).to(dev)
    llm.requires_grad_(False)
    llm.eval()
    lm = CaptionLM(llm, tok, prompt, dev)
    with torch.no_grad():
        embed_norm_median = float(lm.emb.weight.detach().float().norm(dim=-1).median().item())
    log.info(f"Frozen LLM {Lcfg['name']} loaded in {time.time() - t_load:.1f}s on {dev} ({dtype}); hidden={lm.hidden}")

    max_cap_tok = int(G3["prompt"].get("max_caption_tokens", 32))
    cap_tr, len_tr, _ = tokenize_captions(tok, refs_tr, prompt["end_id"], max_cap_tok)
    cap_va, len_va, _ = tokenize_captions(tok, refs_va, prompt["end_id"], max_cap_tok)
    cap_tr, len_tr = cap_tr.to(dev), len_tr.to(dev)
    cap_va, len_va = cap_va.to(dev), len_va.to(dev)

    # Load clean visual features for CapDec training
    mid_feat_name = g2_summary["mid_feature"]
    high_feat_name = g2_summary["high_feature"]
    final_feat_name = g2_summary["final_feature"]

    f_mid = load_named_features(cfg, mid_feat_name, man_tr, part="train")
    f_high = load_named_features(cfg, high_feat_name, man_tr, part="train")
    f_final = load_named_features(cfg, final_feat_name, man_tr, part="train")

    v_mid_tr = F.normalize(torch.from_numpy(np.ascontiguousarray(f_mid[tr_idx])).float(), dim=-1).to(dev)
    v_mid_va = F.normalize(torch.from_numpy(np.ascontiguousarray(f_mid[va_idx])).float(), dim=-1).to(dev)
    v_high_tr = F.normalize(torch.from_numpy(np.ascontiguousarray(f_high[tr_idx])).float(), dim=-1).to(dev)
    v_high_va = F.normalize(torch.from_numpy(np.ascontiguousarray(f_high[va_idx])).float(), dim=-1).to(dev)
    v_fin_tr = F.normalize(torch.from_numpy(np.ascontiguousarray(f_final[tr_idx])).float(), dim=-1).to(dev)
    v_fin_va = F.normalize(torch.from_numpy(np.ascontiguousarray(f_final[va_idx])).float(), dim=-1).to(dev)

    Tcfg = G3["train"]
    n_mid_tok = int(G3.get("n_mid_tokens", 8))
    n_high_tok = int(G3.get("n_high_tokens", 8))
    n_total_tok = n_mid_tok + n_high_tok

    # Resolve calibrated per-stream CapDec spherical noise ranges (backward-compatible with flat sigma_min/max)
    ncfg = Tcfg.get("capdec_noise", {}) or {}
    def_min = float(ncfg.get("sigma_min", 0.15))
    def_max = float(ncfg.get("sigma_max", 0.55))
    mid_s_min = float(ncfg.get("mid_sigma_min", def_min))
    mid_s_max = float(ncfg.get("mid_sigma_max", def_max))
    mid_s_ev = float(ncfg.get("eval_sigma_mid", 0.5 * (mid_s_min + mid_s_max)))
    high_s_min = float(ncfg.get("high_sigma_min", def_min))
    high_s_max = float(ncfg.get("high_sigma_max", def_max))
    high_s_ev = float(ncfg.get("eval_sigma_high", 0.5 * (high_s_min + high_s_max)))
    mid_noise_tuple = (mid_s_min, mid_s_max, mid_s_ev)
    high_noise_tuple = (high_s_min, high_s_max, high_s_ev)

    # ---- Phase 3A: Train CapDec noise-injected adapters strictly on training image features ----
    ad_dual, info_dual = _train_capdec_adapter(
        "dual", "dual_stream", (v_mid_tr, v_high_tr), (v_mid_va, v_high_va),
        cap_tr, len_tr, cap_va, len_va, lm, prompt, embed_norm_median, Tcfg,
        n_total_tok, n_mid_tok, n_high_tok, seed, res_root, ckpt_root / "adapter_dual_best.pt", log,
        stream_noise=(mid_noise_tuple, high_noise_tuple),
    )
    ad_single_final, info_sfin = _train_capdec_adapter(
        "single_final", "linear", (v_fin_tr, None), (v_fin_va, None),
        cap_tr, len_tr, cap_va, len_va, lm, prompt, embed_norm_median, Tcfg,
        n_total_tok, n_mid_tok, n_high_tok, seed, res_root, ckpt_root / "adapter_single_final_best.pt", log,
        stream_noise=(high_noise_tuple, None),
    )
    ad_single_mid, info_smid = _train_capdec_adapter(
        "single_mid", "linear", (v_mid_tr, None), (v_mid_va, None),
        cap_tr, len_tr, cap_va, len_va, lm, prompt, embed_norm_median, Tcfg,
        n_total_tok, n_mid_tok, n_high_tok, seed, res_root, ckpt_root / "adapter_single_mid_best.pt", log,
        stream_noise=(mid_noise_tuple, None),
    )

    # ---- Phase 3B: Zero-finetune evaluation of all controlled groups on unseen-concept val ----
    flow_key = str(G3.get("bridge_vector_key", "flow_m4"))

    def _load_bridge(pair_name: str, key_override: str | None = None) -> torch.Tensor | None:
        pinfo = g2_summary["pairs"].get(pair_name)
        if not pinfo:
            return None
        npz = np.load(pinfo["val_mapped_npz"])
        want = key_override or flow_key
        key = want if want in npz else "flow_1"
        return F.normalize(torch.from_numpy(npz[key]).float(), dim=-1).to(dev)

    e_mid = _load_bridge("early_to_mid")
    l_high = _load_bridge("late_to_high")
    e_high_swap = _load_bridge("early_to_high_swap")
    l_mid_swap = _load_bridge("late_to_mid_swap")
    f_mid_eeg = _load_bridge("full_to_mid")
    f_high_eeg = _load_bridge("full_to_high")
    f_fin_eeg = _load_bridge("full_to_final")
    f_fin_nvol_dual = _load_bridge("full_to_final_nvol_dual")
    use_two_stage = bool(g2_summary.get("use_two_stage_nvol_bridge", False))
    if f_fin_eeg is None:
        f_fin_eeg = f_high_eeg

    perm_va, _ = concept_derangement(concepts_va, seed + 101)
    perm_t = torch.tensor(perm_va, dtype=torch.long, device=dev)

    groups: list[tuple[str, torch.Tensor]] = []
    with torch.no_grad():
        groups.append(("G3-0_upper_image", ad_dual(v_mid_va, v_high_va)))
        if f_fin_eeg is not None:
            groups.append(("G3-1_single_final", ad_single_final(f_fin_eeg)))
        if use_two_stage and f_high_eeg is not None and f_high_eeg is not f_fin_eeg:
            groups.append(("G3-1_final_via_nvol", ad_single_final(f_high_eeg)))
        if f_fin_nvol_dual is not None:
            groups.append(("G3-1_final_via_nvol_dual", ad_single_final(f_fin_nvol_dual)))
        if f_mid_eeg is not None:
            groups.append(("G3-2_single_mid", ad_single_mid(f_mid_eeg)))
        if f_mid_eeg is not None and f_high_eeg is not None:
            groups.append(("G3-3_entangled_dual", ad_dual(f_mid_eeg, f_high_eeg)))
        if e_mid is not None and l_high is not None:
            groups.append(("G3-4_disentangled_dual", ad_dual(e_mid, l_high)))
        if l_mid_swap is not None and e_high_swap is not None:
            groups.append(("G3-5_swapped_control", ad_dual(l_mid_swap, e_high_swap)))
        if e_mid is not None and l_high is not None:
            groups.append(("G3-6_shuffled_control", ad_dual(e_mid[perm_t], l_high[perm_t])))
        # Optional apples-to-apples comparison with alternative Gate 2 bridge outputs (e.g., map_rescaled, recentered)
        for alt_key in (G3.get("extra_bridge_keys") or []):
            alt_em = _load_bridge("early_to_mid", alt_key)
            alt_lh = _load_bridge("late_to_high", alt_key)
            alt_fm = _load_bridge("full_to_mid", alt_key)
            alt_fh = _load_bridge("full_to_high", alt_key)
            if alt_em is not None and alt_lh is not None:
                groups.append((f"G3-4_{alt_key}", ad_dual(alt_em, alt_lh)))
            if alt_fm is not None:
                groups.append((f"G3-2_mid_{alt_key}", ad_single_mid(alt_fm)))
            if use_two_stage and alt_fh is not None:
                groups.append((f"G3-1_final_nvol_{alt_key}", ad_single_final(alt_fh)))

    ebs = int(Tcfg["eval_batch_size"])
    max_new = int(G3.get("max_new_tokens", 24))
    summary_rows = []
    per_group_nll: dict[str, np.ndarray] = {}
    per_group_df: dict[str, pd.DataFrame] = {}
    gens_by_group: dict[str, list[str]] = {}
    wide = {"cond_idx": man_tr["cond_idx"].to_numpy()[va_idx], "concept": concepts_va, "reference": refs_va}

    for gname, soft in groups:
        res, per_nll = eval_soft_loss(lm, soft, cap_va, len_va, ebs)
        nll_per_tok = (per_nll / len_va.float()).cpu().numpy()
        gens = generate_from_soft(lm, soft, max_new, ebs)
        lex, df_g = _score_captions_light(gens, refs_va, concepts_va)
        df_g["nll_per_tok"] = nll_per_tok
        per_group_nll[gname] = nll_per_tok
        per_group_df[gname] = df_g
        gens_by_group[gname] = gens
        wide[f"gen__{gname}"] = gens
        wide[f"nll__{gname}"] = nll_per_tok

        row = {"group": gname, "val_loss": res["loss"], "val_tok_acc": res["tok_acc"], **lex, "example": gens[0]}
        summary_rows.append(row)
        log.info(
            f"[Gate3] {gname:24s} | loss {res['loss']:.4f} | obj {lex['object_named']:3d}/{len(va_idx)} "
            f"({100*lex['object_rate']:4.1f}%) | f1 {lex['unigram_f1']:.3f} | distinct {lex['n_distinct']:3d} | {gens[0]!r}"
        )

    # ---- Optional Phase 3C: Semantic CLIPScore + Caption-to-Image Retrieval Top-5 ----
    clip_cfg = G3.get("clip_eval") or {}
    has_clip = False
    clip_ref_oracle = None
    if bool(clip_cfg.get("enabled", False)):
        clip_model_name = str(clip_cfg.get("model_name", "openai/clip-vit-large-patch14"))
        clip_bs = int(clip_cfg.get("batch_size", 64))
        clip_k = int(clip_cfg.get("csls_k", 10))
        to_encode = {"__ref__": refs_va, **gens_by_group}
        encoded = _encode_captions_clip(to_encode, clip_model_name, dev, batch_size=clip_bs, log=log)
        if encoded is not None:
            has_clip = True
            v_img_cpu = v_fin_va.detach().cpu()
            clip_ref_oracle, _ = score_captions_clip_from_embeddings(encoded["__ref__"], v_img_cpu, csls_k=clip_k)
            log.info(
                f"[Gate3/CLIP] Reference captions oracle | CLIPScore={clip_ref_oracle['clip_cos']:.4f} | "
                f"Cap2Img Top5={100*clip_ref_oracle['cap2img_top5']:.2f}% (CSLS {100*clip_ref_oracle['cap2img_csls_top5']:.2f}%)"
            )
            for row in summary_rows:
                gname = row["group"]
                csum, cper = score_captions_clip_from_embeddings(encoded[gname], v_img_cpu, csls_k=clip_k)
                row.update(csum)
                per_group_df[gname]["clip_cos"] = cper["clip_cos"]
                per_group_df[gname]["cap2img_top5_hit"] = cper["cap2img_top5_hit"]
                per_group_df[gname]["cap2img_rr"] = cper["cap2img_rr"]
                log.info(
                    f"[Gate3/CLIP] {gname:24s} | CLIPScore={csum['clip_cos']:.4f} | "
                    f"Cap2Img Top5={100*csum['cap2img_top5']:.2f}% (CSLS {100*csum['cap2img_csls_top5']:.2f}%) | MRR={csum['cap2img_mrr']:.4f}"
                )

    _write_csv(res_root / "group_metrics.csv", summary_rows)
    pd.DataFrame(wide).to_csv(res_root / "val_captions.csv", index=False)

    # ---- Paired bootstrap comparisons (focusing on Ours vs Single-Final, Entangled, Swapped, Shuffled) ----
    n_boot = int(G3.get("n_boot", 5000))
    paired = {}
    if "G3-4_disentangled_dual" in per_group_df:
        ours = per_group_df["G3-4_disentangled_dual"]
        compare_names = [
            "G3-1_single_final",
            "G3-1_final_via_nvol",
            "G3-1_final_via_nvol_dual",
            "G3-2_single_mid",
            "G3-3_entangled_dual",
            "G3-5_swapped_control",
            "G3-6_shuffled_control",
            *[f"G3-4_{k}" for k in (G3.get("extra_bridge_keys") or [])],
        ]
        for other_name in compare_names:
            if other_name not in per_group_df:
                continue
            oth = per_group_df[other_name]
            comp = {}
            for col in ("nll_per_tok", "object_hit", "unigram_f1", "rouge1", "meteor", "clip_cos", "cap2img_top5_hit"):
                if col in ours.columns and col in oth.columns:
                    comp[col] = paired_bootstrap_diff(ours[col].to_numpy(), oth[col].to_numpy(), n_boot=n_boot, seed=seed)
            paired[f"G3-4_vs_{other_name}"] = comp

    sdcfg = Tcfg.get("stream_dropout", {}) or {}
    sd_note = (
        f" Stream Dropout: drop_high={sdcfg.get('drop_high_prob', 0.0)}, drop_mid={sdcfg.get('drop_mid_prob', 0.0)} ({sdcfg.get('mode', 'mean')})."
        if (float(sdcfg.get("drop_high_prob", 0.0)) > 0 or float(sdcfg.get("drop_mid_prob", 0.0)) > 0)
        else ""
    )
    clip_note = (
        f" Reference caption CLIP oracle: CLIPScore={clip_ref_oracle['clip_cos']:.4f}, Cap2Img Top-5={100*clip_ref_oracle['cap2img_top5']:.2f}%."
        if clip_ref_oracle is not None
        else ""
    )
    hdr_clip = " CLIPScore | Cap2Img Top-5 (CSLS) |" if has_clip else ""
    sep_clip = "---:|---:|" if has_clip else ""
    lines = [
        f"# Gate 3 — Dual-Stream Structured Visual Tokens → Frozen LLM (`{tag}`, `{subject}`)",
        "",
        f"Zero EEG fine-tuning of adapters. CapDec spherical noise-injected picture adapters (`n_tokens={n_total_tok}` = {n_mid_tok} mid + {n_high_tok} high).{sd_note}{clip_note} "
        f"Evaluated strictly on 740 unseen-concept validation samples.",
        "",
        "## 1. Controlled Multi-Group Comparison",
        "",
        f"| Group | Val NLL ↓ | Tok Acc | Object Named | Unigram F1 |{hdr_clip} Distinct | Example |",
        f"|---|---:|---:|---:|---:|{sep_clip}---:|---|",
    ]
    for r in summary_rows:
        c_cell = (
            f" {r['clip_cos']:.4f} | {100*r['cap2img_top5']:.2f}% ({100*r['cap2img_csls_top5']:.2f}%) |"
            if has_clip and "clip_cos" in r
            else ""
        )
        lines.append(
            f"| `{r['group']}` | {r['val_loss']:.4f} | {100*r['val_tok_acc']:.1f}% | "
            f"{r['object_named']} / {len(va_idx)} ({100*r['object_rate']:.1f}%) | {r['unigram_f1']:.3f} |{c_cell} "
            f"{r['n_distinct']} | {r['example']} |"
        )
    if paired:
        p_hdr_clip = " ΔCLIPScore | ΔCap2Img Top-5 |" if has_clip else ""
        p_sep_clip = "---|---|" if has_clip else ""
        lines += [
            "",
            "## 2. Paired Bootstrap Differences (G3-4 Disentangled-Dual − Comparison, 95% CI)",
            "",
            f"| Comparison | ΔNLL (neg = better) | ΔObject Rate | ΔUnigram F1 |{p_hdr_clip}",
            f"|---|---|---|---|{p_sep_clip}",
        ]
        for cname, comp in paired.items():
            dn = comp["nll_per_tok"]
            do = comp["object_hit"]
            df1 = comp["unigram_f1"]
            pc = ""
            if has_clip and "clip_cos" in comp and "cap2img_top5_hit" in comp:
                dc = comp["clip_cos"]
                dt5 = comp["cap2img_top5_hit"]
                pc = (
                    f" {dc['mean_diff']:+.4f} [{dc['ci95'][0]:+.4f}, {dc['ci95'][1]:+.4f}] | "
                    f"{100*dt5['mean_diff']:+.2f} pts [{100*dt5['ci95'][0]:+.2f}, {100*dt5['ci95'][1]:+.2f}] |"
                )
            lines.append(
                f"| `{cname}` | {dn['mean_diff']:+.4f} [{dn['ci95'][0]:+.4f}, {dn['ci95'][1]:+.4f}] | "
                f"{100*do['mean_diff']:+.2f} pts [{100*do['ci95'][0]:+.2f}, {100*do['ci95'][1]:+.2f}] | "
                f"{df1['mean_diff']:+.4f} [{df1['ci95'][0]:+.4f}, {df1['ci95'][1]:+.4f}] |{pc}"
            )

    (res_root / "gate3_report.md").write_text("\n".join(lines) + "\n")
    summary = {
        "tag": tag,
        "subject": subject,
        "gate2_tag": str(G3["gate2_tag"]),
        "adapters": {"dual": info_dual, "single_final": info_sfin, "single_mid": info_smid},
        "clip_ref_oracle": clip_ref_oracle,
        "groups": summary_rows,
        "paired_bootstrap": paired,
        "git": git_info(),
        "finished": now_str(),
    }
    save_json(summary, res_root / "summary.json")
    log.info(f"Gate 3 complete -> {res_root / 'gate3_report.md'}")
    return summary


# ----------------------------------------------------------------------------------------------------------
# Gate 4: Causal Token Masking & Attribute/Relation Double Dissociation
# ----------------------------------------------------------------------------------------------------------
@torch.no_grad()
def run_causal_token_masking(
    adapter: DualStreamAdapter,
    lm: CaptionLM,
    z_mid: torch.Tensor,
    z_high: torch.Tensor,
    mean_mid: torch.Tensor,
    mean_high: torch.Tensor,
    max_new_tokens: int = 24,
    batch_size: int = 32,
) -> dict[str, list[str]]:
    """Generate captions under Full (G3-4), Mask-Early/Mid (Mid -> mean), and Mask-Late/High (High -> mean)."""
    adapter.eval()
    n = z_mid.size(0)
    mu_m = F.normalize(mean_mid.reshape(1, -1), dim=-1).expand(n, -1).to(z_mid.device, z_mid.dtype)
    mu_h = F.normalize(mean_high.reshape(1, -1), dim=-1).expand(n, -1).to(z_high.device, z_high.dtype)
    return {
        "full": generate_from_soft(lm, adapter(z_mid, z_high), max_new_tokens, batch_size),
        "mask_early_mid": generate_from_soft(lm, adapter(mu_m, z_high), max_new_tokens, batch_size),
        "mask_late_high": generate_from_soft(lm, adapter(z_mid, mu_h), max_new_tokens, batch_size),
    }
