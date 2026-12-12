"""Step 0 of the EEG-alignment work: can the picture-vector adapter read today's EEG vectors? (no training)

The adapter of a picture-vector-only tag (stage 6, e.g. `v3s_img_k16`) was trained on CLIP picture vectors. Here the
existing, frozen EEG models (stage 4) produce their 768-d vectors for the **validation** pictures, and those vectors
are handed to that adapter in several forms:

    raw                  the EEG vector as it is
    recentered_a<α>      mean picture vector + α × (typical distance of a picture vector from that mean) × direction in
                         which the EEG vector deviates from the mean EEG vector
    knn<k>               average of the k training picture vectors most similar to the EEG vector (real picture
                         vectors, so they lie where the adapter expects its input)
    ..._xc               the same, but training pictures of the validation picture's own concept are removed from the
                         pool — this imitates the test split, whose concepts never occur in training
    ..._rescaled         after averaging, the distance from the mean picture vector is restored to the typical value

Reference rows: the true picture vector, the mean picture vector, the picture vector of another picture, and two
oracles that use the true picture to pick the neighbour (`oracle_knn1`, `oracle_knn1_xc`) — what retrieval could give
at best.

Nothing is trained and the test split is not read. Everything is measured on the 740 validation pictures.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .caption_utils import caption_stats, concept_derangement, mentions_concept, unigram_f1
from .data.captions import load_captions_checked
from .data.datasets import load_alignment_data
from .hf_utils import from_pretrained_dtype, pick_device, torch_dtype
from .models import EEGAligner, adapter_from_checkpoint
from .train_adapter import CaptionLM, build_prompt, eval_loss, generate_all, tokenize_captions
from .utils import get_logger, git_info, now_str, save_json

ROUTE_LABEL = {"contrastive": "A", "mse": "B"}


def knn_average(z: torch.Tensor, pool: torch.Tensor, k: int, exclude: torch.Tensor | None = None):
    """Mean of the k pool vectors with the highest cosine similarity to each row of z.

    z (N, D) and pool (M, D) are unit length. `exclude` (N, M) bool marks pool rows a query may not use.
    Returns (mean vectors (N, D), not normalised; indices (N, k))."""
    sim = z @ pool.T
    if exclude is not None:
        sim = sim.masked_fill(exclude, -2.0)
        k = min(k, int((~exclude).sum(1).min()))                    # never reach into the excluded rows
    idx = sim.topk(min(k, pool.shape[0]), dim=1).indices
    return pool[idx].mean(dim=1), idx


def rescale_around(v: torch.Tensor, mu: torch.Tensor, radius: float) -> torch.Tensor:
    """Keep the direction in which v deviates from mu, set the size of the deviation to `radius`, renormalise."""
    return F.normalize(mu + radius * F.normalize(v - mu, dim=-1), dim=-1)


def geometry(v: torch.Tensor, x_true: torch.Tensor) -> dict:
    """How the vectors relate to the true picture vectors (all unit length)."""
    cos = (v * x_true).sum(-1)
    return {"cos_to_true_picture": float(cos.mean()), "mean_vector_length": float(v.mean(0).norm())}


def eeg_outputs(model: EEGAligner, eeg: np.ndarray, dev: torch.device, batch_size: int = 512):
    """(unit-length retrieval embeddings, predictions of the mapping head or None), eval mode."""
    model.eval()
    zs, rs = [], []
    for s in range(0, len(eeg), batch_size):
        x = torch.from_numpy(np.ascontiguousarray(eeg[s: s + batch_size], dtype=np.float32)).to(dev)
        if model.map_head is not None:
            z, r = model.embed_both(x)
            rs.append(r.float())
        else:
            z = model.embed(x)
        zs.append(z.float())
    return torch.cat(zs), (torch.cat(rs) if rs else None)


@torch.no_grad()
def run_interface_diagnosis(cfg: dict, adapter_tag: str, generate: bool = True, eeg_runs: list[str] | None = None,
                            label: str | None = None) -> int:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    A = cfg["adapter"]
    E, L = A["eval"], A["llm"]
    subject, seed = cfg["subject"], int(cfg["experiment"]["seed"])
    root = Path(cfg["experiment"]["output_root"])
    eeg_tag = A.get("eeg_tag") or cfg["experiment"]["tag"]
    if eeg_runs and not label:
        raise ValueError("--eeg-runs needs --label (name of the output folder)")
    out = root / "results" / "diag" / subject / f"interface_{adapter_tag}__eeg_{label or eeg_tag}"
    out.mkdir(parents=True, exist_ok=True)
    log = get_logger("diag_interface", out / "diagnose.log")

    ad = json.loads((root / "results" / "stage6" / subject / adapter_tag / "adapters.json").read_text())
    if not ad.get("image_adapter"):
        log.info(f"tag {adapter_tag} has no picture-vector adapter")
        return 1
    cfg["captions"]["name"] = ad["captions"]["name"]                    # the captions this adapter learned from
    if eeg_runs:                                                        # named stage-4 runs instead of the selected ones
        selected = {}
        for run in eeg_runs:
            sm = json.loads((root / "results" / "stage4" / subject / run / "summary.json").read_text())
            selected[run] = {"name": run, "checkpoint_best": sm["checkpoint_best"]}
    else:
        selected = json.loads((root / "results" / "stage4" / subject / f"selected_{eeg_tag}.json").read_text())["selected"]

    dev = pick_device(L.get("device", "auto"))
    dtype = torch_dtype(L["dtype"]) if dev.type == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(L["name"])
    prompt = build_prompt(tok, A["prompt"])
    for k in ("rendered", "pre_ids", "post_ids", "end_id"):
        if prompt[k] != ad["prompt"][k]:
            raise ValueError(f"prompt differs from the one tag {adapter_tag} was trained with ({k})")

    # ---- data: training + validation only ----
    data = load_alignment_data(cfg)
    (eeg_tr, feat_tr, tr_idx), (eeg_va, feat_va, va_idx) = data["train"], data["val"]
    man = pd.read_csv(Path(cfg["paths"]["processed_dir"]) / "manifest_train.csv").sort_values("cond_idx").reset_index(drop=True)
    caps = load_captions_checked(cfg, "train", man)
    concepts_all = man["concept_name"].to_numpy()
    c_tr, c_va = concepts_all[tr_idx], concepts_all[va_idx]
    refs_va = [caps[i] for i in va_idx]
    n_va = len(va_idx)
    held = set((ad.get("holdout_concepts") or {}).get("concepts", []))
    va_heldout = np.asarray([c in held for c in c_va])                 # the adapter never saw these concepts
    keep_tr = ~np.isin(c_tr, sorted(held)) if held else np.ones(len(c_tr), bool)

    x_tr = F.normalize(torch.from_numpy(np.ascontiguousarray(feat_tr)).float(), dim=-1).to(dev)
    x_va = F.normalize(torch.from_numpy(np.ascontiguousarray(feat_va)).float(), dim=-1).to(dev)
    mu = x_tr[torch.from_numpy(keep_tr).to(dev)].mean(0, keepdim=True)  # mean picture vector the adapter was trained around
    radius = float((x_tr - mu).norm(dim=-1).mean())
    pair_cos = float((x_va @ x_va.T).fill_diagonal_(0).sum() / (n_va * (n_va - 1)))
    log.info(f"picture vectors: length of the mean vector {float(mu.norm()):.3f}; typical distance from it {radius:.3f}; "
             f"cosine between two different validation pictures {pair_cos:.3f}; cosine picture–mean "
             f"{float((x_va @ F.normalize(mu, dim=-1).T).mean()):.3f}")
    # pool row j may not serve query i when they show the same concept (imitates unseen concepts)
    codes = {c: i for i, c in enumerate(sorted(set(concepts_all.tolist())))}
    same_concept = (torch.tensor([codes[c] for c in c_va], device=dev)[:, None]
                    == torch.tensor([codes[c] for c in c_tr], device=dev)[None, :])
    perm, _ = concept_derangement(c_va.tolist(), int(E.get("control_seed", seed)))
    perm = torch.from_numpy(np.asarray(perm)).to(dev)

    variants: dict[str, torch.Tensor] = {
        "image": x_va,
        "image_mean": F.normalize(mu, dim=-1).expand(n_va, -1),
        "image_shuffled": x_va[perm],
        "oracle_knn1": F.normalize(knn_average(x_va, x_tr, 1)[0], dim=-1),
        "oracle_knn1_xc": F.normalize(knn_average(x_va, x_tr, 1, same_concept)[0], dim=-1),
    }
    retrieval = {}
    for route, sel in selected.items():
        r = ROUTE_LABEL.get(route, route)
        ckpt = torch.load(Path(sel["checkpoint_best"]), map_location=dev, weights_only=False)
        model = EEGAligner.from_config(ckpt["config"]["model"]).to(dev)
        model.load_state_dict(ckpt["model"])
        (z_tr, _), (z_va, r_va) = eeg_outputs(model, eeg_tr, dev), eeg_outputs(model, eeg_va, dev)
        z_bar = z_tr.mean(0, keepdim=True)
        sim_va = z_va @ x_va.T
        rank = (sim_va > sim_va.diag()[:, None]).sum(1)
        top = (z_va @ x_tr.T).topk(5, dim=1).indices.cpu().numpy()
        top_xc = (z_va @ x_tr.T).masked_fill(same_concept, -2.0).topk(1, dim=1).indices[:, 0]
        retrieval[r] = {
            "run": sel["name"], "val_top1_of_740": float((rank == 0).float().mean()), "val_top5_of_740": float((rank < 5).float().mean()),
            "cos_eeg_to_true_picture": float(sim_va.diag().mean()), "eeg_mean_vector_length": float(z_va.mean(0).norm()),
            "nearest_training_picture_same_concept": float(np.mean(c_tr[top[:, 0]] == c_va)),
            "same_concept_among_5_nearest": float(np.mean((c_tr[top] == c_va[:, None]).any(1))),
            "picture_cos_true_vs_nearest_other_concept": float((x_tr[top_xc] * x_va).sum(-1).mean()),
        }
        log.info(f"route {r} ({sel['name']}): {retrieval[r]}")
        variants[f"{r}_raw"] = z_va
        alphas = (0.5, 1.0) if r == "A" else (1.0,)
        for a in alphas:
            variants[f"{r}_recentered_a{a}"] = F.normalize(mu + a * radius * F.normalize(z_va - z_bar, dim=-1), dim=-1)
        ks = (1, 5, 20) if r == "A" else (5,)
        for k in ks:
            variants[f"{r}_knn{k}"] = F.normalize(knn_average(z_va, x_tr, k)[0], dim=-1)
            avg_xc = knn_average(z_va, x_tr, k, same_concept)[0]
            variants[f"{r}_knn{k}_xc"] = F.normalize(avg_xc, dim=-1)
            if k > 1:
                variants[f"{r}_knn{k}_xc_rescaled"] = rescale_around(avg_xc, mu, radius)
        if r == "A":
            for k in (5, 20):
                variants[f"{r}_knn{k}_rescaled"] = rescale_around(knn_average(z_va, x_tr, k)[0], mu, radius)
        if r_va is not None:                                            # model with a separate mapping head
            rr = x_va - model.pic_mean
            retrieval[r].update({
                "map_direction_cos": float(F.cosine_similarity(r_va, rr, dim=-1).mean()),
                "map_prediction_size": float(r_va.norm(dim=-1).mean() / model.pic_radius),
                "map_rel_mse": float(((r_va - rr) ** 2).sum(-1).mean() / model.pic_radius ** 2)})
            variants[f"{r}_mapped_plain"] = model.to_picture_space(r_va, None)
            for a in (0.5, 1.0):
                variants[f"{r}_mapped_a{a}"] = model.to_picture_space(r_va, a)
            q = variants[f"{r}_mapped_a1.0"]
            variants[f"{r}_mapped_knn5"] = F.normalize(knn_average(q, x_tr, 5)[0], dim=-1)
            avg_xc = knn_average(q, x_tr, 5, same_concept)[0]
            variants[f"{r}_mapped_knn5_xc"] = F.normalize(avg_xc, dim=-1)
            variants[f"{r}_mapped_knn5_xc_rescaled"] = rescale_around(avg_xc, mu, radius)
        del model

    # ---- frozen LLM + the picture-vector adapter ----
    t0 = time.time()
    llm = from_pretrained_dtype(AutoModelForCausalLM, L["name"], dtype).to(dev)
    llm.requires_grad_(False)
    llm.eval()
    lm = CaptionLM(llm, tok, prompt, dev)
    ack = torch.load(Path(ad["image_adapter"]["checkpoint_best"]), map_location=dev, weights_only=False)
    adapter = adapter_from_checkpoint(ack).to(dev)
    adapter.eval()
    cap_va, len_va, _ = tokenize_captions(tok, refs_va, prompt["end_id"], int(A["prompt"]["max_caption_tokens"]))
    cap_va, len_va = cap_va.to(dev), len_va.to(dev)
    ebs, max_new = int(E["batch_size"]), int(E["max_new_tokens"])
    log.info(f"LLM loaded in {time.time() - t0:.0f}s; adapter {ad['image_adapter']['name']} of tag {adapter_tag} "
             f"({adapter.n_tokens} soft-prompt vectors); {len(variants)} input variants; generate captions: {generate}")

    seen = ~va_heldout
    rows, wide = [], {"cond_idx": man["cond_idx"].to_numpy()[va_idx], "concept": c_va, "concept_heldout": va_heldout.astype(int),
                      "reference": refs_va}
    for name, v in variants.items():
        v = v.contiguous()
        res, per = eval_loss(lm, adapter, v, cap_va, len_va, ebs)
        row = {"variant": name, "loss": res["loss"], "tok_acc": res["tok_acc"], **geometry(v, x_va)}
        wide[f"nll_per_tok__{name}"] = per.cpu().numpy() / len_va.cpu().numpy()
        if generate:
            gens = generate_all(lm, adapter, v, max_new, ebs)
            hit = np.asarray([mentions_concept(g, c) for g, c in zip(gens, c_va)])
            st = caption_stats(gens, c_va.tolist())
            row.update({"object_named": int(hit.sum()), "object_rate": float(hit.mean()),
                        "object_rate_seen_concepts": float(hit[seen].mean()), "n_distinct": st["n_distinct"],
                        "f1_mean": float(np.mean([unigram_f1(g, r_) for g, r_ in zip(gens, refs_va)])),
                        "example": gens[0]})
            wide[f"gen__{name}"] = gens
        rows.append(row)
        log.info(f"{name:28s} loss {row['loss']:.4f} | cos to true picture {row['cos_to_true_picture']:.3f} | "
                 + (f"object named {row['object_named']} of {n_va} | {row['example']!r}" if generate else ""))
    table = pd.DataFrame(rows)
    table.to_csv(out / "variants.csv", index=False)
    pd.DataFrame(wide).to_csv(out / "val_captions.csv", index=False)
    np.savez_compressed(out / "vectors.npz", **{k: v.float().cpu().numpy() for k, v in variants.items()})

    L_ = [f"# Can the picture-vector adapter read the EEG vectors? `{adapter_tag}` × EEG models `{eeg_tag}` ({subject})", "",
          f"No training. {n_va} validation pictures (new pictures; {int(va_heldout.sum())} of them show a concept the adapter never "
          f"saw). Reference captions `{cfg['captions']['name']}`. The test split is not used.", "",
          f"Picture vectors: two different pictures have cosine {pair_cos:.2f} on average; the mean picture vector has length "
          f"{float(mu.norm()):.2f} and a picture vector lies {radius:.2f} away from it.", "",
          "| input to the adapter | caption loss | cosine to the true picture vector | object named | on seen concepts | distinct captions |",
          "|---|---|---|---|---|---|"]
    for r_ in rows:
        obj = f"{r_['object_named']} / {n_va} | {100 * r_['object_rate_seen_concepts']:.1f}% | {r_['n_distinct']}" if generate else "– | – | –"
        L_.append(f"| `{r_['variant']}` | {r_['loss']:.3f} | {r_['cos_to_true_picture']:.3f} | {obj} |")
    L_ += ["", "## EEG models on the validation pictures", "",
           "| route | Top-1 / Top-5 of 740 | cosine EEG–true picture | nearest training picture has the same concept | same concept among the 5 nearest | "
           "picture cosine: true vs nearest picture of another concept |", "|---|---|---|---|---|---|"]
    for r, q in retrieval.items():
        L_.append(f"| {r} | {100 * q['val_top1_of_740']:.1f}% / {100 * q['val_top5_of_740']:.1f}% | {q['cos_eeg_to_true_picture']:.3f} | "
                  f"{100 * q['nearest_training_picture_same_concept']:.1f}% | {100 * q['same_concept_among_5_nearest']:.1f}% | "
                  f"{q['picture_cos_true_vs_nearest_other_concept']:.3f} |")
    L_ += ["", "- `raw`: the EEG vector as it is. `recentered_a<α>`: mean picture vector + α × typical distance × direction of the EEG "
               "vector's deviation from the mean EEG vector.",
           "- `knn<k>`: average of the k training picture vectors most similar to the EEG vector. `_xc`: training pictures of the same "
           "concept are not allowed (imitates unseen concepts). `_rescaled`: distance from the mean picture vector restored after averaging.",
           "- `mapped_*` (only for EEG models with a separate mapping head): the head's prediction placed in picture space — `plain`: "
           "mean picture vector + prediction as it is; `a<α>`: only the direction of the prediction, α × typical distance from the mean.",
           "- `oracle_*`: the neighbour is chosen with the true picture vector instead of the EEG vector — the best retrieval could do.",
           "- **object named**: the caption contains the object name as a whole word. **caption loss**: cross-entropy per token of the "
           "reference caption, lower is better.", ""]
    (out / "table.md").write_text("\n".join(L_))
    save_json({"adapter_tag": adapter_tag, "eeg_tag": eeg_tag, "subject": subject, "n_val": n_va, "captions": cfg["captions"]["name"],
               "n_val_heldout_concepts": int(va_heldout.sum()), "picture_geometry": {"mean_vector_length": float(mu.norm()),
               "typical_distance_from_mean": radius, "cos_two_pictures": pair_cos}, "retrieval": retrieval, "variants": rows,
               "git": git_info(), "finished": now_str()}, out / "summary.json")
    log.info("\n" + "\n".join(L_))
    log.info(f"files -> {out}")
    return 0
