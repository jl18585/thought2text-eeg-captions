"""Alignment objectives. Both take UNIT-NORMALIZED EEG (z_e) and CLIP (z_v) vectors of shape (B, D)."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def symmetric_contrastive_loss(z_e: torch.Tensor, z_v: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    """Route A. S_ij = z_e_i . z_v_j / tau ; L = 0.5 * (CE(rows) + CE(cols)), diagonal = positive pair."""
    logits = z_e @ z_v.t() / temperature
    labels = torch.arange(z_e.size(0), device=z_e.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))


def paired_mse_loss(z_e: torch.Tensor, z_v: torch.Tensor) -> torch.Tensor:
    """Route B. Element-wise MSE between paired vectors (= (2 - 2cos) / D for unit vectors)."""
    return F.mse_loss(z_e, z_v)


def mapping_loss(r_hat: torch.Tensor, r: torch.Tensor, radius: float, kind: str = "mse_cos") -> tuple[torch.Tensor, dict]:
    """Loss of the mapping head. r = picture vector − mean picture vector, r_hat = its prediction.

    rel_mse: squared distance ||r_hat − r||² divided by radius² (radius = typical ||r||). 1.0 is what "always
             predict the mean picture vector" (r_hat = 0) gets, 0 is perfect.
    cos:     cosine between r_hat and r — the direction only, independent of how large the prediction is.
    kind: "mse" | "cos" | "mse_cos" (rel_mse + (1 − cos)).
    """
    rel_mse = ((r_hat - r) ** 2).sum(-1).mean() / (radius ** 2)
    cos = F.cosine_similarity(r_hat, r, dim=-1).mean()
    parts = {"map_rel_mse": float(rel_mse.detach()), "map_cos": float(cos.detach())}
    if kind == "mse":
        return rel_mse, parts
    if kind == "cos":
        return 1.0 - cos, parts
    if kind == "mse_cos":
        return rel_mse + (1.0 - cos), parts
    raise ValueError(f"Unknown mapping loss: {kind}")


def compute_loss(route: str, z_e: torch.Tensor, z_v: torch.Tensor, temperature: float) -> torch.Tensor:
    if route in ("contrastive", "dual"):          # dual: this is the retrieval head's part; see mapping_loss
        return symmetric_contrastive_loss(z_e, z_v, temperature)
    if route == "mse":
        return paired_mse_loss(z_e, z_v)
    raise ValueError(f"Unknown route: {route}")


@torch.no_grad()
def retrieval_ranks(z_e: torch.Tensor, z_v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """N-way retrieval. Returns (rank, sim): rank[i] = position (1 = best) of the true image i among all
    N candidates for EEG i; sim = N x N cosine similarity matrix (rows = EEG, columns = images)."""
    sim = z_e @ z_v.t()
    rank = (sim > sim.diag().unsqueeze(1)).sum(dim=1) + 1
    return rank, sim


@torch.no_grad()
def retrieval_metrics(z_e: torch.Tensor, z_v: torch.Tensor, ks=(1, 3, 5, 10)) -> dict:
    """Top-k accuracy plus rank statistics that use every sample (less noisy than top-k)."""
    rank, _ = retrieval_ranks(z_e, z_v)
    r = rank.float()
    out = {f"top{k}": float((rank <= k).float().mean()) for k in ks}
    out["mrr"] = float((1.0 / r).mean())          # mean reciprocal rank
    out["median_rank"] = float(r.median())
    out["mean_rank"] = float(r.mean())
    return out


@torch.no_grad()
def embedding_stats(z: torch.Tensor) -> dict:
    """Spread of a set of unit vectors.

    emb_mean_norm: norm of the mean vector (1 = all vectors identical, ~0 = spread out).
    pair_cos:      mean cosine similarity between different vectors.
    """
    n = z.size(0)
    s = z.sum(dim=0)
    pair = float((s @ s - n) / (n * (n - 1))) if n > 1 else float("nan")
    return {"emb_mean_norm": float(s.norm() / n), "pair_cos": pair}


@torch.no_grad()
def topk_retrieval(z_e: torch.Tensor, z_v: torch.Tensor, ks=(1, 3, 5)) -> dict:
    """N-way retrieval: for EEG i, rank all N candidate images; correct if image i is within top-k."""
    rank, _ = retrieval_ranks(z_e, z_v)
    return {f"top{k}": float((rank <= k).float().mean()) for k in ks}


def soft_contrastive_loss(
    z_e: torch.Tensor,
    z_v: torch.Tensor,
    temperature: float | torch.Tensor = 0.07,
    beta: float = 0.3,
    soft_temp: float = 0.07,
    rel_weight: float = 0.1,
) -> torch.Tensor:
    """Soft-target symmetric contrastive loss (NeuroCLIP / SoftCLIP style).

    Relaxes one-hot InfoNCE targets using intra-modal visual similarity P_II = softmax(z_v z_v^T / soft_temp),
    avoiding harsh penalties against semantically related or same-concept images within a batch.
    When beta == 0 and rel_weight == 0, reduces to standard symmetric InfoNCE.
    """
    b = z_e.size(0)
    logits = (z_e @ z_v.t()) / temperature
    log_p_ei = F.log_softmax(logits, dim=-1)
    log_p_ie = F.log_softmax(logits.t(), dim=-1)

    with torch.no_grad():
        eye = torch.eye(b, device=z_e.device, dtype=z_e.dtype)
        p_vv = F.softmax((z_v @ z_v.t()) / soft_temp, dim=-1)
        t_soft = (1.0 - beta) * eye + beta * p_vv
        t_soft = t_soft / t_soft.sum(dim=-1, keepdim=True)

    loss_soft = -0.5 * ((t_soft * log_p_ei).sum(dim=-1).mean() + (t_soft * log_p_ie).sum(dim=-1).mean())
    if rel_weight <= 0.0 or b <= 2:
        return loss_soft

    # Relation-aware regularization on off-diagonal negatives (matches visual neighborhood structure)
    off = ~torch.eye(b, dtype=torch.bool, device=z_e.device)
    with torch.no_grad():
        neg_vv = F.softmax((z_v @ z_v.t()).masked_fill(~off, -1e9) / soft_temp, dim=-1)
    neg_log_ei = F.log_softmax(logits.masked_fill(~off, -1e9), dim=-1)
    neg_log_ie = F.log_softmax(logits.t().masked_fill(~off, -1e9), dim=-1)
    loss_rel = -0.5 * ((neg_vv * neg_log_ei).sum(dim=-1).mean() + (neg_vv * neg_log_ie).sum(dim=-1).mean())
    return loss_soft + float(rel_weight) * loss_rel


@torch.no_grad()
def csls_similarity(sim: torch.Tensor, k: int = 10) -> torch.Tensor:
    """Cross-domain Similarity Local Scaling: 2*S_ij - r_E(i) - r_I(j) to mitigate hubness."""
    n_q, n_c = sim.shape
    kq = min(int(k), n_c)
    kc = min(int(k), n_q)
    r_e = sim.topk(kq, dim=1).values.mean(dim=1, keepdim=True)
    r_i = sim.topk(kc, dim=0).values.mean(dim=0, keepdim=True)
    return 2.0 * sim - r_e - r_i


@torch.no_grad()
def hubness_gini(sim: torch.Tensor, k: int = 5) -> float:
    """Gini coefficient of how often each gallery candidate appears in top-k neighbors (0 = uniform, 1 = severe hub)."""
    n_c = sim.shape[1]
    kk = min(int(k), n_c)
    top_idx = sim.topk(kk, dim=1).indices.reshape(-1)
    counts = torch.bincount(top_idx, minlength=n_c).float()
    total = float(counts.sum().item())
    if total <= 0 or n_c <= 1:
        return 0.0
    sorted_c, _ = torch.sort(counts)
    i = torch.arange(1, n_c + 1, device=sim.device, dtype=torch.float32)
    return float(((2.0 * i - n_c - 1.0) * sorted_c).sum().item() / (n_c * total))


@torch.no_grad()
def retrieval_metrics_from_sim(sim: torch.Tensor, ks=(1, 3, 5, 10)) -> dict:
    """Compute N-way retrieval metrics from a square (N, N) similarity matrix (diagonal = ground truth)."""
    rank = (sim > sim.diag().unsqueeze(1)).sum(dim=1) + 1
    r = rank.float()
    out = {f"top{k}": float((rank <= k).float().mean()) for k in ks}
    out["mrr"] = float((1.0 / r).mean())
    out["median_rank"] = float(r.median())
    out["mean_rank"] = float(r.mean())
    return out

