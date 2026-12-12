"""Picture-level contrastive term for Stage 1, its weight calibration, and EEG-to-picture retrieval diagnostics.

Stage 1 trains ChannelNet with `0.5 * CE(object) + 0.5 * MSE(z, v)`. This module adds an optional third term:

    InfoNCE_i = -log( exp(cos(z_i, v_i) / tau) / sum_{j in C_i} exp(cos(z_i, v_j) / tau) )

`v_j` come from a frozen bank with one row per training picture (`ImageBank`), so two trials of the same
picture share one positive and a picture is never its own negative. `C_i` is every training picture
(`global`) or the training pictures of the trial's class (`same_class`). MSE and the classifier keep using
the raw `z`; normalisation happens only inside this term.
"""
from __future__ import annotations

from collections import defaultdict
import copy
import math
import random
from typing import Any, Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

MODES = ("global", "same_class")


class ImageBank:
    """Frozen candidate set: one row per picture id, with the picture's class and unit-length vector."""

    def __init__(self, image_ids: Sequence[int], labels: Sequence[int], vectors: torch.Tensor):
        ids = [int(i) for i in image_ids]
        if len(set(ids)) != len(ids):
            raise ValueError("ImageBank needs one row per picture id")
        if len(ids) != len(labels) or len(ids) != int(vectors.shape[0]):
            raise ValueError("ids, labels and vectors must have the same length")
        self.image_ids = ids
        self.row_of = {i: r for r, i in enumerate(ids)}
        self.labels = torch.as_tensor([int(x) for x in labels], dtype=torch.long)
        self.raw = vectors.detach().float().clone()
        self.unit = F.normalize(self.raw, dim=-1)
        self.raw.requires_grad_(False)
        self.unit.requires_grad_(False)

    @classmethod
    def from_trials(cls, image_ids: Iterable[int], labels: Iterable[int], clip_embeddings: torch.Tensor) -> "ImageBank":
        """De-duplicate trials by picture id (sorted); every trial of a picture must carry the same class."""
        label_of: dict[int, int] = {}
        for i, lab in zip(image_ids, labels):
            i, lab = int(i), int(lab)
            if label_of.setdefault(i, lab) != lab:
                raise ValueError(f"picture {i} appears with two classes")
        ids = sorted(label_of)
        return cls(ids, [label_of[i] for i in ids], clip_embeddings[ids])

    @classmethod
    def from_dataset(cls, dataset) -> "ImageBank":
        recs = dataset.raw.records
        return cls.from_trials((recs[i]["image"] for i in dataset.indices), (recs[i]["label"] for i in dataset.indices),
                               dataset.clip_embeddings)

    def __len__(self) -> int:
        return len(self.image_ids)

    def to(self, device) -> "ImageBank":
        self.labels, self.raw, self.unit = self.labels.to(device), self.raw.to(device), self.unit.to(device)
        return self

    def rows(self, image_ids) -> torch.Tensor:
        ids = image_ids.tolist() if torch.is_tensor(image_ids) else list(image_ids)
        try:
            return torch.as_tensor([self.row_of[int(i)] for i in ids], dtype=torch.long, device=self.unit.device)
        except KeyError as err:
            raise KeyError(f"picture {err.args[0]} is not in the candidate bank") from None

    def class_sizes(self) -> dict[int, int]:
        out: dict[int, int] = defaultdict(int)
        for lab in self.labels.tolist():
            out[int(lab)] += 1
        return dict(out)


def info_nce(z: torch.Tensor, bank: ImageBank, image_ids, mode: str, temperature: float = 0.07,
             chunk: int = 0, reduction: str = "mean") -> torch.Tensor:
    """InfoNCE of EEG vectors `z` against the bank; the positive is the bank row of each trial's picture id.

    `chunk` > 0 walks the bank in pieces; the pieces are combined with log-sum-exp, which is the same quantity
    as one pass over the whole bank.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if not (temperature > 0 and math.isfinite(temperature)):
        raise ValueError("temperature must be positive and finite")
    rows = bank.rows(image_ids)
    zn = F.normalize(z.float(), dim=-1)
    own_class = bank.labels[rows]
    n = len(bank)
    step = int(chunk) if chunk and chunk > 0 else n
    parts = []
    for start in range(0, n, step):
        logits = zn @ bank.unit[start:start + step].T / temperature
        if mode == "same_class":
            keep = bank.labels[start:start + step][None, :] == own_class[:, None]
            has = keep.any(dim=1)
            # a trial without candidates in this piece contributes nothing; keep its row finite for autograd
            logits = torch.where(keep, logits, logits.new_full((), float("-inf")))
            logits = torch.where(has[:, None], logits, torch.zeros_like(logits))
            part = torch.where(has, torch.logsumexp(logits, dim=1), logits.new_full((), float("-inf")))
        else:
            part = torch.logsumexp(logits, dim=1)
        parts.append(part)
    denominator = torch.logsumexp(torch.stack(parts, dim=1), dim=1)
    positive = (zn * bank.unit[rows]).sum(dim=-1) / temperature
    loss = denominator - positive
    if reduction == "none":
        return loss
    if reduction == "mean":
        return loss.mean()
    raise ValueError("reduction must be 'mean' or 'none'")


class ContrastiveTerm:
    """What the Stage-1 loop calls: the weighted term for the active mode, and both values for the log."""

    def __init__(self, cfg: dict[str, Any], bank: ImageBank):
        self.mode = str(cfg.get("mode", "none"))
        if self.mode not in ("none",) + MODES:
            raise ValueError(f"instance_contrastive.mode must be none, global or same_class, got {self.mode!r}")
        self.weight = float(cfg.get("weight", 0.0))
        self.temperature = float(cfg.get("temperature", 0.07))
        self.chunk = int(cfg.get("chunk", 0) or 0)
        if self.mode != "none" and not (self.weight >= 0 and math.isfinite(self.weight)):
            raise ValueError("instance_contrastive.weight must be a finite number >= 0")
        self.bank = bank

    def __call__(self, z: torch.Tensor, image_ids) -> tuple[torch.Tensor | None, dict[str, float]]:
        """Returns `(weight * term or None, {"global": value, "same_class": value})`; the mode that is not
        trained is evaluated without a graph, so an arm without the term keeps the original loss path."""
        values: dict[str, float] = {}
        added = None
        for mode in MODES:
            if mode == self.mode:
                term = info_nce(z, self.bank, image_ids, mode, self.temperature, self.chunk)
                added = self.weight * term
                values[mode] = float(term.detach())
            else:
                with torch.no_grad():
                    values[mode] = float(info_nce(z.detach(), self.bank, image_ids, mode, self.temperature, self.chunk))
        return added, values


# ---------------------------------------------------------------------------------------------------------------
# weight calibration
# ---------------------------------------------------------------------------------------------------------------
def _rng_state() -> dict[str, Any]:
    return {"torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "python": random.getstate(), "numpy": np.random.get_state()}


def _set_rng_state(state: dict[str, Any]) -> None:
    torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])


def calibrate_weights(model: torch.nn.Module, batches: Sequence[dict[str, Any]], bank: ImageBank, device,
                      mse_weight: float = 0.5, temperature: float = 0.07, target_ratio: float = 0.2,
                      chunk: int = 0) -> dict[str, Any]:
    """Pick the weight of each contrastive term from gradient norms at the common starting point.

    For every batch: `g_mse = || d(mse_weight * MSE)/dz ||` and `g_mode = || d(InfoNCE_mode)/dz ||` (Frobenius
    norm over the batch, `z` = encoder output in train mode). The weight of a mode is
    `target_ratio / median_b(g_mode / g_mse)`, so the weighted term starts at about `target_ratio` of the
    weighted MSE gradient. Model weights, BatchNorm statistics, train/eval flag and all random-number states
    are put back before returning.
    """
    saved = copy.deepcopy(model.state_dict())
    was_training = model.training
    rng = _rng_state()
    rows: list[dict[str, float]] = []
    try:
        model.train()
        for b, batch in enumerate(batches):
            with torch.no_grad():
                emb, _ = model(batch["eeg"].to(device))
            v = batch["clip_embed"].to(device).float()
            z = emb.detach().float().requires_grad_(True)
            row = {"batch": b, "n": int(z.shape[0]),
                   "mse": float(F.mse_loss(z.detach(), v)),
                   "z_norm_mean": float(z.detach().norm(dim=-1).mean()),
                   "grad_mse_weighted": float(torch.autograd.grad(mse_weight * F.mse_loss(z, v), z)[0].norm())}
            for mode in MODES:
                term = info_nce(z, bank, batch["image_id"], mode, temperature, chunk)
                row[f"infonce_{mode}"] = float(term.detach())
                row[f"grad_{mode}"] = float(torch.autograd.grad(term, z)[0].norm())
                row[f"ratio_{mode}_unweighted"] = row[f"grad_{mode}"] / row["grad_mse_weighted"]
            rows.append(row)
    finally:
        model.load_state_dict(saved)
        model.train(was_training)
        _set_rng_state(rng)
    out: dict[str, Any] = {"target_ratio": float(target_ratio), "temperature": float(temperature),
                           "mse_weight": float(mse_weight), "n_batches": len(rows), "batches": rows, "weights": {}}
    for mode in MODES:
        med = float(np.median([r[f"ratio_{mode}_unweighted"] for r in rows]))
        lam = float(target_ratio / med)
        achieved = [lam * r[f"ratio_{mode}_unweighted"] for r in rows]
        for r, a in zip(rows, achieved):
            r[f"ratio_{mode}_weighted"] = a
        out["weights"][mode] = {"lambda": lam, "median_unweighted_ratio": med,
                                "achieved_ratio_median": float(np.median(achieved)),
                                "achieved_ratio_min": float(min(achieved)), "achieved_ratio_max": float(max(achieved))}
    return out


# ---------------------------------------------------------------------------------------------------------------
# representations and retrieval
# ---------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def embed_split(model: torch.nn.Module, dataset, device, batch_size: int = 128) -> dict[str, np.ndarray]:
    """Encoder outputs for every trial of a split, eval mode; the train/eval flag is restored afterwards."""
    was_training = model.training
    model.eval()
    z, logits, meta = [], [], defaultdict(list)
    # a private generator: iterating a DataLoader otherwise draws its base seed from the global stream
    for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False, generator=torch.Generator()):
        emb, lg = model(batch["eeg"].to(device))
        z.append(emb.float().cpu())
        logits.append(lg.float().cpu())
        for key in ("record_idx", "subject", "image_id", "label"):
            meta[key].extend(int(x) for x in batch[key])
    model.train(was_training)
    out = {k: np.asarray(v, dtype=np.int64) for k, v in meta.items()}
    out["z"] = torch.cat(z).numpy().astype(np.float64)
    out["pred"] = torch.cat(logits).argmax(dim=1).numpy().astype(np.int64)
    return out


def cosine_matrix(queries: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    q = np.asarray(queries, dtype=np.float64)
    c = np.asarray(candidates, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    c = c / np.linalg.norm(c, axis=1, keepdims=True)
    return q @ c.T


def harmonic(n: np.ndarray) -> np.ndarray:
    n = np.asarray(n, dtype=np.int64)
    table = np.concatenate([[0.0], np.cumsum(1.0 / np.arange(1, int(n.max()) + 1))])
    return table[n]


TRIAL_METRICS = ("global_top1", "global_top5", "global_mrr", "class_top1", "class_mrr", "class_pairwise",
                 "class_cos_margin", "target_cos")


def retrieval_per_trial(sims: np.ndarray, target_col: np.ndarray, cand_labels: np.ndarray) -> dict[str, np.ndarray]:
    """Per-query retrieval of its target column among all candidates and among the target's class.

    `sims[q, c]` is the cosine of query q with candidate c. Ties with the target count half: rank is
    `1 + #higher + 0.5 * #equal`, top-k credit is the chance of landing in the first k under random tie order,
    and the pairwise win rate scores a tie 0.5. Candidates of the class are those with the target's label.
    """
    sims = np.asarray(sims, dtype=np.float64)
    q = np.arange(sims.shape[0])
    target_col = np.asarray(target_col, dtype=np.int64)
    cand_labels = np.asarray(cand_labels)
    s_t = sims[q, target_col]
    higher = sims > s_t[:, None]
    equal = sims == s_t[:, None]
    equal[q, target_col] = False
    same = cand_labels[None, :] == cand_labels[target_col][:, None]

    def ranks(mask):
        hi = (higher & mask).sum(axis=1) if mask is not None else higher.sum(axis=1)
        eq = (equal & mask).sum(axis=1) if mask is not None else equal.sum(axis=1)
        return hi, eq

    def topk(hi, eq, k):
        return np.clip((k - hi) / (eq + 1.0), 0.0, 1.0)

    out: dict[str, np.ndarray] = {}
    hi, eq = ranks(None)
    n_all = sims.shape[1]
    out["global_n"] = np.full(len(q), n_all)
    out["global_rank"] = 1 + hi + 0.5 * eq
    out["global_top1"] = topk(hi, eq, 1)
    out["global_top5"] = topk(hi, eq, 5)
    out["global_mrr"] = 1.0 / out["global_rank"]
    hi, eq = ranks(same)
    n_c = same.sum(axis=1)
    others = np.maximum(n_c - 1, 1)
    out["class_n"] = n_c
    out["class_rank"] = 1 + hi + 0.5 * eq
    out["class_top1"] = topk(hi, eq, 1)
    out["class_mrr"] = 1.0 / out["class_rank"]
    out["class_pairwise"] = np.where(n_c > 1, (n_c - 1 - hi - 0.5 * eq) / others, np.nan)
    other_mean = (np.where(same, sims, 0.0).sum(axis=1) - s_t) / others
    out["class_cos_margin"] = np.where(n_c > 1, s_t - other_mean, np.nan)
    out["target_cos"] = s_t
    out["chance_global_top1"] = np.full(len(q), 1.0 / n_all)
    out["chance_global_top5"] = np.full(len(q), min(5, n_all) / n_all)
    out["chance_global_mrr"] = harmonic(out["global_n"]) / n_all
    out["chance_class_top1"] = 1.0 / n_c
    out["chance_class_mrr"] = harmonic(n_c) / n_c
    return out


def image_means(values: dict[str, np.ndarray], image_ids: np.ndarray, keys: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Average repeated trials of a target picture first: returns (sorted picture ids, [pictures x keys])."""
    ids, inverse = np.unique(np.asarray(image_ids), return_inverse=True)
    counts = np.bincount(inverse, minlength=len(ids)).astype(np.float64)
    table = np.stack([np.bincount(inverse, weights=np.asarray(values[k], dtype=np.float64), minlength=len(ids)) / counts
                      for k in keys], axis=1)
    return ids, table


def bootstrap_indices(n: int, repeats: int = 10000, seed: int = 2023, block: int = 500):
    """Yield blocks of resampled row indices; every caller with the same (n, repeats, seed) sees the same draws."""
    rng = np.random.default_rng(seed)
    done = 0
    while done < repeats:
        k = min(block, repeats - done)
        yield rng.integers(0, n, size=(k, n))
        done += k


def bootstrap_means(table: np.ndarray, repeats: int = 10000, seed: int = 2023) -> np.ndarray:
    """Means of `table` rows (pictures) under resampling of pictures: shape [repeats, columns]."""
    table = np.asarray(table, dtype=np.float64)
    return np.concatenate([table[idx].mean(axis=1) for idx in bootstrap_indices(table.shape[0], repeats, seed)])


def interval(point: float, draws: np.ndarray) -> dict[str, Any]:
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {"mean": float(point), "ci95": [float(lo), float(hi)]}


def derange_within_groups(groups: dict[Any, Sequence[int]], rng: random.Random) -> dict[tuple[Any, int], int]:
    """For every group (e.g. one subject x one class) send each picture to a different picture of the group.

    Returns `{(group, picture): other picture}`; groups with a single picture are left out.
    """
    mapping: dict[tuple[Any, int], int] = {}
    for key in sorted(groups):
        ids = sorted(set(int(i) for i in groups[key]))
        if len(ids) < 2:
            continue
        rng.shuffle(ids)
        for a, b in zip(ids, ids[1:] + ids[:1]):
            mapping[(key, a)] = b
    return mapping
