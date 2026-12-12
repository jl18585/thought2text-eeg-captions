"""Adapted NICE-EEG encoder (Song et al., ICLR 2024; github.com/eeyhsong/NICE-EEG).

TSConv:  (B,1,63,250) -> temporal conv 1x25 -> avg-pool 1x51/5 -> BN/ELU -> spatial conv 63x1
         -> BN/ELU/Dropout -> 1x1 conv -> flatten  => 40 x 36 = 1440
Projector: Linear 1440->768 -> Residual(GELU, Linear 768->768, Dropout) -> LayerNorm
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class TSConvEncoder(nn.Module):
    def __init__(
        self,
        n_channels: int = 63,
        n_times: int = 250,
        emb_size: int = 40,
        dropout: float = 0.5,
        adaptive_pool_len: int | None = None,
    ):
        super().__init__()
        t_kernel = min(25, max(5, n_times // 2)) if adaptive_pool_len is not None else 25
        if adaptive_pool_len is not None:
            pool: nn.Module = nn.AdaptiveAvgPool2d((n_channels, int(adaptive_pool_len)))
            n_patches = int(adaptive_pool_len)
        else:
            pool = nn.AvgPool2d((1, 51), (1, 5))
            n_patches = ((n_times - 25 + 1) - 51) // 5 + 1
        self.tsconv = nn.Sequential(
            nn.Conv2d(1, 40, (1, t_kernel), (1, 1)),     # temporal convolution
            pool,                                         # temporal pooling
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.Conv2d(40, 40, (n_channels, 1), (1, 1)),  # spatial convolution over all electrodes
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.Dropout(dropout),
        )
        self.projection = nn.Conv2d(40, emb_size, (1, 1), stride=(1, 1))
        self.out_dim = emb_size * n_patches

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # x: (B,1,C,T)
        x = self.projection(self.tsconv(x))                # (B,E,1,P)
        return x.flatten(1)                                # (B, E*P)


class _ResidualAdd(nn.Module):
    def __init__(self, fn: nn.Module):
        super().__init__()
        self.fn = fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fn(x)


class EEGProjector(nn.Sequential):
    def __init__(self, in_dim: int = 1440, proj_dim: int = 768, drop_proj: float = 0.5):
        super().__init__(
            nn.Linear(in_dim, proj_dim),
            _ResidualAdd(nn.Sequential(nn.GELU(), nn.Linear(proj_dim, proj_dim), nn.Dropout(drop_proj))),
            nn.LayerNorm(proj_dim),
        )


class MapHead(nn.Module):
    """Second output of the EEG model. It does not have to rank pictures; it has to land where picture vectors
    are. It predicts how the picture vector deviates from the mean picture vector (same target dimensions)."""

    def __init__(self, in_dim: int, out_dim: int = 768, hidden: int = 1024, dropout: float = 0.5):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, out_dim))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)


class SoftTemporalGate(nn.Module):
    """Learnable per-timepoint soft temporal gate g(t) in [floor, 1.0] over the full EEG window.

    Initialized smoothly around a neurophysiological prior interval [p0, p1) (e.g., early 50-220ms or late
    200-550ms) so the encoder keeps full-trial context while specializing temporally without hard-crop loss.
    """

    def __init__(
        self,
        n_times: int,
        prior_slice: tuple[int, int],
        init_in: float = 2.2,
        init_out: float = -0.8,
        floor: float = 0.10,
        ramp: int = 5,
    ):
        super().__init__()
        self.n_times = int(n_times)
        self.prior_slice = (int(prior_slice[0]), int(prior_slice[1]))
        self.floor = float(floor)
        init_logits = self._build_prior_logits(self.n_times, self.prior_slice, float(init_in), float(init_out), int(ramp))
        self.logits = nn.Parameter(init_logits.clone())
        self.register_buffer("prior_weights", self._logits_to_weights(init_logits))

    @staticmethod
    def _build_prior_logits(n_times: int, prior_slice: tuple[int, int], init_in: float, init_out: float, ramp: int) -> torch.Tensor:
        p0, p1 = max(0, prior_slice[0]), min(n_times, prior_slice[1])
        mask = torch.zeros(n_times, dtype=torch.float32)
        if p1 > p0:
            mask[p0:p1] = 1.0
        if ramp > 0 and n_times > 1:
            # Smooth transition across prior boundaries using cosine ramp
            r = min(ramp, n_times // 4)
            if r > 0:
                t = torch.arange(n_times, dtype=torch.float32)
                if p0 > 0:
                    left = ((t - (p0 - r)) / max(float(r), 1.0)).clamp(0.0, 1.0)
                    left_s = 0.5 - 0.5 * torch.cos(math.pi * left)
                else:
                    left_s = torch.ones_like(t)
                if p1 < n_times:
                    right = (((p1 + r) - t) / max(float(r), 1.0)).clamp(0.0, 1.0)
                    right_s = 0.5 - 0.5 * torch.cos(math.pi * right)
                else:
                    right_s = torch.ones_like(t)
                mask = torch.minimum(left_s, right_s)
        return init_out + (init_in - init_out) * mask

    def _logits_to_weights(self, logits: torch.Tensor) -> torch.Tensor:
        return self.floor + (1.0 - self.floor) * torch.sigmoid(logits)

    def weights(self) -> torch.Tensor:
        return self._logits_to_weights(self.logits)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weights()
        # Normalize by mean gate amplitude so early/late branches keep matched input RMS energy
        w_scaled = w / w.mean().clamp(min=0.2)
        return x * w_scaled.view(1, 1, 1, -1)

    def regularization_loss(self, prior_weight: float = 0.15, smooth_weight: float = 0.10) -> torch.Tensor:
        w = self.weights()
        loss = float(prior_weight) * ((w - self.prior_weights) ** 2).mean()
        if w.numel() > 1 and smooth_weight > 0.0:
            loss = loss + float(smooth_weight) * ((w[1:] - w[:-1]) ** 2).mean()
        return loss


class EEGAligner(nn.Module):
    """Encoder + projector. `forward` returns the raw embedding; `embed` returns it unit-normalized.

    With `map_head` (a dict: input, hidden, dropout) the model has a second output, see MapHead. The mean picture
    vector and the typical distance of a picture vector from it are stored in the model (`set_picture_geometry`),
    so a checkpoint can turn its prediction into a vector in picture space on its own (`embed_mapped`).
    """

    def __init__(
        self,
        n_channels=63,
        n_times=250,
        emb_size=40,
        dropout=0.5,
        proj_dim=768,
        drop_proj=0.5,
        map_head: dict | None = None,
        adaptive_pool_len: int | None = None,
        learnable_temp: bool = False,
        init_temp: float = 0.07,
        soft_gate: dict | None = None,
    ):
        super().__init__()
        self.temporal_gate: SoftTemporalGate | None = None
        self.gate_prior_weight = 0.0
        self.gate_smooth_weight = 0.0
        if soft_gate:
            self.temporal_gate = SoftTemporalGate(
                n_times=n_times,
                prior_slice=tuple(soft_gate["prior_slice"]),
                init_in=float(soft_gate.get("init_in", 2.2)),
                init_out=float(soft_gate.get("init_out", -0.8)),
                floor=float(soft_gate.get("floor", 0.10)),
                ramp=int(soft_gate.get("ramp", 5)),
            )
            self.gate_prior_weight = float(soft_gate.get("prior_weight", 0.15))
            self.gate_smooth_weight = float(soft_gate.get("smooth_weight", 0.10))
        self.encoder = TSConvEncoder(n_channels, n_times, emb_size, dropout, adaptive_pool_len=adaptive_pool_len)
        self.projector = EEGProjector(self.encoder.out_dim, proj_dim, drop_proj)
        self.logit_scale = (
            nn.Parameter(torch.tensor(math.log(1.0 / float(init_temp)), dtype=torch.float32))
            if learnable_temp
            else None
        )
        self.map_head, self.map_input = None, None
        if map_head:
            self.map_input = map_head.get("input", "features")
            if self.map_input not in ("features", "embedding"):
                raise ValueError("map_head.input must be 'features' (encoder output) or 'embedding' (projector output)")
            in_dim = self.encoder.out_dim if self.map_input == "features" else proj_dim
            self.map_head = MapHead(in_dim, proj_dim, int(map_head.get("hidden", 1024)), float(map_head.get("dropout", 0.5)))
            self.register_buffer("pic_mean", torch.zeros(1, proj_dim))
            self.register_buffer("pic_radius", torch.ones(()))

    @classmethod
    def from_config(cls, m: dict) -> "EEGAligner":
        return cls(
            m["n_channels"],
            m["n_times"],
            m["emb_size"],
            m["dropout"],
            m["proj_dim"],
            m["drop_proj"],
            m.get("map_head"),
            adaptive_pool_len=m.get("adaptive_pool_len"),
            learnable_temp=bool(m.get("learnable_temp", False)),
            init_temp=float(m.get("init_temp", 0.07)),
            soft_gate=m.get("soft_gate"),
        )

    def temperature(self, default: float = 0.07) -> float | torch.Tensor:
        if self.logit_scale is None:
            return float(default)
        # Clamp scale to [1, 100] like CLIP (temp in [0.01, 1.0])
        scale = self.logit_scale.clamp(min=0.0, max=math.log(100.0)).exp()
        return 1.0 / scale

    def temporal_gate_reg(self) -> torch.Tensor:
        if self.temporal_gate is None:
            return torch.zeros((), device=next(self.parameters()).device)
        return self.temporal_gate.regularization_loss(self.gate_prior_weight, self.gate_smooth_weight)

    def set_picture_geometry(self, mean: torch.Tensor, radius: float) -> None:
        self.pic_mean.copy_(mean.reshape(1, -1))
        self.pic_radius.fill_(float(radius))

    def _apply_gate(self, x: torch.Tensor) -> torch.Tensor:
        return self.temporal_gate(x) if self.temporal_gate is not None else x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projector(self.encoder(self._apply_gate(x)))

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.forward(x), dim=-1)

    def embed_both(self, x: torch.Tensor, detach: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """(unit-length retrieval embedding, predicted deviation from the mean picture vector)."""
        h = self.encoder(self._apply_gate(x))
        e = self.projector(h)
        src = h if self.map_input == "features" else e
        return F.normalize(e, dim=-1), self.map_head(src.detach() if detach else src)

    def to_picture_space(self, r_hat: torch.Tensor, alpha: float | None = 1.0) -> torch.Tensor:
        """Unit vector in picture space from a predicted deviation. alpha = None: mean + prediction as it is
        (a weak prediction stays close to the mean). alpha = a: keep only the direction of the prediction and
        place the vector a × (typical distance) away from the mean."""
        if alpha is None:
            return F.normalize(self.pic_mean + r_hat, dim=-1)
        return F.normalize(self.pic_mean + float(alpha) * self.pic_radius * F.normalize(r_hat, dim=-1), dim=-1)

    def embed_mapped(self, x: torch.Tensor, alpha: float | None = 1.0) -> torch.Tensor:
        return self.to_picture_space(self.embed_both(x)[1], alpha)

