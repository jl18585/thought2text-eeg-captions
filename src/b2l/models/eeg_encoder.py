"""Adapted NICE-EEG encoder (Song et al., ICLR 2024; github.com/eeyhsong/NICE-EEG).

TSConv:  (B,1,63,250) -> temporal conv 1x25 -> avg-pool 1x51/5 -> BN/ELU -> spatial conv 63x1
         -> BN/ELU/Dropout -> 1x1 conv -> flatten  => 40 x 36 = 1440
Projector: Linear 1440->768 -> Residual(GELU, Linear 768->768, Dropout) -> LayerNorm
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TSConvEncoder(nn.Module):
    def __init__(self, n_channels: int = 63, n_times: int = 250, emb_size: int = 40, dropout: float = 0.5):
        super().__init__()
        self.tsconv = nn.Sequential(
            nn.Conv2d(1, 40, (1, 25), (1, 1)),          # temporal convolution
            nn.AvgPool2d((1, 51), (1, 5)),              # temporal pooling
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.Conv2d(40, 40, (n_channels, 1), (1, 1)), # spatial convolution over all electrodes
            nn.BatchNorm2d(40),
            nn.ELU(),
            nn.Dropout(dropout),
        )
        self.projection = nn.Conv2d(40, emb_size, (1, 1), stride=(1, 1))
        n_patches = ((n_times - 25 + 1) - 51) // 5 + 1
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
    are. It predicts how the picture vector deviates from the mean picture vector (same 768 dimensions)."""

    def __init__(self, in_dim: int, out_dim: int = 768, hidden: int = 1024, dropout: float = 0.5):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, out_dim))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)


class EEGAligner(nn.Module):
    """Encoder + projector. `forward` returns the raw 768-d embedding; `embed` returns it unit-normalized.

    With `map_head` (a dict: input, hidden, dropout) the model has a second output, see MapHead. The mean picture
    vector and the typical distance of a picture vector from it are stored in the model (`set_picture_geometry`),
    so a checkpoint can turn its prediction into a vector in picture space on its own (`embed_mapped`)."""

    def __init__(self, n_channels=63, n_times=250, emb_size=40, dropout=0.5, proj_dim=768, drop_proj=0.5,
                 map_head: dict | None = None):
        super().__init__()
        self.encoder = TSConvEncoder(n_channels, n_times, emb_size, dropout)
        self.projector = EEGProjector(self.encoder.out_dim, proj_dim, drop_proj)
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
        return cls(m["n_channels"], m["n_times"], m["emb_size"], m["dropout"], m["proj_dim"], m["drop_proj"],
                   m.get("map_head"))

    def set_picture_geometry(self, mean: torch.Tensor, radius: float) -> None:
        self.pic_mean.copy_(mean.reshape(1, -1))
        self.pic_radius.fill_(float(radius))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projector(self.encoder(x))

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.forward(x), dim=-1)

    def embed_both(self, x: torch.Tensor, detach: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """(unit-length retrieval embedding, predicted deviation from the mean picture vector)."""
        h = self.encoder(x)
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
