"""ChannelNet EEG encoder (Palazzo et al., TPAMI 2020) as modified in Thought2Text.

Architecture matches `abhijitmishra/Thought2Text/channelnet/{config,layers,model}.py`:
    input: (B, 1, 128, 440)  [channels x time samples]
    -> TemporalBlock (4 parallel dilated ConvLayer2D layers, concatenated on channels)
    -> SpatialBlock  (4 parallel vertical ConvLayer2D layers, concatenated on channels)
    -> 4 x (ResidualBlock + ConvLayer2D downsampler)
    -> final ConvLayer2D
    -> Flatten -> Linear(encoding_size, 512) -> emb  [aligned to CLIP ViT-B/32 via MSE]
               -> Linear(512, 40)            -> cls  [40-class ImageNet CE logits]
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Sequence

import torch
import torch.nn as nn


@dataclass
class ChannelNetConfig:
    in_channels: int = 1
    temp_channels: int = 10
    out_channels: int = 50
    num_classes: int = 40
    embedding_size: int = 512
    input_width: int = 440
    input_height: int = 128
    temporal_dilation_list: list[tuple[int, int]] = field(
        default_factory=lambda: [(1, 1), (1, 2), (1, 4), (1, 8), (1, 16)]
    )
    temporal_kernel: tuple[int, int] = (1, 33)
    temporal_stride: tuple[int, int] = (1, 2)
    num_temp_layers: int = 4
    num_spatial_layers: int = 4
    spatial_stride: tuple[int, int] = (2, 1)
    num_residual_blocks: int = 4
    down_kernel: int = 3
    down_stride: int = 2
    dropout: float = 0.2

    @classmethod
    def from_dict(cls, d: dict | None) -> "ChannelNetConfig":
        if not d:
            return cls()
        kw = dict(d)
        if "temporal_dilation_list" in kw and kw["temporal_dilation_list"] is not None:
            kw["temporal_dilation_list"] = [tuple(x) for x in kw["temporal_dilation_list"]]
        for k in ("temporal_kernel", "temporal_stride", "spatial_stride"):
            if k in kw and kw[k] is not None:
                kw[k] = tuple(kw[k])
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in kw.items() if k in valid})

    def to_dict(self) -> dict:
        d = asdict(self)
        d["temporal_dilation_list"] = [list(x) for x in d["temporal_dilation_list"]]
        for k in ("temporal_kernel", "temporal_stride", "spatial_stride"):
            d[k] = list(d[k])
        return d


class ConvLayer2D(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, kernel, stride, padding, dilation, dropout: float = 0.2):
        super().__init__()
        self.add_module("norm", nn.BatchNorm2d(in_channels))
        self.add_module("relu", nn.ReLU(True))
        self.add_module(
            "conv",
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel,
                stride=stride,
                padding=padding,
                dilation=dilation,
                bias=True,
            ),
        )
        self.add_module("drop", nn.Dropout2d(dropout))


class TemporalBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        n_layers: int,
        kernel_size: tuple[int, int],
        stride: tuple[int, int],
        dilation_list: Sequence[tuple[int, int]],
        dropout: float = 0.2,
    ):
        super().__init__()
        dils = list(dilation_list)
        if len(dils) < n_layers:
            dils = dils + [dils[-1]] * (n_layers - len(dils))

        padding = []
        for dilation in dils[:n_layers]:
            filter_size = kernel_size[1] * dilation[1] - 1
            temp_pad = math.floor((filter_size - 1) / 2) - 1 * (dilation[1] // 2 - 1)
            padding.append((0, temp_pad))

        self.layers = nn.ModuleList(
            [
                ConvLayer2D(in_channels, out_channels, kernel_size, stride, padding[i], dils[i], dropout=dropout)
                for i in range(n_layers)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([layer(x) for layer in self.layers], dim=1)


class SpatialBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_spatial_layers: int,
        stride: tuple[int, int],
        input_height: int,
        dropout: float = 0.2,
    ):
        super().__init__()
        kernel_list = [(max(1, input_height // (i + 1)), 1) for i in range(num_spatial_layers)]
        padding = [(math.floor((k[0] - 1) / 2), 0) for k in kernel_list]
        self.layers = nn.ModuleList(
            [
                ConvLayer2D(in_channels, out_channels, kernel_list[i], stride, padding[i], 1, dropout=dropout)
                for i in range(num_spatial_layers)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([layer(x) for layer in self.layers], dim=1)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, downsample: nn.Module | None = None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.downsample(x) if self.downsample is not None else x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.relu(out + residual)
        return out


class FeaturesExtractor(nn.Module):
    def __init__(self, config: ChannelNetConfig):
        super().__init__()
        self.temporal_block = TemporalBlock(
            config.in_channels,
            config.temp_channels,
            config.num_temp_layers,
            config.temporal_kernel,
            config.temporal_stride,
            config.temporal_dilation_list,
            dropout=config.dropout,
        )
        self.spatial_block = SpatialBlock(
            config.temp_channels * config.num_temp_layers,
            config.out_channels,
            config.num_spatial_layers,
            config.spatial_stride,
            config.input_height,
            dropout=config.dropout,
        )
        mid_ch = config.out_channels * config.num_spatial_layers
        self.res_blocks = nn.ModuleList(
            [
                nn.Sequential(
                    ResidualBlock(mid_ch, mid_ch),
                    ConvLayer2D(mid_ch, mid_ch, config.down_kernel, config.down_stride, 0, 1, dropout=config.dropout),
                )
                for _ in range(config.num_residual_blocks)
            ]
        )
        self.final_conv = ConvLayer2D(
            mid_ch, config.out_channels, config.down_kernel, 1, 0, 1, dropout=config.dropout
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.temporal_block(x)
        out = self.spatial_block(out)
        for res_block in self.res_blocks:
            out = res_block(out)
        return self.final_conv(out)


class ChannelNetEncoder(nn.Module):
    """Thought2Text Stage-1 EEG encoder returning `(embedding [B, D], logits [B, C])`."""

    def __init__(self, config: ChannelNetConfig | None = None):
        super().__init__()
        self.config = config or ChannelNetConfig()
        self.encoder = FeaturesExtractor(self.config)
        with torch.no_grad():
            was_training = self.encoder.training
            self.encoder.eval()
            dummy = torch.zeros(1, self.config.in_channels, self.config.input_height, self.config.input_width)
            encoding_size = int(self.encoder(dummy).contiguous().view(-1).numel())
            self.encoder.train(was_training)
        self.encoding_size = encoding_size
        self.projector = nn.Linear(encoding_size, self.config.embedding_size)
        self.classifier = nn.Linear(self.config.embedding_size, self.config.num_classes)

    @classmethod
    def from_config(cls, cfg: dict | ChannelNetConfig | None) -> "ChannelNetEncoder":
        if isinstance(cfg, ChannelNetConfig):
            return cls(cfg)
        return cls(ChannelNetConfig.from_dict(cfg))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.encoder(x).reshape(x.size(0), -1)
        emb = self.projector(feat)
        logits = self.classifier(emb)
        return emb, logits
