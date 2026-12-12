"""Stage 6 adapter: one linear layer from the 768-d vector to one (or a few) LLM input embeddings."""
from __future__ import annotations

import torch
from torch import nn


class LinearAdapter(nn.Module):
    """Vector (B, in_dim) -> soft prompt. A single nn.Linear, nothing else.

    n_tokens = 1: output (B, out_dim), one soft-prompt vector.
    n_tokens = k: the same linear layer writes k vectors at once, output (B, k, out_dim).
    """

    def __init__(self, in_dim: int, out_dim: int, bias: bool = True, n_tokens: int = 1):
        super().__init__()
        self.in_dim, self.out_dim, self.n_tokens = int(in_dim), int(out_dim), int(n_tokens)
        if self.n_tokens < 1:
            raise ValueError("n_tokens must be at least 1")
        self.proj = nn.Linear(self.in_dim, self.out_dim * self.n_tokens, bias=bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        out = self.proj(z)
        return out if self.n_tokens == 1 else out.view(*z.shape[:-1], self.n_tokens, self.out_dim)

    @torch.no_grad()
    def match_norm(self, z_sample: torch.Tensor, target_norm: float) -> float:
        """Rescale the initial weights so every soft-prompt vector starts at the typical length of a token
        embedding. Only an initialisation: bias -> 0, weight scaled by one number. Returns the scale factor."""
        if self.proj.bias is not None:
            self.proj.bias.zero_()
        cur = self.proj(z_sample).view(-1, self.n_tokens, self.out_dim).norm(dim=-1).mean().item()
        scale = float(target_norm) / max(cur, 1e-12)
        self.proj.weight.mul_(scale)
        return scale


class DualStreamAdapter(nn.Module):
    """Structured two-stream visual adapter: maps a mid-layer visual attribute vector (z_mid) and a high-layer
    semantic vector (z_high) into [n_mid_tokens + n_high_tokens] LLM soft-prompt embeddings.

    Supports causal ablation at inference via `mask_mid` / `mask_high` replacement vectors (e.g., training mean).
    """

    def __init__(
        self,
        mid_dim: int,
        high_dim: int,
        out_dim: int,
        n_mid_tokens: int = 8,
        n_high_tokens: int = 8,
        bias: bool = True,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.mid_dim = int(mid_dim)
        self.high_dim = int(high_dim)
        self.out_dim = int(out_dim)
        self.n_mid_tokens = int(n_mid_tokens)
        self.n_high_tokens = int(n_high_tokens)
        self.n_tokens = self.n_mid_tokens + self.n_high_tokens
        if self.n_mid_tokens < 1 or self.n_high_tokens < 1:
            raise ValueError("n_mid_tokens and n_high_tokens must each be at least 1")
        self.drop = nn.Dropout(float(dropout)) if dropout > 0.0 else nn.Identity()
        self.mid_proj = nn.Linear(self.mid_dim, self.out_dim * self.n_mid_tokens, bias=bias)
        self.high_proj = nn.Linear(self.high_dim, self.out_dim * self.n_high_tokens, bias=bias)

    def forward(self, z_mid: torch.Tensor, z_high: torch.Tensor) -> torch.Tensor:
        b = z_mid.shape[0]
        t_mid = self.mid_proj(self.drop(z_mid)).view(b, self.n_mid_tokens, self.out_dim)
        t_high = self.high_proj(self.drop(z_high)).view(b, self.n_high_tokens, self.out_dim)
        return torch.cat([t_mid, t_high], dim=1)

    @torch.no_grad()
    def match_norm(self, z_mid_sample: torch.Tensor, z_high_sample: torch.Tensor, target_norm: float) -> tuple[float, float]:
        scales = []
        for proj, z, nt in ((self.mid_proj, z_mid_sample, self.n_mid_tokens),
                            (self.high_proj, z_high_sample, self.n_high_tokens)):
            if proj.bias is not None:
                proj.bias.zero_()
            cur = proj(z).view(-1, nt, self.out_dim).norm(dim=-1).mean().item()
            s = float(target_norm) / max(cur, 1e-12)
            proj.weight.mul_(s)
            scales.append(s)
        return scales[0], scales[1]


def adapter_from_checkpoint(ck: dict) -> LinearAdapter | DualStreamAdapter:
    """Rebuild the adapter stored in a checkpoint (supports both LinearAdapter and DualStreamAdapter)."""
    if ck.get("kind") == "dual_stream":
        adapter = DualStreamAdapter(
            ck["mid_dim"],
            ck["high_dim"],
            ck["out_dim"],
            n_mid_tokens=int(ck["n_mid_tokens"]),
            n_high_tokens=int(ck["n_high_tokens"]),
            dropout=float(ck.get("dropout", 0.0)),
        )
        adapter.load_state_dict(ck["adapter"])
        return adapter
    adapter = LinearAdapter(ck["in_dim"], ck["out_dim"], n_tokens=int(ck.get("n_tokens", 1)))
    adapter.load_state_dict(ck["adapter"])
    return adapter

