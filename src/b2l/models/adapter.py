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


def adapter_from_checkpoint(ck: dict) -> LinearAdapter:
    """Rebuild the adapter stored in a stage-6 checkpoint (older checkpoints have one soft-prompt vector)."""
    adapter = LinearAdapter(ck["in_dim"], ck["out_dim"], n_tokens=int(ck.get("n_tokens", 1)))
    adapter.load_state_dict(ck["adapter"])
    return adapter
