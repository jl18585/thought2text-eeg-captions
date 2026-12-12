"""Conditional Rectified Flow (Flow Matching) prior mapping EEG embeddings onto a target visual manifold.

Unlike deterministic MSE regression (which predicts E[v | c] and collapses toward the mean picture vector under
noise), Conditional Flow Matching transports standard Gaussian noise along straight optimal-transport paths
    x_t = (1 - t) * eps + t * v_target,   t in [0, 1]
conditioned on the frozen contrastive EEG embedding `c`, sampling vectors that lie on the true visual manifold.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int, time_scale: float = 1000.0):
        super().__init__()
        self.dim = int(dim)
        self.time_scale = float(time_scale)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / max(half - 1, 1)
        )
        # Scale continuous t in [0, 1] by 1000 so low/mid frequencies vary meaningfully across [0, 1]
        args = (t * self.time_scale)[:, None] * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class AdaLNResBlock(nn.Module):
    """Residual MLP block modulated by Adaptive LayerNorm (scale, shift, gate) from (time + condition)."""

    def __init__(self, hidden_dim: int, cond_dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 3 * hidden_dim))
        self.fc1 = nn.Linear(hidden_dim, hidden_dim * 2)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim * 2, hidden_dim)
        # Zero-init gate for stable early training
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = self.ada(cond).chunk(3, dim=-1)
        h = self.norm(x) * (1.0 + scale) + shift
        h = self.fc2(self.drop(self.act(self.fc1(h))))
        return x + gate * h


class ConditionalFlowPrior(nn.Module):
    """Lightweight AdaLN-ResMLP velocity field u_theta(x_t, t | cond) for EEG -> visual manifold transport.

    Operates in unit-variance coordinates: unit visual vectors v_unit (||v||=1) are scaled by sqrt(D) so
    ||v_s|| = sqrt(D) matches the norm of eps ~ N(0, I_D), ensuring O(1) per-dimension variance across t in [0, 1].
    """

    def __init__(
        self,
        target_dim: int,
        cond_dim: int,
        hidden_dim: int = 1024,
        depth: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.target_dim = int(target_dim)
        self.cond_dim = int(cond_dim)
        self.hidden_dim = int(hidden_dim)
        self.depth = int(depth)
        self.dropout = float(dropout)
        self.coord_scale = math.sqrt(self.target_dim)
        self.cond_scale = math.sqrt(self.cond_dim)

        # Direct fusion of unit-variance x_t and unit-variance cond_scaled prevents conditioning ignorance
        self.in_proj = nn.Linear(self.target_dim + self.cond_dim, self.hidden_dim)
        self.time_emb = nn.Sequential(
            SinusoidalTimeEmbedding(self.hidden_dim, time_scale=1000.0),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
        )
        self.cond_proj = nn.Sequential(
            nn.Linear(self.cond_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
        )
        self.blocks = nn.ModuleList([AdaLNResBlock(self.hidden_dim, self.hidden_dim, dropout) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(self.hidden_dim)
        self.out_proj = nn.Linear(self.hidden_dim, self.target_dim)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # cond is expected unit-norm (or zero when dropped for CFG); scale by sqrt(D_c) to match x_t std ~ 1
        c_scaled = cond * self.cond_scale
        h = self.in_proj(torch.cat([x_t, c_scaled], dim=-1))
        c = self.time_emb(t) + self.cond_proj(c_scaled)
        for blk in self.blocks:
            h = blk(h, c)
        return self.out_proj(self.out_norm(h))

    def training_loss(
        self,
        v_target: torch.Tensor,
        cond: torch.Tensor,
        cos_weight: float = 1.0,
        geo_weight: float = 0.5,
        ctr_weight: float = 0.2,
        cond_drop_prob: float = 0.0,
        cond_noise_std: float = 0.0,
    ) -> tuple[torch.Tensor, dict]:
        """Variance-matched Rectified Flow MSE + endpoint cosine + Gram geometry + contrastive fidelity loss."""
        b, _ = v_target.shape
        device = v_target.device
        v_unit = F.normalize(v_target, dim=-1)
        v_scaled = v_unit * self.coord_scale             # per-dim std ~ 1.0, matching eps ~ N(0, I)
        eps = torch.randn_like(v_scaled)
        t = torch.rand(b, device=device, dtype=v_unit.dtype).clamp(1e-3, 1.0 - 1e-3)
        x_t = (1.0 - t[:, None]) * eps + t[:, None] * v_scaled
        u_target = v_scaled - eps

        c_in = F.normalize(cond, dim=-1)
        if cond_noise_std > 0.0 and self.training:
            c_in = F.normalize(c_in + float(cond_noise_std) * torch.randn_like(c_in) / math.sqrt(self.cond_dim), dim=-1)
        if cond_drop_prob > 0.0 and self.training:
            keep = (torch.rand(b, 1, device=device) >= cond_drop_prob).to(cond.dtype)
            c_in = c_in * keep

        u_pred = self.forward(x_t, t, c_in)
        v_mse = ((u_pred - u_target) ** 2).mean()
        v1_scaled = x_t + (1.0 - t[:, None]) * u_pred
        v1_hat = F.normalize(v1_scaled, dim=-1)
        cos_loss = (1.0 - (v1_hat * v_unit).sum(dim=-1)).mean()

        if geo_weight > 0.0 and b > 1:
            m_hat = v1_hat @ v1_hat.t()
            m_gt = v_unit @ v_unit.t()
            geo_loss = ((m_hat - m_gt) ** 2).mean()
        else:
            geo_loss = torch.zeros((), device=device, dtype=v_unit.dtype)

        if ctr_weight > 0.0 and b > 1:
            logits = (v1_hat @ v_unit.t()) / 0.1
            labels = torch.arange(b, device=device)
            ctr_loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))
        else:
            ctr_loss = torch.zeros((), device=device, dtype=v_unit.dtype)

        total = v_mse + float(cos_weight) * cos_loss + float(geo_weight) * geo_loss + float(ctr_weight) * ctr_loss
        parts = {
            "flow_mse": float(v_mse.detach()),
            "flow_cos_loss": float(cos_loss.detach()),
            "flow_geo_loss": float(geo_loss.detach()),
            "flow_ctr_loss": float(ctr_loss.detach()),
        }
        return total, parts

    @torch.no_grad()
    def sample(
        self,
        cond: torch.Tensor,
        n_steps: int = 8,
        n_samples: int = 1,
        method: str = "heun",
        seed: int | None = None,
        cfg_scale: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Integrate dx/dt = u_theta(x, t | c) from t=0 (N(0,I)) to t=1 (v_unit * sqrt(D)), then normalize.

        Returns:
            v_hat:       (B, target_dim) unit-normalized predicted visual vector (mean direction over n_samples)
            uncertainty: (B,) sample dispersion 1 - mean_offdiag_cos across n_samples (0 when n_samples == 1)
        """
        was_training = self.training
        self.eval()
        b = cond.size(0)
        m = int(n_samples)
        device, dtype = cond.device, cond.dtype
        gen = torch.Generator(device="cpu").manual_seed(int(seed)) if seed is not None else None

        c_norm = F.normalize(cond, dim=-1)
        c_rep = c_norm.unsqueeze(1).expand(b, m, -1).reshape(b * m, self.cond_dim)
        zeros_c = torch.zeros_like(c_rep) if cfg_scale != 1.0 else None
        if gen is not None:
            x = torch.randn((b * m, self.target_dim), generator=gen, dtype=dtype).to(device)
        else:
            x = torch.randn((b * m, self.target_dim), device=device, dtype=dtype)

        def vel(xt: torch.Tensor, tv: float) -> torch.Tensor:
            t_vec = torch.full((b * m,), tv, device=device, dtype=dtype)
            u_c = self.forward(xt, t_vec, c_rep)
            if cfg_scale == 1.0:
                return u_c
            u_0 = self.forward(xt, t_vec, zeros_c)
            return u_0 + float(cfg_scale) * (u_c - u_0)

        dt = 1.0 / max(int(n_steps), 1)
        for s in range(int(n_steps)):
            t0 = s * dt
            u0 = vel(x, t0)
            if method == "heun" and s < int(n_steps) - 1:
                x_euler = x + dt * u0
                u1 = vel(x_euler, t0 + dt)
                x = x + 0.5 * dt * (u0 + u1)
            else:
                x = x + dt * u0

        samples = F.normalize(x, dim=-1).view(b, m, self.target_dim)
        v_hat = F.normalize(samples.mean(dim=1), dim=-1)
        if m > 1:
            sim = torch.bmm(samples, samples.transpose(1, 2))  # (B, M, M)
            off_sum = sim.sum(dim=(1, 2)) - float(m)
            mean_pair_cos = off_sum / (m * (m - 1))
            uncertainty = (1.0 - mean_pair_cos).clamp(min=0.0)
        else:
            uncertainty = torch.zeros(b, device=device, dtype=dtype)

        if was_training:
            self.train()
        return v_hat, uncertainty

    def config_dict(self) -> dict:
        return {
            "target_dim": self.target_dim,
            "cond_dim": self.cond_dim,
            "hidden_dim": self.hidden_dim,
            "depth": self.depth,
            "dropout": self.dropout,
            "coord_scale": self.coord_scale,
            "cond_scale": self.cond_scale,
        }


class _ResMLPBlock(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class VisualNVOLBridge(nn.Module):
    """Vision-side residual MLP upgrading high-NVOL intermediate CLIP features (e.g. l14 or [l10, l14])
    into the text-aligned final CLIP space (final_768).

    Trained strictly on clean training-split image pairs with spherical CapDec-style noise augmentation so that
    noisy EEG-decoded NVOL features (cos ~ 0.65-0.75) denoise cleanly onto the final_768 cone without ever
    training EEG directly against low-visibility final_768.
    """

    def __init__(
        self,
        in_dims: list[int] | tuple[int, ...],
        out_dim: int = 768,
        hidden_dim: int = 1024,
        depth: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.in_dims = [int(d) for d in in_dims]
        self.out_dim = int(out_dim)
        self.hidden_dim = int(hidden_dim)
        self.depth = int(depth)
        self.dropout = float(dropout)

        total_in = sum(self.in_dims)
        self.in_proj = nn.Sequential(
            nn.Linear(total_in, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([_ResMLPBlock(self.hidden_dim, dropout) for _ in range(self.depth)])
        self.out_norm = nn.LayerNorm(self.hidden_dim)
        self.out_proj = nn.Linear(self.hidden_dim, self.out_dim)

    def _prepare_inputs(
        self,
        inputs: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...],
        noise_prob: float = 0.0,
        sigma_min: float = 0.15,
        sigma_max: float = 1.0,
    ) -> torch.Tensor:
        streams = [inputs] if torch.is_tensor(inputs) else list(inputs)
        if len(streams) != len(self.in_dims):
            raise ValueError(f"Expected {len(self.in_dims)} input stream(s), got {len(streams)}")
        prepped = []
        for x, d in zip(streams, self.in_dims):
            u = F.normalize(x, dim=-1)
            if self.training and noise_prob > 0.0 and sigma_max > 0.0:
                b = u.size(0)
                apply = (torch.rand(b, 1, device=u.device) < float(noise_prob)).to(u.dtype)
                sigma = float(sigma_min) + (float(sigma_max) - float(sigma_min)) * torch.rand(b, 1, device=u.device, dtype=u.dtype)
                eps_dir = F.normalize(torch.randn_like(u), dim=-1)
                u = F.normalize(u + (apply * sigma) * eps_dir, dim=-1)
            # Scale each unit stream to per-dim std ~ 1 so multi-stream concatenation stays balanced
            prepped.append(u * math.sqrt(d))
        return torch.cat(prepped, dim=-1)

    def forward(self, inputs: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...]) -> torch.Tensor:
        h = self.in_proj(self._prepare_inputs(inputs, noise_prob=0.0))
        for blk in self.blocks:
            h = blk(h)
        return F.normalize(self.out_proj(self.out_norm(h)), dim=-1)

    def training_loss(
        self,
        inputs: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...],
        v_target: torch.Tensor,
        noise_prob: float = 0.85,
        sigma_min: float = 0.15,
        sigma_max: float = 1.05,
        geo_weight: float = 0.5,
        ctr_weight: float = 0.15,
    ) -> tuple[torch.Tensor, dict]:
        v_unit = F.normalize(v_target, dim=-1)
        x_in = self._prepare_inputs(inputs, noise_prob=noise_prob, sigma_min=sigma_min, sigma_max=sigma_max)
        h = self.in_proj(x_in)
        for blk in self.blocks:
            h = blk(h)
        v_hat = F.normalize(self.out_proj(self.out_norm(h)), dim=-1)

        cos_loss = (1.0 - (v_hat * v_unit).sum(dim=-1)).mean()
        b = v_unit.size(0)
        if geo_weight > 0.0 and b > 1:
            geo_loss = ((v_hat @ v_hat.t() - v_unit @ v_unit.t()) ** 2).mean()
        else:
            geo_loss = torch.zeros((), device=v_unit.device, dtype=v_unit.dtype)
        if ctr_weight > 0.0 and b > 1:
            logits = (v_hat @ v_unit.t()) / 0.07
            labels = torch.arange(b, device=v_unit.device)
            ctr_loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))
        else:
            ctr_loss = torch.zeros((), device=v_unit.device, dtype=v_unit.dtype)

        total = cos_loss + float(geo_weight) * geo_loss + float(ctr_weight) * ctr_loss
        return total, {
            "bridge_cos_loss": float(cos_loss.detach()),
            "bridge_geo_loss": float(geo_loss.detach()),
            "bridge_ctr_loss": float(ctr_loss.detach()),
        }

    def config_dict(self) -> dict:
        return {
            "in_dims": self.in_dims,
            "out_dim": self.out_dim,
            "hidden_dim": self.hidden_dim,
            "depth": self.depth,
            "dropout": self.dropout,
        }


