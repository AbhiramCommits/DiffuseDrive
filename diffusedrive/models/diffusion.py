"""Diffusion model: schedule, denoising, sampling."""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn

from .layers import MLP, FiLMBlock, MultiHeadAttention, RMSNorm, sinusoidal_embedding


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    """Cosine schedule for beta values."""
    steps = torch.arange(timesteps + 1, dtype=torch.float32)
    alphas_cumprod = torch.cos(((steps / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clamp(betas, 0.0001, 0.9999)


def extract_into_tensor(arr: torch.Tensor, timesteps: torch.Tensor, broadcast_shape: Tuple) -> torch.Tensor:
    """Extract values from array at timesteps and broadcast."""
    res = arr[timesteps]
    while len(res.shape) < len(broadcast_shape):
        res = res.unsqueeze(-1)
    return res.expand(broadcast_shape)


def to_model_units(fut: torch.Tensor, hist: torch.Tensor, scale: float) -> torch.Tensor:
    """Future positions relative to each agent's last observed position, divided by ``scale``."""
    return (fut - hist[..., -1:, :2]) / scale


def to_metres(x: torch.Tensor, hist: torch.Tensor, scale: float) -> torch.Tensor:
    """Inverse of :func:`to_model_units`."""
    return x * scale + hist[..., -1:, :2]


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean squared error over the valid steps only."""
    mask = mask.unsqueeze(-1).expand_as(pred)
    return ((pred - target) ** 2 * mask).sum() / mask.sum().clamp(min=1)


class DiffusionSchedule(nn.Module):
    """Diffusion schedule (alpha, beta, etc.)."""

    def __init__(self, timesteps: int = 1000):
        super().__init__()
        betas = cosine_beta_schedule(timesteps)
        alphas_cumprod = torch.cumprod(1.0 - betas, dim=0)
        # Buffers so that they move with the model; not saved, since they are recomputed.
        for name, value in {
            "betas": betas,
            "alphas_cumprod": alphas_cumprod,
            "sqrt_alphas_cumprod": torch.sqrt(alphas_cumprod),
            "sqrt_one_minus_alphas_cumprod": torch.sqrt(1.0 - alphas_cumprod),
        }.items():
            self.register_buffer(name, value, persistent=False)

    def q_sample(self, x_0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """Forward diffusion: x_t = sqrt(alpha_t) * x_0 + sqrt(1-alpha_t) * noise."""
        shape = x_0.shape
        sqrt_alpha = extract_into_tensor(self.sqrt_alphas_cumprod, t, shape)
        sqrt_one_minus_alpha = extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, shape)
        return sqrt_alpha * x_0 + sqrt_one_minus_alpha * noise


class DenoiserTransformer(nn.Module):
    """Transformer denoiser conditioned on scene and timestep."""

    def __init__(
        self,
        d_model: int = 128,
        num_layers: int = 4,
        num_heads: int = 4,
        ff_dim: int = 512,
        dropout: float = 0.1,
        max_agents: int = 32,
        T_fut: int = 80,
        objective: str = "epsilon",
        time_position: bool = False,
    ):
        super().__init__()
        self.time_position = time_position

        self.d_model = d_model
        self.max_agents = max_agents
        self.T_fut = T_fut
        self.objective = objective

        # Timestep embedding
        self.time_embed = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
        )

        # Trajectory input embedding: [A, T_fut, 2] -> token sequence
        self.traj_embed = nn.Linear(2, d_model)

        # Transformer layers with FiLM conditioning
        self.transformer_layers = nn.ModuleList()
        self.film_blocks = nn.ModuleList()

        for _ in range(num_layers):
            self.transformer_layers.append(nn.ModuleDict({
                'attn': MultiHeadAttention(d_model, num_heads, dropout),
                'norm1': RMSNorm(d_model),
                'ff': MLP(d_model, ff_dim, d_model, dropout),
                'norm2': RMSNorm(d_model),
            }))
            self.film_blocks.append(FiLMBlock(d_model, d_model))

        # Output projection
        self.out_proj = nn.Linear(d_model, 2)

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        scene_cond: torch.Tensor,
        agent_context: torch.Tensor,
        agent_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x_t: [batch, max_agents, T_fut, 2] noisy trajectory
            t: [batch] timesteps
            scene_cond: [batch, d_model] scene token
            agent_context: [batch, max_agents, d_model] per-agent context
            agent_mask: [batch, max_agents] True for valid agents
        Returns:
            pred: [batch, max_agents, T_fut, 2] predicted noise or velocity
        """
        B, A, T, _ = x_t.shape

        # Embed timestep
        t_emb = sinusoidal_embedding(t.float(), self.d_model)  # [B, d_model]
        t_emb = self.time_embed(t_emb)  # [B, d_model]

        # Combine scene and time conditioning
        cond = scene_cond + t_emb  # [B, d_model]

        # Embed trajectory: [B, A, T, 2] -> [B, A, T, d_model]
        x_emb = self.traj_embed(x_t)  # [B, A, T, d_model]

        # Add agent context to each timestep
        x_emb = x_emb + agent_context.unsqueeze(2)  # [B, A, T, d_model]

        if self.time_position:
            steps = torch.arange(T, device=x_t.device, dtype=torch.float32)
            x_emb = x_emb + sinusoidal_embedding(steps, self.d_model)

        # Flatten to sequence: [B, A*T, d_model]
        x_flat = x_emb.reshape(B, A * T, self.d_model)

        # Create agent mask for attention (mask padded agents across all timesteps)
        if agent_mask is not None:
            attn_mask = agent_mask.unsqueeze(2).expand(B, A, T).reshape(B, A * T)
            attn_mask = ~attn_mask  # True = mask (inverted for attention)
        else:
            attn_mask = None

        # Transformer with FiLM conditioning
        for layer, film in zip(self.transformer_layers, self.film_blocks):
            # Self-attention
            attn_out = layer['attn'](x_flat, x_flat, x_flat, key_padding_mask=attn_mask)
            x_flat = layer['norm1'](x_flat + attn_out)

            # FiLM modulation
            x_flat = film(x_flat, cond)

            # FFN
            ff_out = layer['ff'](x_flat)
            x_flat = layer['norm2'](x_flat + ff_out)

        # Project to 2D
        pred = self.out_proj(x_flat)  # [B, A*T, 2]
        pred = pred.reshape(B, A, T, 2)

        return pred


class DiffusionModel(nn.Module):
    """Full diffusion model."""

    def __init__(
        self,
        encoder: nn.Module,
        denoiser: DenoiserTransformer,
        timesteps: int = 1000,
        objective: str = "epsilon",
        traj_scale: float = 10.0,
    ):
        super().__init__()
        self.encoder = encoder
        self.denoiser = denoiser
        self.schedule = DiffusionSchedule(timesteps)
        self.objective = objective
        self.traj_scale = traj_scale

    def forward(
        self,
        agent_hist: torch.Tensor,
        agent_hist_mask: torch.Tensor,
        agent_type: torch.Tensor,
        map_polylines: torch.Tensor,
        map_mask: torch.Tensor,
        agent_fut: torch.Tensor,
        agent_fut_mask: torch.Tensor,
    ) -> torch.Tensor:
        """DDPM loss."""
        B, A, T_fut, _ = agent_fut.shape
        device = agent_fut.device

        # Encode scene
        scene_cond, agent_context = self.encoder(
            agent_hist, agent_hist_mask, agent_type, map_polylines, map_mask
        )

        # Sample random timesteps
        t = torch.randint(0, len(self.schedule.betas), (B,), device=device)

        # Sample random noise
        x_0 = to_model_units(agent_fut, agent_hist, self.traj_scale)
        noise = torch.randn_like(x_0)

        # Forward diffusion
        x_t = self.schedule.q_sample(x_0, t, noise)

        # Predict noise
        agent_mask = agent_hist_mask.any(dim=2)  # [B, A]
        pred = self.denoiser(x_t, t, scene_cond, agent_context, agent_mask)

        return masked_mse(pred, noise, agent_fut_mask)

    def sample(
        self,
        agent_hist: torch.Tensor,
        agent_hist_mask: torch.Tensor,
        agent_type: torch.Tensor,
        map_polylines: torch.Tensor,
        map_mask: torch.Tensor,
        num_steps: int = 50,
        eta: float = 0.0,
    ) -> torch.Tensor:
        """Sample one future per scene in ``num_steps`` denoising steps.

        ``eta = 0`` is DDIM (deterministic given the initial noise); ``eta = 1`` is DDPM
        ancestral sampling on the same subset of timesteps.
        """
        return self.sample_k(
            agent_hist, agent_hist_mask, agent_type, map_polylines, map_mask, 1, num_steps, eta
        )[0][:, 0]

    @torch.no_grad()
    def sample_k(
        self,
        agent_hist: torch.Tensor,
        agent_hist_mask: torch.Tensor,
        agent_type: torch.Tensor,
        map_polylines: torch.Tensor,
        map_mask: torch.Tensor,
        K: int = 6,
        num_steps: int = 50,
        eta: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample K joint futures per scene: [B, K, A, T_fut, 2]. Scores are uniform."""
        B, A = agent_hist.shape[:2]
        device = agent_hist.device
        scene_cond, agent_context = self.encoder(
            agent_hist, agent_hist_mask, agent_type, map_polylines, map_mask
        )
        scene_cond = scene_cond.repeat_interleave(K, dim=0)
        agent_context = agent_context.repeat_interleave(K, dim=0)
        agent_mask = agent_hist_mask.any(dim=2).repeat_interleave(K, dim=0)

        x = torch.randn(B * K, A, self.denoiser.T_fut, 2, device=device)
        total = len(self.schedule.betas)
        # The signal is almost zero at the very last level, where estimating x_0 divides by it.
        first = int(0.98 * (total - 1))
        steps = torch.linspace(first, 0, min(num_steps, first + 1)).round().long().tolist()
        for i, t in enumerate(steps):
            t_batch = torch.full((B * K,), t, dtype=torch.long, device=device)
            eps = self.denoiser(x, t_batch, scene_cond, agent_context, agent_mask).float()
            a_t = self.schedule.alphas_cumprod[t]
            last = i + 1 == len(steps)
            a_prev = torch.ones_like(a_t) if last else self.schedule.alphas_cumprod[steps[i + 1]]
            x_0 = (x - torch.sqrt(1 - a_t) * eps) / torch.sqrt(a_t)
            x_0 = torch.clamp(x_0, -20, 20)
            eps = (x - torch.sqrt(a_t) * x_0) / torch.sqrt(1 - a_t)
            sigma = eta * torch.sqrt((1 - a_prev) / (1 - a_t) * (1 - a_t / a_prev))
            x = (
                torch.sqrt(a_prev) * x_0
                + torch.sqrt(torch.clamp(1 - a_prev - sigma**2, min=0)) * eps
                + sigma * torch.randn_like(x)
            )
        x = x.reshape(B, K, A, self.denoiser.T_fut, 2)
        samples = to_metres(x, agent_hist.unsqueeze(1), self.traj_scale)
        return samples, torch.zeros(B, K, device=device)
