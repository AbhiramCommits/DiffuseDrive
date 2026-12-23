"""Baseline forecasters: BC and mixture models."""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .diffusion import masked_mse, to_metres, to_model_units
from .encoder import SceneEncoder
from .layers import MLP


class BehaviorCloningMLP(nn.Module):
    """Simple deterministic forecaster via behavior cloning."""

    def __init__(
        self,
        encoder: SceneEncoder,
        d_model: int = 128,
        T_fut: int = 80,
        max_agents: int = 32,
        traj_scale: float = 10.0,
    ):
        super().__init__()
        self.encoder = encoder
        self.d_model = d_model
        self.T_fut = T_fut
        self.max_agents = max_agents
        self.traj_scale = traj_scale

        # Per-agent decoder: context -> T_fut * 2
        self.decoder = MLP(d_model, d_model * 2, T_fut * 2)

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
        """L2 regression loss."""
        B, A, T_fut, _ = agent_fut.shape

        _, agent_context = self.encoder(
            agent_hist, agent_hist_mask, agent_type, map_polylines, map_mask
        )

        # Decode trajectories
        pred = self.decoder(agent_context)  # [B, A, T_fut*2]
        pred = pred.reshape(B, A, T_fut, 2)

        return masked_mse(
            pred, to_model_units(agent_fut, agent_hist, self.traj_scale), agent_fut_mask
        )

    def sample(
        self,
        agent_hist: torch.Tensor,
        agent_hist_mask: torch.Tensor,
        agent_type: torch.Tensor,
        map_polylines: torch.Tensor,
        map_mask: torch.Tensor,
        K: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample K trajectories (deterministic, all same)."""
        B, A, _, _ = agent_hist.shape

        with torch.no_grad():
            _, agent_context = self.encoder(
                agent_hist, agent_hist_mask, agent_type, map_polylines, map_mask
            )

            pred = self.decoder(agent_context)
            pred = pred.reshape(B, A, self.T_fut, 2)
            pred = to_metres(pred, agent_hist, self.traj_scale)

        # Repeat K times (deterministic)
        samples = pred.unsqueeze(1).expand(B, K, A, self.T_fut, 2)
        scores = torch.zeros(B, K, device=samples.device)

        return samples, scores


class MultiModalRegressor(nn.Module):
    """Multi-head mixture model for multimodal forecasting."""

    def __init__(
        self,
        encoder: SceneEncoder,
        d_model: int = 128,
        T_fut: int = 80,
        max_agents: int = 32,
        num_modes: int = 6,
        traj_scale: float = 10.0,
    ):
        super().__init__()
        self.encoder = encoder
        self.d_model = d_model
        self.T_fut = T_fut
        self.max_agents = max_agents
        self.traj_scale = traj_scale
        self.num_modes = num_modes

        # K trajectory heads
        self.trajectory_heads = nn.ModuleList([
            MLP(d_model, d_model * 2, T_fut * 2)
            for _ in range(num_modes)
        ])

        # Mode logits
        self.mode_logits = MLP(d_model, d_model, num_modes)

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
        """Winner-takes-all loss."""
        B, A, T_fut, _ = agent_fut.shape

        _, agent_context = self.encoder(
            agent_hist, agent_hist_mask, agent_type, map_polylines, map_mask
        )

        # Get K trajectory predictions
        traj_preds = []
        for head in self.trajectory_heads:
            pred = head(agent_context)  # [B, A, T_fut*2]
            pred = pred.reshape(B, A, T_fut, 2)
            traj_preds.append(pred)

        traj_preds = torch.stack(traj_preds, dim=1)  # [B, num_modes, A, T_fut, 2]

        # Mean squared error of each mode over the scene's valid steps
        gt = to_model_units(agent_fut, agent_hist, self.traj_scale).unsqueeze(1)
        mask = agent_fut_mask[:, None, :, :, None].float()
        loss_per_mode = ((traj_preds - gt) ** 2 * mask).sum(dim=(2, 3, 4))
        loss_per_mode = loss_per_mode / (2 * mask.sum(dim=(2, 3, 4))).clamp(min=1)

        # Winner takes all: only the best mode of each scene is regressed. The mode
        # probabilities have no loss term, so they are not calibrated.
        return loss_per_mode.min(dim=1).values.mean()

    def sample(
        self,
        agent_hist: torch.Tensor,
        agent_hist_mask: torch.Tensor,
        agent_type: torch.Tensor,
        map_polylines: torch.Tensor,
        map_mask: torch.Tensor,
        K: int = 6,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample K trajectories."""
        B, A, _, _ = agent_hist.shape

        with torch.no_grad():
            _, agent_context = self.encoder(
                agent_hist, agent_hist_mask, agent_type, map_polylines, map_mask
            )

            # Get mode logits
            logits = self.mode_logits(agent_context)  # [B, A, num_modes]

            # Get K predictions
            traj_preds = []
            for head in self.trajectory_heads[:K]:
                pred = head(agent_context)
                pred = pred.reshape(B, A, self.T_fut, 2)
                traj_preds.append(pred)

            samples = torch.stack(traj_preds, dim=1)  # [B, K, A, T_fut, 2]
            samples = to_metres(samples, agent_hist.unsqueeze(1), self.traj_scale)

            # Scene-level mode probability: average over the scene's agents
            agents = agent_hist_mask.any(dim=2, keepdim=True)
            probs = (F.softmax(logits, dim=-1) * agents).sum(dim=1) / agents.sum(dim=1)
            scores = probs[:, :K]  # [B, K]

        return samples, scores
