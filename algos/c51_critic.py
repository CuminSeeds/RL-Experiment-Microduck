"""Distributional C51 Twin-Q Critic (100% Pure PyTorch) for 15-DoF Bipedal Off-Policy RL.

Replaces unstable scalar MSE Bellman regression with C51 categorical value projection
(Bellemare et al. 2017; FastTD3 / FastSAC style) + LayerNorm to eliminate Q-value explosion
on high-DoF contact-rich legged locomotion.

Also provides a `use_scalar_q=True` mode sharing the exact same MLP+LayerNorm architecture
so our 5-minute Scalar-Q vs C51-Q debugging comparison is a 100% controlled ablation.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from algos.networks import build_mlp


class C51TwinQCritic(nn.Module):
    """Twin Q-networks supporting both C51 Distributional (101 atoms) and Scalar-MSE ablation."""

    def __init__(
        self,
        critic_obs_dim: int,
        action_dim: int,
        hidden_dims: Sequence[int] = (512, 256, 128),
        activation: str = "elu",
        use_layer_norm: bool = True,
        num_atoms: int = 101,
        v_min: float = -15.0,
        v_max: float = 25.0,
        use_scalar_q: bool = False,
    ) -> None:
        super().__init__()
        self.critic_obs_dim = critic_obs_dim
        self.action_dim = action_dim
        self.use_scalar_q = bool(use_scalar_q)
        self.num_atoms = 1 if self.use_scalar_q else int(num_atoms)
        self.v_min = float(v_min)
        self.v_max = float(v_max)

        in_dim = critic_obs_dim + action_dim
        self.q1_net = build_mlp(in_dim, hidden_dims, self.num_atoms, activation=activation, use_layer_norm=use_layer_norm)
        self.q2_net = build_mlp(in_dim, hidden_dims, self.num_atoms, activation=activation, use_layer_norm=use_layer_norm)

        support = torch.linspace(self.v_min, self.v_max, max(2, int(num_atoms)), dtype=torch.float32)
        self.register_buffer("support", support)
        self.delta_z = (self.v_max - self.v_min) / max(1, int(num_atoms) - 1)

    def forward_logits(self, critic_obs: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([critic_obs, actions], dim=-1)
        return self.q1_net(x), self.q2_net(x)

    def q_values(self, critic_obs: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return expected scalar Q1(s,a), Q2(s,a) of shape [B, 1]."""
        out1, out2 = self.forward_logits(critic_obs, actions)
        if self.use_scalar_q:
            return out1, out2
        p1 = F.softmax(out1, dim=-1)
        p2 = F.softmax(out2, dim=-1)
        q1 = (p1 * self.support).sum(dim=-1, keepdim=True)
        q2 = (p2 * self.support).sum(dim=-1, keepdim=True)
        return q1, q2

    def min_q(self, critic_obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        q1, q2 = self.q_values(critic_obs, actions)
        return torch.minimum(q1, q2)

    @torch.no_grad()
    def project_distribution(
        self,
        next_logits: torch.Tensor,
        rewards: torch.Tensor,
        terminated: torch.Tensor,
        gamma: float,
        entropy_bonus: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact C51 categorical Bellman projection onto fixed support z_i in [v_min, v_max].

        Args:
            next_logits: [B, num_atoms] target critic logits at (s', a').
            rewards: [B, 1] immediate rewards.
            terminated: [B, 1] 1.0 only for true terminal states (falls/NaN), 0.0 otherwise.
            gamma: Discount factor.
            entropy_bonus: Optional [B, 1] soft entropy term (-alpha * log_pi(a'|s')) for SAC.
        Returns:
            Projected target probability distribution of shape [B, num_atoms].
        """
        batch_size = next_logits.shape[0]
        next_probs = F.softmax(next_logits, dim=-1)  # [B, A]
        eff_rew = rewards if entropy_bonus is None else (rewards + gamma * (1.0 - terminated) * entropy_bonus)
        tz = eff_rew + gamma * (1.0 - terminated) * self.support.unsqueeze(0)  # [B, A]
        tz = torch.clamp(tz, self.v_min, self.v_max)

        b = (tz - self.v_min) / self.delta_z
        lower = b.floor().long()
        upper = b.ceil().long()

        # Handle exact integer landing (lower == upper) safely
        eq_mask = upper == lower
        lower_safe = torch.where(eq_mask & (lower > 0), lower - 1, lower)
        upper_safe = torch.where(eq_mask & (lower == 0), upper + 1, upper)

        m = torch.zeros_like(next_probs)
        offset = torch.arange(batch_size, device=next_probs.device).unsqueeze(1) * self.num_atoms

        m_flat = m.view(-1)
        m_flat.index_add_(0, (lower_safe + offset).view(-1), (next_probs * (upper.float() - b)).view(-1))
        m_flat.index_add_(0, (upper_safe + offset).view(-1), (next_probs * (b - lower.float())).view(-1))
        # Ensure exact landing weight isn't dropped
        if eq_mask.any():
            m_flat.index_add_(0, (lower + offset)[eq_mask], next_probs[eq_mask])
        return m / m.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    def distributional_loss(
        self,
        critic_obs: torch.Tensor,
        actions: torch.Tensor,
        target_probs_1: torch.Tensor,
        target_probs_2: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Cross-entropy loss for both Q heads against projected target distributions."""
        logits1, logits2 = self.forward_logits(critic_obs, actions)
        log_p1 = F.log_softmax(logits1, dim=-1)
        log_p2 = F.log_softmax(logits2, dim=-1)
        loss1 = -(target_probs_1 * log_p1).sum(dim=-1).mean()
        loss2 = -(target_probs_2 * log_p2).sum(dim=-1).mean()
        with torch.no_grad():
            q1 = (log_p1.exp() * self.support).sum(dim=-1).mean()
            q2 = (log_p2.exp() * self.support).sum(dim=-1).mean()
        return loss1 + loss2, q1, q2
