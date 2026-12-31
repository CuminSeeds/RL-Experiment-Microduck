"""Core Pure-PyTorch Neural Network Architectures for MicroDuck 15-DoF Control.

Includes:
  - build_mlp: Configurable ELU / SiLU / ReLU MLP with optional LayerNorm
  - GaussianPolicy: State-independent log-std Gaussian policy (PPO / A2C / REINFORCE)
  - StateValueCritic: Privileged/symmetric V(s) critic (PPO / A2C)
  - TanhGaussianPolicy: Scaled Tanh-squashed Gaussian policy with stable Jacobian (C51-SAC)
  - DiagonalGaussianPolicy: State-dependent diagonal Gaussian (C51-AWAC, NaN-free log_prob on offline actions)
  - ExportableONNXActor: Fuses EmpiricalNormalizer + deterministic Actor for 50 Hz edge ONNX deployment
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from common.normalizer import EmpiricalNormalizer


def _get_activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "elu":
        return nn.ELU()
    if name == "silu":
        return nn.SiLU()
    if name == "relu":
        return nn.ReLU()
    if name == "tanh":
        return nn.Tanh()
    raise ValueError(f"Unsupported activation: {name}")


def build_mlp(
    in_dim: int,
    hidden_dims: Sequence[int],
    out_dim: int,
    activation: str = "elu",
    use_layer_norm: bool = False,
) -> nn.Sequential:
    """Build a feedforward MLP with optional LayerNorm after each hidden linear layer."""
    layers: list[nn.Module] = []
    prev = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(prev, h))
        if use_layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(_get_activation(activation))
        prev = h
    layers.append(nn.Linear(prev, out_dim))
    return nn.Sequential(*layers)


class GaussianPolicy(nn.Module):
    """Diagonal Gaussian actor with state-independent learnable std (PPO / A2C / REINFORCE)."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dims: Sequence[int] = (512, 256, 128),
        activation: str = "elu",
        init_std: float = 1.0,
        min_std: float = 0.05,
        max_std: float = 2.5,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.min_std = float(min_std)
        self.max_std = float(max_std)

        self.net = build_mlp(obs_dim, hidden_dims, act_dim, activation=activation, use_layer_norm=False)
        self.log_std = nn.Parameter(torch.full((act_dim,), math.log(init_std), dtype=torch.float32))

    def get_std(self) -> torch.Tensor:
        return torch.clamp(self.log_std.exp(), min=self.min_std, max=self.max_std)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean = self.net(obs)
        std = self.get_std().expand_as(mean)
        return mean, std

    def act(self, obs: torch.Tensor, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, std = self.forward(obs)
        if deterministic:
            log_prob = torch.zeros(obs.shape[0], device=obs.device, dtype=obs.dtype)
            return mean, log_prob, mean, std
        dist = Normal(mean, std)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        return action, log_prob, mean, std

    def evaluate_actions(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, std = self.forward(obs)
        dist = Normal(mean, std)
        log_prob = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_prob, entropy, mean, std


class StateValueCritic(nn.Module):
    """State-value network V(s) for Asymmetric / Symmetric PPO and A2C."""

    def __init__(
        self,
        obs_dim: int,
        hidden_dims: Sequence[int] = (512, 256, 128),
        activation: str = "elu",
        use_layer_norm: bool = False,
    ) -> None:
        super().__init__()
        self.net = build_mlp(obs_dim, hidden_dims, 1, activation=activation, use_layer_norm=use_layer_norm)

    def forward(self, critic_obs: torch.Tensor) -> torch.Tensor:
        return self.net(critic_obs).squeeze(-1)


class TanhGaussianPolicy(nn.Module):
    """Scaled Tanh-squashed Gaussian policy with numerically stable log-prob Jacobian (C51-SAC).

    Outputs actions in (-action_scale, +action_scale) to cover MicroDuck's full radian joint range
    (including head_yaw ±2.96 rad) without saturation.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dims: Sequence[int] = (512, 256, 128),
        activation: str = "elu",
        use_layer_norm: bool = True,
        action_scale: float = 3.5,
        log_std_min: float = -5.0,
        log_std_max: float = 0.0,
    ) -> None:
        super().__init__()
        self.action_scale = float(action_scale)
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)

        self.trunk = build_mlp(obs_dim, hidden_dims[:-1], hidden_dims[-1], activation=activation, use_layer_norm=use_layer_norm)
        self.act_fn = _get_activation(activation)
        self.mean_head = nn.Linear(hidden_dims[-1], act_dim)
        self.log_std_head = nn.Linear(hidden_dims[-1], act_dim)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.act_fn(self.trunk(obs))
        mean = self.mean_head(h)
        log_std = self.log_std_head(h)
        # Smooth tanh bounding of log_std prevents sudden gradient cliffs
        log_std = self.log_std_min + 0.5 * (self.log_std_max - self.log_std_min) * (torch.tanh(log_std) + 1.0)
        return mean, log_std

    def sample(self, obs: torch.Tensor, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, log_std = self.forward(obs)
        if deterministic:
            action = torch.tanh(mean) * self.action_scale
            log_prob = torch.zeros((obs.shape[0], 1), device=obs.device, dtype=obs.dtype)
            return action, log_prob, mean

        std = log_std.exp()
        eps = torch.randn_like(mean)
        u = mean + std * eps
        y = torch.tanh(u)
        action = y * self.action_scale

        # Stable Gaussian log-prob minus tanh Jacobian in normalized [-1, 1] space:
        # log(1 - tanh^2(u)) = 2 * (log(2) - u - softplus(-2u))
        # (omits constant +log(action_scale) offset so SAC Q targets carry no scale bias)
        normal_lp = -0.5 * (((u - mean) / (std + 1e-8)).pow(2) + 2.0 * log_std + math.log(2.0 * math.pi))
        jacobian = 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))
        log_prob = (normal_lp - jacobian).sum(dim=-1, keepdim=True)
        return action, log_prob, mean


class DiagonalGaussianPolicy(nn.Module):
    """State-dependent diagonal Gaussian policy for C51-AWAC (Ch 7.2 p.31 / Nair et al. 2020).

    Evaluates exact closed-form Gaussian log_prob(a_buf | o) on arbitrary offline PPO actions
    without atanh boundary singularities, while smoothly bounding mean inside [-action_scale, action_scale].
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dims: Sequence[int] = (512, 256, 128),
        activation: str = "elu",
        use_layer_norm: bool = True,
        action_scale: float = 3.5,
        log_std_min: float = -4.0,
        log_std_max: float = 0.5,
    ) -> None:
        super().__init__()
        self.action_scale = float(action_scale)
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)

        self.trunk = build_mlp(obs_dim, hidden_dims[:-1], hidden_dims[-1], activation=activation, use_layer_norm=use_layer_norm)
        self.act_fn = _get_activation(activation)
        self.mean_head = nn.Linear(hidden_dims[-1], act_dim)
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.5, dtype=torch.float32))

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.act_fn(self.trunk(obs))
        raw_mean = self.mean_head(h)
        mean = self.action_scale * torch.tanh(raw_mean / self.action_scale)
        log_std = torch.clamp(self.log_std, self.log_std_min, self.log_std_max)
        std = log_std.exp().expand_as(mean)
        return mean, std

    def sample(self, obs: torch.Tensor, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        mean, std = self.forward(obs)
        if deterministic:
            return mean, torch.zeros((obs.shape[0], 1), device=obs.device, dtype=obs.dtype)
        dist = Normal(mean, std)
        action = torch.clamp(dist.rsample(), -self.action_scale, self.action_scale)
        log_prob = dist.log_prob(action).sum(dim=-1, keepdim=True)
        return action, log_prob

    def log_prob(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        mean, std = self.forward(obs)
        dist = Normal(mean, std)
        return dist.log_prob(actions).sum(dim=-1, keepdim=True)


class ExportableONNXActor(nn.Module):
    """Deployable 65D-input deterministic Actor fusing EmpiricalNormalizer for 50 Hz ONNX export."""

    def __init__(self, normalizer: EmpiricalNormalizer, actor_net: nn.Module, tanh_scale: float | None = None) -> None:
        super().__init__()
        self.register_buffer("mean", normalizer.mean.detach().clone())
        self.register_buffer("std", (normalizer.std + 1e-8).detach().clone())
        self.clip = float(normalizer.clip)
        self.actor_net = actor_net
        self.tanh_scale = tanh_scale

    def forward(self, raw_actor_obs: torch.Tensor) -> torch.Tensor:
        x = (raw_actor_obs - self.mean) / self.std
        if self.clip > 0.0:
            x = torch.clamp(x, -self.clip, self.clip)
        out = self.actor_net(x)
        if isinstance(out, tuple):
            out = out[0]
        if self.tanh_scale is not None:
            out = torch.tanh(out) * self.tanh_scale
        return out
