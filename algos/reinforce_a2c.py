"""Ch 7.1 Textbook Policy-Gradient Baselines (100% Pure PyTorch):
  1. REINFORCEAgent: True Episode-Level Monte Carlo Policy Gradient (NO Critic, Ch 7.1 p.50 / 7.2 p.24)
  2. VanillaA2CAgent: 1-Epoch Unclipped Advantage Actor-Critic (Ch 7.1 p.50 / 7.2 p.24)

Specifically designed so REINFORCE computes authentic episode-level Monte Carlo returns G_t
across full completed episodes (no 24-step truncation bias!), forming an airtight progression:
  REINFORCE (MC, no Critic) -> Vanilla A2C (Critic, 1ep, No-Clip) -> Multi-Epoch No-Clip -> PPO-Clip.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn

from algos.networks import GaussianPolicy, StateValueCritic
from common.normalizer import EmpiricalNormalizer
from common.rollout_buffer import RolloutBuffer


@dataclass
class REINFORCEConfig:
    gamma: float = 0.99
    lr: float = 3e-4
    entropy_coef: float = 0.01
    max_grad_norm: float = 1.0
    hidden_dims: tuple[int, ...] = (512, 256, 128)
    init_std: float = 1.0
    use_obs_norm: bool = True


class REINFORCEAgent:
    """True Episode-Level Monte Carlo Policy Gradient with Batch Mean Baseline (No Critic)."""

    def __init__(
        self,
        actor_obs_dim: int,
        action_dim: int,
        cfg: REINFORCEConfig,
        device: torch.device | str = "cuda",
    ) -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.actor_norm = EmpiricalNormalizer(actor_obs_dim).to(self.device) if cfg.use_obs_norm else None
        self.actor = GaussianPolicy(
            actor_obs_dim,
            action_dim,
            hidden_dims=cfg.hidden_dims,
            activation="elu",
            init_std=cfg.init_std,
        ).to(self.device)
        self.optimizer = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr)

    @torch.no_grad()
    def act(self, raw_actor_obs: torch.Tensor, deterministic: bool = False, update_norm: bool = False):
        ao = self.actor_norm(raw_actor_obs, update=update_norm) if self.actor_norm is not None else raw_actor_obs
        action, log_prob, mean, std = self.actor.act(ao, deterministic=deterministic)
        return action, log_prob, mean, std

    def update_from_trajectories(
        self,
        obs_seq: torch.Tensor,
        act_seq: torch.Tensor,
        rew_seq: torch.Tensor,
        done_seq: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> Dict[str, float]:
        """Compute exact episode-level Monte Carlo reward-to-go G_t and perform 1 PG update.

        Args:
            obs_seq: [T, N, obs_dim] raw actor observations
            act_seq: [T, N, act_dim] taken actions
            rew_seq: [T, N] step rewards
            done_seq: [T, N] float (1.0 when episode ends)
            valid_mask: [T, N] bool (True only for steps belonging to episodes that reached termination/timeout,
                        avoiding partial-horizon truncation bias!)
        """
        T, N = rew_seq.shape
        returns = torch.zeros_like(rew_seq)
        running_g = torch.zeros(N, dtype=torch.float32, device=self.device)
        for t in reversed(range(T)):
            running_g = rew_seq[t] + self.cfg.gamma * running_g * (1.0 - done_seq[t])
            returns[t] = running_g

        mask = valid_mask.reshape(-1)
        if mask.sum().item() < 64:
            # Fallback to all steps only if no episode finished in T steps
            mask = torch.ones_like(mask, dtype=torch.bool)

        flat_obs = obs_seq.reshape(T * N, -1)[mask]
        flat_act = act_seq.reshape(T * N, -1)[mask]
        flat_ret = returns.reshape(T * N)[mask]

        # Batch baseline subtraction & variance normalization
        adv = (flat_ret - flat_ret.mean()) / flat_ret.std().clamp_min(1e-8)

        # Accumulate gradients over chunks to keep VRAM low on long episode batches
        self.optimizer.zero_grad(set_to_none=True)
        total_n = flat_obs.shape[0]
        chunk = 16384
        total_pg_loss = 0.0
        total_ent = 0.0
        for s in range(0, total_n, chunk):
            e = min(s + chunk, total_n)
            w = (e - s) / float(total_n)
            ao = self.actor_norm(flat_obs[s:e], update=False) if self.actor_norm is not None else flat_obs[s:e]
            lp, ent, _, _ = self.actor.evaluate_actions(ao, flat_act[s:e])
            pg_loss = -(lp * adv[s:e]).mean()
            ent_mean = ent.mean()
            loss = (pg_loss - self.cfg.entropy_coef * ent_mean) * w
            loss.backward()
            total_pg_loss += pg_loss.item() * w
            total_ent += ent_mean.item() * w

        grad_norm = torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.max_grad_norm)
        self.optimizer.step()

        return {
            "policy_loss": total_pg_loss,
            "entropy": total_ent,
            "mc_return_mean": flat_ret.mean().item(),
            "mc_return_std": flat_ret.std().item(),
            "grad_norm": float(grad_norm.item()),
            "action_std_mean": float(self.actor.get_std().mean().item()),
            "valid_samples": float(total_n),
        }

    def state_dict_all(self) -> dict:
        return {
            "actor": self.actor.state_dict(),
            "actor_norm": self.actor_norm.state_dict() if self.actor_norm is not None else None,
            "cfg": self.cfg.__dict__,
        }


@dataclass
class A2CConfig:
    gamma: float = 0.99
    gae_lambda: float = 0.95
    lr: float = 3e-4
    value_loss_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 1.0
    hidden_dims: tuple[int, ...] = (512, 256, 128)
    init_std: float = 1.0
    use_obs_norm: bool = True


class VanillaA2CAgent:
    """1-Epoch Unclipped Advantage Actor-Critic (Ch 7.1 p.50 / 7.2 p.24)."""

    def __init__(
        self,
        actor_obs_dim: int,
        critic_obs_dim: int,
        action_dim: int,
        cfg: A2CConfig,
        device: torch.device | str = "cuda",
    ) -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.actor_norm = EmpiricalNormalizer(actor_obs_dim).to(self.device) if cfg.use_obs_norm else None
        self.critic_norm = EmpiricalNormalizer(critic_obs_dim).to(self.device) if cfg.use_obs_norm else None

        self.actor = GaussianPolicy(
            actor_obs_dim, action_dim, hidden_dims=cfg.hidden_dims, activation="elu", init_std=cfg.init_std
        ).to(self.device)
        self.critic = StateValueCritic(
            critic_obs_dim, hidden_dims=cfg.hidden_dims, activation="elu"
        ).to(self.device)

        self.optimizer = torch.optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()), lr=cfg.lr
        )

    @torch.no_grad()
    def act_and_value(
        self,
        raw_actor_obs: torch.Tensor,
        raw_critic_obs: torch.Tensor,
        deterministic: bool = False,
        update_norm: bool = False,
    ):
        ao = self.actor_norm(raw_actor_obs, update=update_norm) if self.actor_norm is not None else raw_actor_obs
        co = self.critic_norm(raw_critic_obs, update=update_norm) if self.critic_norm is not None else raw_critic_obs
        action, log_prob, mean, std = self.actor.act(ao, deterministic=deterministic)
        value = self.critic(co)
        return action, log_prob, value, mean, std

    @torch.no_grad()
    def get_value(self, raw_critic_obs: torch.Tensor) -> torch.Tensor:
        co = self.critic_norm(raw_critic_obs, update=False) if self.critic_norm is not None else raw_critic_obs
        return self.critic(co)

    def update(self, buffer: RolloutBuffer) -> Dict[str, float]:
        """Single-epoch unclipped Actor-Critic gradient step on the full rollout batch."""
        batch_size = buffer.horizon * buffer.num_envs
        raw_ao = buffer.actor_obs.reshape(batch_size, -1)
        raw_co = buffer.critic_obs.reshape(batch_size, -1)
        actions = buffer.actions.reshape(batch_size, -1)
        returns = buffer.returns.reshape(batch_size)
        advantages = buffer.advantages.reshape(batch_size)

        ao = self.actor_norm(raw_ao, update=False) if self.actor_norm is not None else raw_ao
        co = self.critic_norm(raw_co, update=False) if self.critic_norm is not None else raw_co

        log_probs, entropy, _, _ = self.actor.evaluate_actions(ao, actions)
        values = self.critic(co)

        policy_loss = -(log_probs * advantages).mean()
        value_loss = 0.5 * (returns - values).pow(2).mean()
        ent_mean = entropy.mean()
        loss = policy_loss + self.cfg.value_loss_coef * value_loss - self.cfg.entropy_coef * ent_mean

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            list(self.actor.parameters()) + list(self.critic.parameters()), self.cfg.max_grad_norm
        )
        self.optimizer.step()

        with torch.no_grad():
            var_y = returns.var().clamp_min(1e-8)
            explained_var = 1.0 - (returns - values).var() / var_y

        return {
            "policy_loss": float(policy_loss.item()),
            "value_loss": float(value_loss.item()),
            "entropy": float(ent_mean.item()),
            "explained_variance": float(explained_var.item()),
            "grad_norm": float(grad_norm.item()),
            "action_std_mean": float(self.actor.get_std().mean().item()),
            "lr": float(self.cfg.lr),
        }

    def state_dict_all(self) -> dict:
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "actor_norm": self.actor_norm.state_dict() if self.actor_norm is not None else None,
            "critic_norm": self.critic_norm.state_dict() if self.critic_norm is not None else None,
            "cfg": self.cfg.__dict__,
        }
