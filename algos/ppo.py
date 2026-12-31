"""Asymmetric PPO-Clip with KL-Adaptive LR & Raw-Obs Bilateral Mirror Loss (100% Pure PyTorch).

Supports every flagship & ablation configuration in our v4 experimental design:
  - Asymmetric Actor (65D deployable) / Critic (80D privileged) OR Symmetric Critic (`symmetric_critic=True`)
  - PPO-Clip (`clip_param=0.2`) OR Multi-Epoch Unclipped PG (`clip_param=1e9`, E1 controlled ablation)
  - Clipped Value Function Loss (`use_clipped_value_loss=True`)
  - Closed-Form Diagonal Gaussian KL-Adaptive LR (`adaptive_lr=True`, `desired_kl=0.01`) OR Fixed LR
  - Raw-Obs Bilateral Mirror Symmetry Regularization (`mirror_loss_coef > 0`, applied BEFORE EmpiricalNormalizer
    with stop-grad on the reference branch so left/right gait cannot collapse toward zero)
  - Ch 7.1 p.37 GAE estimators (`gae_lambda = 0.0` TD(0), `0.95` TD(lambda), `1.0` 24-step n-step TD)
  - Ch 7.1 p.10/11/23 hyperparameter ablations (`gamma`, `entropy_coef`)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn

from algos.networks import GaussianPolicy, StateValueCritic
from common.normalizer import EmpiricalNormalizer
from common.rollout_buffer import RolloutBuffer
from common.symmetry import BilateralSymmetry


@dataclass
class PPOConfig:
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_param: float = 0.2
    use_clipped_value_loss: bool = True
    value_loss_coef: float = 1.0
    entropy_coef: float = 0.01
    num_learning_epochs: int = 5
    num_mini_batches: int = 4
    learning_rate: float = 1e-3
    adaptive_lr: bool = True
    desired_kl: float = 0.01
    min_lr: float = 1e-5
    max_lr: float = 1e-2
    max_grad_norm: float = 1.0
    hidden_dims: tuple[int, ...] = (512, 256, 128)
    init_std: float = 1.0
    use_obs_norm: bool = True
    symmetric_critic: bool = False
    mirror_loss_coef: float = 0.0


class AsymmetricPPOAgent:
    """100% Pure PyTorch Asymmetric PPO-Clip Agent."""

    def __init__(
        self,
        actor_obs_dim: int,
        critic_obs_dim: int,
        action_dim: int,
        cfg: PPOConfig,
        device: torch.device | str = "cuda",
    ) -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.effective_critic_dim = actor_obs_dim if cfg.symmetric_critic else critic_obs_dim
        self.lr = float(cfg.learning_rate)

        self.actor_norm = EmpiricalNormalizer(actor_obs_dim).to(self.device) if cfg.use_obs_norm else None
        self.critic_norm = (
            EmpiricalNormalizer(self.effective_critic_dim).to(self.device) if cfg.use_obs_norm else None
        )

        self.actor = GaussianPolicy(
            actor_obs_dim,
            action_dim,
            hidden_dims=cfg.hidden_dims,
            activation="elu",
            init_std=cfg.init_std,
        ).to(self.device)
        self.critic = StateValueCritic(
            self.effective_critic_dim,
            hidden_dims=cfg.hidden_dims,
            activation="elu",
        ).to(self.device)

        self.symmetry = BilateralSymmetry(device=self.device) if cfg.mirror_loss_coef > 0.0 else None

        self.optimizer = torch.optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()),
            lr=self.lr,
        )

    def _select_critic_obs(self, raw_actor_obs: torch.Tensor, raw_critic_obs: torch.Tensor) -> torch.Tensor:
        return raw_actor_obs if self.cfg.symmetric_critic else raw_critic_obs

    @torch.no_grad()
    def act_and_value(
        self,
        raw_actor_obs: torch.Tensor,
        raw_critic_obs: torch.Tensor,
        deterministic: bool = False,
        update_norm: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        c_raw = self._select_critic_obs(raw_actor_obs, raw_critic_obs)
        ao = self.actor_norm(raw_actor_obs, update=update_norm) if self.actor_norm is not None else raw_actor_obs
        co = self.critic_norm(c_raw, update=update_norm) if self.critic_norm is not None else c_raw
        action, log_prob, mean, std = self.actor.act(ao, deterministic=deterministic)
        value = self.critic(co)
        return action, log_prob, value, mean, std

    @torch.no_grad()
    def get_value(self, raw_actor_obs: torch.Tensor, raw_critic_obs: torch.Tensor) -> torch.Tensor:
        c_raw = self._select_critic_obs(raw_actor_obs, raw_critic_obs)
        co = self.critic_norm(c_raw, update=False) if self.critic_norm is not None else c_raw
        return self.critic(co)

    @staticmethod
    def _analytical_gaussian_kl(
        old_mu: torch.Tensor,
        old_std: torch.Tensor,
        new_mu: torch.Tensor,
        new_std: torch.Tensor,
    ) -> torch.Tensor:
        """Exact closed-form KL(N(old_mu, old_std^2) || N(new_mu, new_std^2)) summed over action dims."""
        kl = (
            torch.log(new_std / (old_std + 1e-8) + 1e-8)
            + (old_std.pow(2) + (old_mu - new_mu).pow(2)) / (2.0 * new_std.pow(2) + 1e-8)
            - 0.5
        )
        return kl.sum(dim=-1).mean()

    def update(self, buffer: RolloutBuffer) -> Dict[str, float]:
        """Run PPO multi-epoch minibatch updates with KL-adaptive LR and optional mirror loss."""
        n_updates = 0
        sum_pg_loss = 0.0
        sum_v_loss = 0.0
        sum_ent = 0.0
        sum_kl = 0.0
        sum_clip = 0.0
        sum_mirror = 0.0
        sum_gn = 0.0

        for batch in buffer.mini_batch_generator(self.cfg.num_mini_batches, self.cfg.num_learning_epochs):
            raw_ao = batch["actor_obs"]
            raw_co = self._select_critic_obs(raw_ao, batch["critic_obs"])
            actions = batch["actions"]
            old_lp = batch["old_log_probs"]
            old_val = batch["old_values"]
            returns = batch["returns"]
            advantages = batch["advantages"]
            old_mu = batch["old_action_mean"]
            old_std = batch["old_action_std"]

            ao = self.actor_norm(raw_ao, update=False) if self.actor_norm is not None else raw_ao
            co = self.critic_norm(raw_co, update=False) if self.critic_norm is not None else raw_co

            new_lp, entropy, new_mu, new_std = self.actor.evaluate_actions(ao, actions)
            values = self.critic(co)

            # Analytical KL & adaptive learning rate (matching MicroduckRlCfg schedule)
            with torch.no_grad():
                kl_mean = self._analytical_gaussian_kl(old_mu, old_std, new_mu, new_std)
                if self.cfg.adaptive_lr and self.cfg.desired_kl > 0.0:
                    kl_val = kl_mean.item()
                    if kl_val > self.cfg.desired_kl * 2.0:
                        self.lr = max(self.cfg.min_lr, self.lr / 1.5)
                        for pg in self.optimizer.param_groups:
                            pg["lr"] = self.lr
                    elif 0.0 < kl_val < self.cfg.desired_kl * 0.5:
                        self.lr = min(self.cfg.max_lr, self.lr * 1.5)
                        for pg in self.optimizer.param_groups:
                            pg["lr"] = self.lr

            # PPO-Clip surrogate objective (clamp log_ratio exponent for numerical safety under No-Clip ablation)
            log_ratio = torch.clamp(new_lp - old_lp, min=-20.0, max=20.0)
            ratio = torch.exp(log_ratio)
            surr1 = -advantages * ratio
            if self.cfg.clip_param < 1e6:
                surr2 = -advantages * torch.clamp(ratio, 1.0 - self.cfg.clip_param, 1.0 + self.cfg.clip_param)
                policy_loss = torch.maximum(surr1, surr2).mean()
                clip_frac = ((ratio - 1.0).abs() > self.cfg.clip_param).float().mean()
            else:
                # Multi-Epoch Unclipped PG ablation (E1 controlled experiment for Ch 7.1 p.50)
                policy_loss = surr1.mean()
                clip_frac = torch.zeros((), device=self.device)

            # Clipped Value Loss
            if self.cfg.use_clipped_value_loss and self.cfg.clip_param < 1e6:
                val_clipped = old_val + torch.clamp(values - old_val, -self.cfg.clip_param, self.cfg.clip_param)
                v_loss_unclipped = (returns - values).pow(2)
                v_loss_clipped = (returns - val_clipped).pow(2)
                value_loss = 0.5 * torch.maximum(v_loss_unclipped, v_loss_clipped).mean()
            else:
                value_loss = 0.5 * (returns - values).pow(2).mean()

            # Optional Raw-Obs Bilateral Mirror Loss (mirror raw obs BEFORE normalizer + stop-grad target)
            mirror_loss = torch.zeros((), device=self.device)
            if self.symmetry is not None and self.cfg.mirror_loss_coef > 0.0:
                raw_ao_sym = self.symmetry.mirror_obs(raw_ao)
                ao_sym = self.actor_norm(raw_ao_sym, update=False) if self.actor_norm is not None else raw_ao_sym
                mu_sym, _ = self.actor.forward(ao_sym)
                target_mu_sym = self.symmetry.mirror_actions(new_mu.detach())
                mirror_loss = (mu_sym - target_mu_sym).pow(2).mean()

            ent_mean = entropy.mean()
            total_loss = (
                policy_loss
                + self.cfg.value_loss_coef * value_loss
                - self.cfg.entropy_coef * ent_mean
                + self.cfg.mirror_loss_coef * mirror_loss
            )

            self.optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                list(self.actor.parameters()) + list(self.critic.parameters()),
                self.cfg.max_grad_norm,
            )
            self.optimizer.step()

            n_updates += 1
            sum_pg_loss += float(policy_loss.item())
            sum_v_loss += float(value_loss.item())
            sum_ent += float(ent_mean.item())
            sum_kl += float(kl_mean.item())
            sum_clip += float(clip_frac.item())
            sum_mirror += float(mirror_loss.item())
            sum_gn += float(grad_norm.item())

        with torch.no_grad():
            flat_ret = buffer.returns.reshape(-1)
            flat_val = buffer.values.reshape(-1)
            var_y = flat_ret.var().clamp_min(1e-8)
            explained_var = 1.0 - (flat_ret - flat_val).var() / var_y

        return {
            "policy_loss": sum_pg_loss / max(1, n_updates),
            "value_loss": sum_v_loss / max(1, n_updates),
            "entropy": sum_ent / max(1, n_updates),
            "approx_kl": sum_kl / max(1, n_updates),
            "clip_frac": sum_clip / max(1, n_updates),
            "mirror_loss": sum_mirror / max(1, n_updates),
            "explained_variance": float(explained_var.item()),
            "grad_norm": sum_gn / max(1, n_updates),
            "action_std_mean": float(self.actor.get_std().mean().item()),
            "lr": float(self.lr),
        }

    def state_dict_all(self) -> dict:
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "actor_norm": self.actor_norm.state_dict() if self.actor_norm is not None else None,
            "critic_norm": self.critic_norm.state_dict() if self.critic_norm is not None else None,
            "lr": self.lr,
            "cfg": self.cfg.__dict__,
        }

    def load_state_dict_all(self, ckpt: dict) -> None:
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        if self.actor_norm is not None and ckpt.get("actor_norm") is not None:
            self.actor_norm.load_state_dict(ckpt["actor_norm"])
        if self.critic_norm is not None and ckpt.get("critic_norm") is not None:
            self.critic_norm.load_state_dict(ckpt["critic_norm"])
        if "lr" in ckpt:
            self.lr = float(ckpt["lr"])
            for pg in self.optimizer.param_groups:
                pg["lr"] = self.lr
