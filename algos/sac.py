"""Asymmetric C51-SAC Agent (100% Pure PyTorch) for 15-DoF Bipedal Control.

Bridges Ch 7.1 DQN (Experience Replay + Target Network) to continuous 15-DoF control via:
  - Asymmetric Actor-Critic: 65D deployable Actor + Privileged C51 Twin-Q Critic
  - C51 Distributional Critic (101 atoms) + LayerNorm + Large Batch (with Scalar-Q ablation switch)
  - Bounded Automatic Entropy Temperature alpha (prevents alpha collapse)
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn.functional as F

from algos.c51_critic import C51TwinQCritic
from algos.networks import TanhGaussianPolicy
from common.normalizer import EmpiricalNormalizer


@dataclass
class SACConfig:
    gamma: float = 0.99
    tau: float = 0.005
    lr_actor: float = 3e-4
    lr_critic: float = 3e-4
    lr_alpha: float = 1e-3
    alpha_init: float = 0.003
    alpha_min: float = 1e-4
    alpha_max: float = 0.02
    target_entropy: float | None = None
    critic_entropy_backup: bool = False  # Pure return Q-target prevents suicidal negative-entropy Q in dt=0.02 bipedal MDPs
    action_scale: float = 3.5
    max_grad_norm: float = 10.0
    policy_delay: int = 2
    num_atoms: int = 101
    v_min: float = -15.0
    v_max: float = 25.0
    use_scalar_q: bool = False
    hidden_dims: tuple[int, ...] = (512, 256, 128)


class AsymmetricC51SAC:
    """Pure PyTorch Asymmetric Distributional C51-SAC."""

    def __init__(
        self,
        actor_obs_dim: int,
        critic_obs_dim: int,
        action_dim: int,
        cfg: SACConfig,
        device: torch.device | str = "cuda",
    ) -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.action_dim = action_dim
        self.update_step = 0

        self.actor_norm = EmpiricalNormalizer(actor_obs_dim).to(self.device)
        self.critic_norm = EmpiricalNormalizer(critic_obs_dim).to(self.device)

        self.actor = TanhGaussianPolicy(
            actor_obs_dim,
            action_dim,
            hidden_dims=cfg.hidden_dims,
            activation="elu",
            use_layer_norm=True,
            action_scale=cfg.action_scale,
        ).to(self.device)

        self.critic = C51TwinQCritic(
            critic_obs_dim,
            action_dim,
            hidden_dims=cfg.hidden_dims,
            activation="elu",
            use_layer_norm=True,
            num_atoms=cfg.num_atoms,
            v_min=cfg.v_min,
            v_max=cfg.v_max,
            use_scalar_q=cfg.use_scalar_q,
        ).to(self.device)
        self.critic_target = copy.deepcopy(self.critic).to(self.device)
        for p in self.critic_target.parameters():
            p.requires_grad_(False)

        self.target_entropy = -float(action_dim) if cfg.target_entropy is None else float(cfg.target_entropy)
        self.log_alpha = torch.tensor(math.log(cfg.alpha_init), dtype=torch.float32, device=self.device, requires_grad=True)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr_actor)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.lr_critic)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=cfg.lr_alpha)

    @property
    def alpha(self) -> torch.Tensor:
        return torch.clamp(self.log_alpha.exp(), self.cfg.alpha_min, self.cfg.alpha_max)

    @torch.no_grad()
    def select_action(self, raw_actor_obs: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        obs_n = self.actor_norm(raw_actor_obs, update=False)
        action, _, _ = self.actor.sample(obs_n, deterministic=deterministic)
        return action

    def update(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Single gradient update step on a GPU minibatch (returns GPU scalar tensors — zero mid-loop sync)."""
        self.update_step += 1
        ao = self.actor_norm(batch["actor_obs"], update=False)
        co = self.critic_norm(batch["critic_obs"], update=False)
        nao = self.actor_norm(batch["next_actor_obs"], update=False)
        nco = self.critic_norm(batch["next_critic_obs"], update=False)
        act = batch["actions"]
        rew = batch["rewards"]
        term = batch["terminated"]

        alpha_det = self.alpha.detach()

        # --- 1. Critic update ---
        with torch.no_grad():
            next_act, next_lp, _ = self.actor.sample(nao, deterministic=False)
            ent_bonus = (-alpha_det * next_lp) if self.cfg.critic_entropy_backup else None
            if self.cfg.use_scalar_q:
                tq1, tq2 = self.critic_target.q_values(nco, next_act)
                next_v = torch.minimum(tq1, tq2) if ent_bonus is None else (torch.minimum(tq1, tq2) + ent_bonus)
                target_q = rew + self.cfg.gamma * (1.0 - term) * next_v
            else:
                tlog1, tlog2 = self.critic_target.forward_logits(nco, next_act)
                # Twin-Q clipped double Q in distributional space: pick logits of the lower expected Q per sample
                tq1 = (F.softmax(tlog1, dim=-1) * self.critic_target.support).sum(dim=-1, keepdim=True)
                tq2 = (F.softmax(tlog2, dim=-1) * self.critic_target.support).sum(dim=-1, keepdim=True)
                min_logits = torch.where(tq1 <= tq2, tlog1, tlog2)
                target_probs = self.critic_target.project_distribution(
                    min_logits, rew, term, self.cfg.gamma, entropy_bonus=ent_bonus
                )

        if self.cfg.use_scalar_q:
            q1, q2 = self.critic.q_values(co, act)
            critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
            q1_mean = q1.detach().mean()
            q2_mean = q2.detach().mean()
        else:
            critic_loss, q1_mean, q2_mean = self.critic.distributional_loss(co, act, target_probs, target_probs)

        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        critic_gn = torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.cfg.max_grad_norm)
        self.critic_opt.step()

        # Soft target update
        with torch.no_grad():
            for p, pt in zip(self.critic.parameters(), self.critic_target.parameters()):
                pt.data.mul_(1.0 - self.cfg.tau).add_(p.data, alpha=self.cfg.tau)

        # --- 2. Delayed Actor & Alpha update ---
        actor_loss = torch.zeros((), device=self.device)
        alpha_loss = torch.zeros((), device=self.device)
        log_prob_mean = torch.zeros((), device=self.device)
        if self.update_step % self.cfg.policy_delay == 0:
            for p in self.critic.parameters():
                p.requires_grad_(False)
            pi_act, pi_lp, pre_tanh = self.actor.sample(ao, deterministic=False)
            q_pi = self.critic.min_q(co, pi_act)
            actor_loss = (alpha_det * pi_lp - q_pi).mean() + 1e-3 * pre_tanh.pow(2).mean()

            self.actor_opt.zero_grad(set_to_none=True)
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.max_grad_norm)
            self.actor_opt.step()

            for p in self.critic.parameters():
                p.requires_grad_(True)

            alpha_loss = -(self.log_alpha * (pi_lp.detach() + self.target_entropy)).mean()
            self.alpha_opt.zero_grad(set_to_none=True)
            alpha_loss.backward()
            self.alpha_opt.step()
            with torch.no_grad():
                self.log_alpha.clamp_(math.log(self.cfg.alpha_min), math.log(self.cfg.alpha_max))
            log_prob_mean = pi_lp.detach().mean()

        return {
            "critic_loss": critic_loss.detach(),
            "actor_loss": actor_loss.detach(),
            "alpha_loss": alpha_loss.detach(),
            "alpha": self.alpha.detach(),
            "q1_mean": q1_mean,
            "q2_mean": q2_mean,
            "critic_grad_norm": critic_gn.detach(),
            "log_prob_mean": log_prob_mean,
        }

    def state_dict_all(self) -> dict:
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "actor_norm": self.actor_norm.state_dict(),
            "critic_norm": self.critic_norm.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "cfg": self.cfg.__dict__,
        }

    def load_state_dict_all(self, ckpt: dict) -> None:
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.critic_target.load_state_dict(ckpt["critic_target"])
        self.actor_norm.load_state_dict(ckpt["actor_norm"])
        self.critic_norm.load_state_dict(ckpt["critic_norm"])
        with torch.no_grad():
            self.log_alpha.copy_(ckpt["log_alpha"].to(self.device))
