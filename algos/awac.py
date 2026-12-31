"""Asymmetric C51-AWAC (Advantage-Weighted Actor-Critic, Ch 7.2 p.31) — 100% Pure PyTorch.

Implements Nair et al. (2020) Offline-to-Online RL directly from Ch 7.2 p.31:
  - Critic: Asymmetric Privileged C51 Distributional Twin-Q (101 atoms + LayerNorm)
  - Actor: 65D Deployable DiagonalGaussianPolicy updated via exponential advantage weighting:
        L_AWAC(phi) = -E_{(o,s,a) ~ D_off U D_on} [ clip(exp((Q(s,a) - V(s)) / beta), 0, w_max) * log pi_phi(a | o) ]
    where V(s) = E_{a' ~ pi(.|o)}[min(Q1, Q2)(s, a')] is estimated via K policy action samples.
  - Supports seamless Offline Pretraining -> Online Fine-Tuning + Q-value overestimation telemetry
    (comparing Critic Q_mean against empirical Monte Carlo return G_t, directly testing Ch 7.2 p.31).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn.functional as F

from algos.c51_critic import C51TwinQCritic
from algos.networks import DiagonalGaussianPolicy
from common.normalizer import EmpiricalNormalizer


@dataclass
class AWACConfig:
    gamma: float = 0.99
    tau: float = 0.005
    lr_actor: float = 3e-4
    lr_critic: float = 3e-4
    beta: float = 0.3  # Advantage temperature calibrated for dt=0.02 return scale
    max_weight: float = 20.0
    num_v_samples: int = 4
    action_scale: float = 3.5
    max_grad_norm: float = 10.0
    weight_decay_actor: float = 1e-4
    num_atoms: int = 101
    v_min: float = -15.0
    v_max: float = 25.0
    use_scalar_q: bool = False
    hidden_dims: tuple[int, ...] = (512, 256, 128)


class AsymmetricC51AWAC:
    """Pure PyTorch Asymmetric C51-AWAC for Flat Offline -> Rough/Backlash Online Fine-Tuning."""

    def __init__(
        self,
        actor_obs_dim: int,
        critic_obs_dim: int,
        action_dim: int,
        cfg: AWACConfig,
        device: torch.device | str = "cuda",
    ) -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.action_dim = action_dim
        self.update_step = 0

        self.actor_norm = EmpiricalNormalizer(actor_obs_dim).to(self.device)
        self.critic_norm = EmpiricalNormalizer(critic_obs_dim).to(self.device)

        self.actor = DiagonalGaussianPolicy(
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

        self.actor_opt = torch.optim.AdamW(
            self.actor.parameters(), lr=cfg.lr_actor, weight_decay=cfg.weight_decay_actor
        )
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.lr_critic)

    @torch.no_grad()
    def select_action(self, raw_actor_obs: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        obs_n = self.actor_norm(raw_actor_obs, update=False)
        action, _ = self.actor.sample(obs_n, deterministic=deterministic)
        return action

    @torch.no_grad()
    def estimate_state_value(self, ao: torch.Tensor, co: torch.Tensor) -> torch.Tensor:
        """Monte Carlo estimate of V(s) = E_{a' ~ pi(.|o)}[min Q(s, a')] with K samples."""
        k = self.cfg.num_v_samples
        bsz = ao.shape[0]
        ao_rep = ao.unsqueeze(1).expand(bsz, k, -1).reshape(bsz * k, -1)
        co_rep = co.unsqueeze(1).expand(bsz, k, -1).reshape(bsz * k, -1)
        a_pi, _ = self.actor.sample(ao_rep, deterministic=False)
        q_pi = self.critic.min_q(co_rep, a_pi).reshape(bsz, k, 1)
        return q_pi.mean(dim=1)

    def update(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Single AWAC Critic + Advantage-Weighted Actor update step."""
        self.update_step += 1
        ao = self.actor_norm(batch["actor_obs"], update=False)
        co = self.critic_norm(batch["critic_obs"], update=False)
        nao = self.actor_norm(batch["next_actor_obs"], update=False)
        nco = self.critic_norm(batch["next_critic_obs"], update=False)
        act = batch["actions"]
        rew = batch["rewards"]
        term = batch["terminated"]

        # --- 1. Critic update (on-policy next action from current AWAC actor) ---
        with torch.no_grad():
            next_act, _ = self.actor.sample(nao, deterministic=False)
            if self.cfg.use_scalar_q:
                tq1, tq2 = self.critic_target.q_values(nco, next_act)
                target_q = rew + self.cfg.gamma * (1.0 - term) * torch.minimum(tq1, tq2)
            else:
                tlog1, tlog2 = self.critic_target.forward_logits(nco, next_act)
                tq1 = (F.softmax(tlog1, dim=-1) * self.critic_target.support).sum(dim=-1, keepdim=True)
                tq2 = (F.softmax(tlog2, dim=-1) * self.critic_target.support).sum(dim=-1, keepdim=True)
                min_logits = torch.where(tq1 <= tq2, tlog1, tlog2)
                target_probs = self.critic_target.project_distribution(min_logits, rew, term, self.cfg.gamma)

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

        with torch.no_grad():
            for p, pt in zip(self.critic.parameters(), self.critic_target.parameters()):
                pt.data.mul_(1.0 - self.cfg.tau).add_(p.data, alpha=self.cfg.tau)

        # --- 2. AWAC Advantage-Weighted Actor Update ---
        with torch.no_grad():
            q_sa = self.critic.min_q(co, act)
            v_s = self.estimate_state_value(ao, co)
            adv = q_sa - v_s
            # Stabilize exponentiation with batch-normalized or clamped exponent (Nair et al., 2020)
            weights = torch.exp(torch.clamp(adv / self.cfg.beta, min=-10.0, max=10.0))
            weights = torch.clamp(weights, max=self.cfg.max_weight)
            # Normalize weights so mean weight = 1 (preserves consistent effective LR)
            weights_norm = weights / weights.mean().clamp_min(1e-6)

        log_prob = self.actor.log_prob(ao, act)
        actor_loss = -(weights_norm * log_prob).mean()

        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.max_grad_norm)
        self.actor_opt.step()

        return {
            "critic_loss": critic_loss.detach(),
            "actor_loss": actor_loss.detach(),
            "q1_mean": q1_mean,
            "q2_mean": q2_mean,
            "v_mean": v_s.mean(),
            "adv_mean": adv.mean(),
            "weight_max": weights.max(),
            "critic_grad_norm": critic_gn.detach(),
            "log_prob_mean": log_prob.detach().mean(),
            "action_std_mean": self.actor.log_std.detach().exp().mean(),
        }

    def state_dict_all(self) -> dict:
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "actor_norm": self.actor_norm.state_dict(),
            "critic_norm": self.critic_norm.state_dict(),
            "cfg": self.cfg.__dict__,
        }

    def load_state_dict_all(self, ckpt: dict) -> None:
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.critic_target.load_state_dict(ckpt["critic_target"])
        self.actor_norm.load_state_dict(ckpt["actor_norm"])
        self.critic_norm.load_state_dict(ckpt["critic_norm"])
