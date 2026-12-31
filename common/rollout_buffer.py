"""GPU-Resident Zero-Copy Rollout Buffer with Infinite-Horizon TimeOut Bootstrapping & GAE.

Supports Ch 7.1 p.35, 37, 44 return estimators via a single `gae_lambda` knob:
  - gae_lambda = 0.0  -> 1-step TD(0)
  - gae_lambda = 0.95 -> TD(lambda) / Generalized Advantage Estimation (GAE)
  - gae_lambda = 1.0  -> H-step (24-step) undiscounted n-step TD

Handles mjlab auto_reset=True infinite-horizon TimeOut bootstrapping accurately:
  When time_outs[t] is True (and terminated[t] is False), r_t += gamma * V(s_t),
  and dones[t] = terminated[t] | time_outs[t] cuts GAE propagation across the reset boundary.
"""

from __future__ import annotations

from typing import Dict, Iterator

import torch


class RolloutBuffer:
    """Pre-allocated GPU tensor buffer of shape (horizon, num_envs, ...)."""

    def __init__(
        self,
        horizon: int,
        num_envs: int,
        actor_obs_dim: int,
        critic_obs_dim: int,
        action_dim: int,
        device: torch.device | str = "cuda",
    ) -> None:
        self.horizon = int(horizon)
        self.num_envs = int(num_envs)
        self.device = torch.device(device)

        self.actor_obs = torch.zeros((horizon, num_envs, actor_obs_dim), dtype=torch.float32, device=self.device)
        self.critic_obs = torch.zeros((horizon, num_envs, critic_obs_dim), dtype=torch.float32, device=self.device)
        self.actions = torch.zeros((horizon, num_envs, action_dim), dtype=torch.float32, device=self.device)
        self.log_probs = torch.zeros((horizon, num_envs), dtype=torch.float32, device=self.device)
        self.rewards = torch.zeros((horizon, num_envs), dtype=torch.float32, device=self.device)
        self.dones = torch.zeros((horizon, num_envs), dtype=torch.float32, device=self.device)
        self.values = torch.zeros((horizon, num_envs), dtype=torch.float32, device=self.device)
        self.action_mean = torch.zeros((horizon, num_envs, action_dim), dtype=torch.float32, device=self.device)
        self.action_std = torch.zeros((horizon, num_envs, action_dim), dtype=torch.float32, device=self.device)

        self.advantages = torch.zeros((horizon, num_envs), dtype=torch.float32, device=self.device)
        self.returns = torch.zeros((horizon, num_envs), dtype=torch.float32, device=self.device)
        self.step_idx = 0

    def reset(self) -> None:
        self.step_idx = 0

    @torch.no_grad()
    def add(
        self,
        actor_obs: torch.Tensor,
        critic_obs: torch.Tensor,
        actions: torch.Tensor,
        log_probs: torch.Tensor,
        rewards: torch.Tensor,
        terminated: torch.Tensor,
        time_outs: torch.Tensor,
        values: torch.Tensor,
        action_mean: torch.Tensor,
        action_std: torch.Tensor,
        gamma: float = 0.99,
    ) -> None:
        t = self.step_idx
        assert t < self.horizon, f"RolloutBuffer overflow at step {t}/{self.horizon}"

        self.actor_obs[t].copy_(actor_obs)
        self.critic_obs[t].copy_(critic_obs)
        self.actions[t].copy_(actions)
        self.log_probs[t].copy_(log_probs)
        self.values[t].copy_(values)
        self.action_mean[t].copy_(action_mean)
        self.action_std[t].copy_(action_std)

        # Infinite-horizon TimeOut bootstrapping (only for non-terminal time_outs under auto_reset=True)
        pure_timeout = (time_outs & ~terminated).float()
        bootstrapped_rew = rewards + gamma * values * pure_timeout
        self.rewards[t].copy_(bootstrapped_rew)
        self.dones[t].copy_((terminated | time_outs).float())
        self.step_idx += 1

    @torch.no_grad()
    def compute_returns_and_advantages(
        self,
        last_values: torch.Tensor,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        normalize_adv: bool = True,
    ) -> None:
        """Compute GAE(lambda) advantages and value targets in reverse chronological order."""
        gae = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        for t in reversed(range(self.horizon)):
            next_val = last_values if t == self.horizon - 1 else self.values[t + 1]
            next_non_terminal = 1.0 - self.dones[t]
            delta = self.rewards[t] + gamma * next_val * next_non_terminal - self.values[t]
            gae = delta + gamma * gae_lambda * next_non_terminal * gae
            self.advantages[t] = gae

        self.returns.copy_(self.advantages + self.values)

        if normalize_adv:
            adv_mean = self.advantages.mean()
            adv_std = self.advantages.std().clamp_min(1e-8)
            self.advantages.sub_(adv_mean).div_(adv_std)

    def mini_batch_generator(self, num_mini_batches: int, num_epochs: int) -> Iterator[Dict[str, torch.Tensor]]:
        """Yield randomized GPU minibatches across `num_epochs` passes."""
        batch_size = self.horizon * self.num_envs
        mini_batch_size = batch_size // num_mini_batches

        flat_ao = self.actor_obs.reshape(batch_size, -1)
        flat_co = self.critic_obs.reshape(batch_size, -1)
        flat_act = self.actions.reshape(batch_size, -1)
        flat_lp = self.log_probs.reshape(batch_size)
        flat_val = self.values.reshape(batch_size)
        flat_ret = self.returns.reshape(batch_size)
        flat_adv = self.advantages.reshape(batch_size)
        flat_mu = self.action_mean.reshape(batch_size, -1)
        flat_std = self.action_std.reshape(batch_size, -1)

        for _ in range(num_epochs):
            perm = torch.randperm(batch_size, device=self.device)
            for i in range(num_mini_batches):
                idx = perm[i * mini_batch_size : (i + 1) * mini_batch_size]
                yield {
                    "actor_obs": flat_ao[idx],
                    "critic_obs": flat_co[idx],
                    "actions": flat_act[idx],
                    "old_log_probs": flat_lp[idx],
                    "old_values": flat_val[idx],
                    "returns": flat_ret[idx],
                    "advantages": flat_adv[idx],
                    "old_action_mean": flat_mu[idx],
                    "old_action_std": flat_std[idx],
                }
