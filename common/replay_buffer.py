"""GPU-Resident Circular Replay Buffer for Asymmetric Off-Policy RL (C51-SAC & C51-AWAC).

Stores paired (actor_obs, critic_obs, action, reward, next_actor_obs, next_critic_obs, terminated)
entirely on GPU for zero-copy high-throughput sampling. Supports:
  - Batched insertion from vectorized GPU envs
  - Saving/loading offline datasets (.pt) for AWAC Offline-to-Online (Ch 7.2 p.31)
  - Optional pinned offline pool + online circular ring so offline trajectories are never overwritten
"""

from __future__ import annotations

import os
from typing import Dict

import torch


class AsymmetricReplayBuffer:
    """GPU-resident replay buffer supporting both pure online and offline+online AWAC."""

    def __init__(
        self,
        capacity: int,
        actor_obs_dim: int,
        critic_obs_dim: int,
        action_dim: int,
        device: torch.device | str = "cuda",
        pin_offline: int = 0,
    ) -> None:
        self.capacity = int(capacity)
        self.actor_obs_dim = int(actor_obs_dim)
        self.critic_obs_dim = int(critic_obs_dim)
        self.action_dim = int(action_dim)
        self.device = torch.device(device)
        self.pin_offline = int(pin_offline)

        self.actor_obs = torch.zeros((self.capacity, self.actor_obs_dim), dtype=torch.float32, device=self.device)
        self.critic_obs = torch.zeros((self.capacity, self.critic_obs_dim), dtype=torch.float32, device=self.device)
        self.actions = torch.zeros((self.capacity, self.action_dim), dtype=torch.float32, device=self.device)
        self.rewards = torch.zeros((self.capacity, 1), dtype=torch.float32, device=self.device)
        self.next_actor_obs = torch.zeros((self.capacity, self.actor_obs_dim), dtype=torch.float32, device=self.device)
        self.next_critic_obs = torch.zeros((self.capacity, self.critic_obs_dim), dtype=torch.float32, device=self.device)
        self.terminated = torch.zeros((self.capacity, 1), dtype=torch.float32, device=self.device)

        self.size = 0
        self.ptr = 0

    def __len__(self) -> int:
        return self.size

    @torch.no_grad()
    def add_batch(
        self,
        actor_obs: torch.Tensor,
        critic_obs: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        next_actor_obs: torch.Tensor,
        next_critic_obs: torch.Tensor,
        terminated: torch.Tensor,
    ) -> None:
        """Insert a batch of transitions into the circular region [pin_offline, capacity)."""
        n = actor_obs.shape[0]
        if n == 0:
            return
        ring_start = self.pin_offline
        ring_len = self.capacity - ring_start
        assert ring_len > 0, "Replay buffer capacity must exceed pin_offline."

        if n >= ring_len:
            # Keep only the latest ring_len samples
            actor_obs = actor_obs[-ring_len:]
            critic_obs = critic_obs[-ring_len:]
            actions = actions[-ring_len:]
            rewards = rewards[-ring_len:]
            next_actor_obs = next_actor_obs[-ring_len:]
            next_critic_obs = next_critic_obs[-ring_len:]
            terminated = terminated[-ring_len:]
            n = ring_len

        if self.ptr < ring_start:
            self.ptr = ring_start

        end = self.ptr + n
        if end <= self.capacity:
            sl = slice(self.ptr, end)
            self.actor_obs[sl].copy_(actor_obs)
            self.critic_obs[sl].copy_(critic_obs)
            self.actions[sl].copy_(actions)
            self.rewards[sl].copy_(rewards.reshape(-1, 1))
            self.next_actor_obs[sl].copy_(next_actor_obs)
            self.next_critic_obs[sl].copy_(next_critic_obs)
            self.terminated[sl].copy_(terminated.reshape(-1, 1).float())
            self.ptr = end if end < self.capacity else ring_start
        else:
            first = self.capacity - self.ptr
            rem = n - first
            sl1 = slice(self.ptr, self.capacity)
            sl2 = slice(ring_start, ring_start + rem)
            self.actor_obs[sl1].copy_(actor_obs[:first])
            self.critic_obs[sl1].copy_(critic_obs[:first])
            self.actions[sl1].copy_(actions[:first])
            self.rewards[sl1].copy_(rewards[:first].reshape(-1, 1))
            self.next_actor_obs[sl1].copy_(next_actor_obs[:first])
            self.next_critic_obs[sl1].copy_(next_critic_obs[:first])
            self.terminated[sl1].copy_(terminated[:first].reshape(-1, 1).float())

            self.actor_obs[sl2].copy_(actor_obs[first:])
            self.critic_obs[sl2].copy_(critic_obs[first:])
            self.actions[sl2].copy_(actions[first:])
            self.rewards[sl2].copy_(rewards[first:].reshape(-1, 1))
            self.next_actor_obs[sl2].copy_(next_actor_obs[first:])
            self.next_critic_obs[sl2].copy_(next_critic_obs[first:])
            self.terminated[sl2].copy_(terminated[first:].reshape(-1, 1).float())
            self.ptr = ring_start + rem

        self.size = min(self.capacity, max(self.size, ring_start) + n) if self.size < self.capacity else self.capacity

    @torch.no_grad()
    def sample(self, batch_size: int, offline_fraction: float | None = None) -> Dict[str, torch.Tensor]:
        """Sample a random minibatch from GPU buffer; optionally mix pinned offline + online."""
        assert self.size > 0, "Cannot sample from an empty replay buffer."
        if offline_fraction is not None and self.pin_offline > 0 and self.size > self.pin_offline:
            n_off = int(round(batch_size * offline_fraction))
            n_on = batch_size - n_off
            idx_off = torch.randint(0, self.pin_offline, (n_off,), device=self.device)
            idx_on = torch.randint(self.pin_offline, self.size, (n_on,), device=self.device)
            idx = torch.cat([idx_off, idx_on], dim=0)
        else:
            idx = torch.randint(0, self.size, (batch_size,), device=self.device)

        return {
            "actor_obs": self.actor_obs[idx],
            "critic_obs": self.critic_obs[idx],
            "actions": self.actions[idx],
            "rewards": self.rewards[idx],
            "next_actor_obs": self.next_actor_obs[idx],
            "next_critic_obs": self.next_critic_obs[idx],
            "terminated": self.terminated[idx],
        }

    @torch.no_grad()
    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        n = self.size
        torch.save(
            {
                "size": n,
                "actor_obs_dim": self.actor_obs_dim,
                "critic_obs_dim": self.critic_obs_dim,
                "action_dim": self.action_dim,
                "actor_obs": self.actor_obs[:n].cpu(),
                "critic_obs": self.critic_obs[:n].cpu(),
                "actions": self.actions[:n].cpu(),
                "rewards": self.rewards[:n].cpu(),
                "next_actor_obs": self.next_actor_obs[:n].cpu(),
                "next_critic_obs": self.next_critic_obs[:n].cpu(),
                "terminated": self.terminated[:n].cpu(),
            },
            path,
        )

    @torch.no_grad()
    def load_offline(self, path: str, pin: bool = True, max_samples: int | None = None) -> int:
        """Load offline trajectories into [0, n) and optionally pin them from online eviction."""
        data = torch.load(path, map_location="cpu", weights_only=True)
        n = int(data["size"])
        if max_samples is not None:
            n = min(n, int(max_samples))
        assert n <= self.capacity, f"Offline dataset ({n}) exceeds buffer capacity ({self.capacity})."

        self.actor_obs[:n].copy_(data["actor_obs"][:n].to(self.device))
        self.critic_obs[:n].copy_(data["critic_obs"][:n].to(self.device))
        self.actions[:n].copy_(data["actions"][:n].to(self.device))
        self.rewards[:n].copy_(data["rewards"][:n].to(self.device))
        self.next_actor_obs[:n].copy_(data["next_actor_obs"][:n].to(self.device))
        self.next_critic_obs[:n].copy_(data["next_critic_obs"][:n].to(self.device))
        self.terminated[:n].copy_(data["terminated"][:n].to(self.device))

        self.pin_offline = n if pin else 0
        self.size = n
        self.ptr = n if n < self.capacity else self.pin_offline
        return n
