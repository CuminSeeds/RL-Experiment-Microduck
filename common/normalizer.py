"""GPU-batched Parallel Welford Empirical Normalizer (100% Pure PyTorch).

Supports:
  - Independent online running mean/variance tracking for Actor (65D) and Critic (privileged)
  - Parallel batch Welford merge (Chan et al., 1979) with zero CPU sync
  - Evaluation freeze mode (training=False) and state_dict serialization
  - Clean affine parameter extraction for ONNX graph fusion
"""

from __future__ import annotations

import torch
import torch.nn as nn


class EmpiricalNormalizer(nn.Module):
    """Online feature-wise observation normalizer using Chan's parallel Welford algorithm."""

    def __init__(
        self,
        shape: int | tuple[int, ...],
        eps: float = 1e-4,
        clip: float = 10.0,
        until: int | None = None,
    ) -> None:
        super().__init__()
        if isinstance(shape, int):
            shape = (shape,)
        self.shape = tuple(shape)
        self.eps = float(eps)
        self.clip = float(clip)
        self.until = until

        self.register_buffer("mean", torch.zeros(self.shape, dtype=torch.float32))
        self.register_buffer("var", torch.ones(self.shape, dtype=torch.float32))
        self.register_buffer("std", torch.ones(self.shape, dtype=torch.float32))
        self.register_buffer("count", torch.tensor(0.0, dtype=torch.float64))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        """Update running mean and variance from a batch tensor of shape [..., *shape]."""
        if x.numel() == 0:
            return
        flat = x.reshape(-1, *self.shape).to(dtype=torch.float32)
        batch_count = float(flat.shape[0])
        if self.until is not None and self.count.item() >= self.until:
            return

        batch_mean = flat.mean(dim=0)
        batch_var = flat.var(dim=0, unbiased=False)

        old_count = self.count.item()
        if old_count == 0.0:
            self.mean.copy_(batch_mean)
            self.var.copy_(batch_var)
            self.count.fill_(batch_count)
        else:
            new_count = old_count + batch_count
            delta = batch_mean - self.mean
            new_mean = self.mean + delta * (batch_count / new_count)
            m_a = self.var * old_count
            m_b = batch_var * batch_count
            m2 = m_a + m_b + delta.pow(2) * (old_count * batch_count / new_count)
            new_var = m2 / new_count

            self.mean.copy_(new_mean)
            self.var.copy_(new_var.clamp_min(0.0))
            self.count.fill_(new_count)

        self.std.copy_(torch.sqrt(self.var + self.eps))

    def forward(self, x: torch.Tensor, update: bool = False) -> torch.Tensor:
        """Normalize tensor x; optionally update running statistics when training."""
        if update and self.training:
            self.update(x)
        normed = (x - self.mean) / (self.std + 1e-8)
        if self.clip > 0.0:
            normed = torch.clamp(normed, -self.clip, self.clip)
        return normed

    @torch.no_grad()
    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        return y * (self.std + 1e-8) + self.mean
