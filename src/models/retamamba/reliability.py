# -*- coding: utf-8 -*-
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ReliabilityGate(nn.Module):
    """Paper module: variable-wise exponential decay Reliability Gate."""

    def __init__(self, n_vars: int, min_decay: float = 1e-3, init_logit: float = -2.0):
        super().__init__()
        self.min_decay = float(min_decay)
        self.log_decay = nn.Embedding(n_vars, 1)
        nn.init.constant_(self.log_decay.weight, init_logit)

    def forward(self, dt: torch.Tensor, var_idx: torch.Tensor, obs_mask: torch.Tensor) -> torch.Tensor:
        dt = dt.clamp(min=0.0)
        decay = F.softplus(self.log_decay(var_idx).squeeze(-1)) + self.min_decay
        m = obs_mask.float()
        rel = m + (1.0 - m) * torch.exp(-(decay.float() * dt.float()))
        return rel.to(obs_mask.dtype)


class SharedReliabilityGate(nn.Module):
    """Shared-decay Reliability Gate for ablation variants."""

    def __init__(self, min_decay: float = 1e-3, init_logit: float = -2.0):
        super().__init__()
        self.min_decay = float(min_decay)
        self.log_decay = nn.Parameter(torch.tensor(float(init_logit)))

    def forward(self, dt: torch.Tensor, var_idx: torch.Tensor, obs_mask: torch.Tensor) -> torch.Tensor:
        del var_idx
        dt = dt.clamp(min=0.0)
        decay = F.softplus(self.log_decay).float() + self.min_decay
        m = obs_mask.float()
        rel = m + (1.0 - m) * torch.exp(-(decay * dt.float()))
        return rel.to(obs_mask.dtype)


class FixedReliabilityGate(nn.Module):
    """Fixed-decay Reliability Gate for ablation variants."""

    def __init__(self, fixed_decay: float = 0.1):
        super().__init__()
        self.fixed_decay = float(fixed_decay)

    def forward(self, dt: torch.Tensor, var_idx: torch.Tensor, obs_mask: torch.Tensor) -> torch.Tensor:
        del var_idx
        dt = dt.clamp(min=0.0)
        decay = max(self.fixed_decay, 0.0)
        m = obs_mask.float()
        rel = m + (1.0 - m) * torch.exp(-(decay * dt.float()))
        return rel.to(obs_mask.dtype)
