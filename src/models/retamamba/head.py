# -*- coding: utf-8 -*-
from __future__ import annotations

import torch
import torch.nn as nn


class PredictionHead(nn.Module):
    """Paper module: linear output head for binary prediction."""

    def __init__(self, d_model: int):
        super().__init__()
        self.linear = nn.Linear(d_model, 1)

    def forward(self, h_pool: torch.Tensor) -> torch.Tensor:
        return self.linear(h_pool).squeeze(-1)
