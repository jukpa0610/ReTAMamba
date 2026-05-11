# -*- coding: utf-8 -*-
from __future__ import annotations

import torch
import torch.nn as nn


class MaskedAttPool(nn.Module):
    """Masked attention pooling."""

    def __init__(self, dim: int):
        super().__init__()
        self.proj = nn.Linear(dim, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, return_weights: bool = False):
        mask_bool = mask > 0
        att = self.proj(x).squeeze(-1).float()
        att = att.masked_fill(~mask_bool, float("-inf"))

        all_masked = ~mask_bool.any(dim=1)
        if all_masked.any():
            att[all_masked, 0] = 0.0

        w = torch.softmax(att, dim=-1).to(x.dtype).unsqueeze(-1)
        out = (x * w).sum(dim=1)
        if return_weights:
            return out, w
        return out
