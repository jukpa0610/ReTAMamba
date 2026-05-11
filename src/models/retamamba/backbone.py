# -*- coding: utf-8 -*-
from __future__ import annotations

import torch
import torch.nn as nn
from mamba_ssm import Mamba


class MambaBlock(nn.Module):
    """Single residual Mamba block used by the ReTAMamba backbone."""

    def __init__(
        self,
        d_model: int,
        d_state: int,
        d_conv: int,
        expand: int,
        drop: float = 0.0,
    ):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.mamba = Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.dropout = nn.Dropout(drop)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.mamba(self.norm(x))
        x = x + self.dropout(h)
        h2 = self.ffn(self.norm2(x))
        return x + self.dropout(h2)


class MambaBackbone(nn.Module):
    """Paper module: Mamba Backbone."""

    def __init__(self, d_model: int, n_layers: int, d_state: int, d_conv: int, expand: int, drop: float):
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                MambaBlock(
                    d_model,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand,
                    drop=drop,
                )
                for _ in range(n_layers)
            ]
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        out = tokens
        for block in self.blocks:
            out = block(out)
        return out
