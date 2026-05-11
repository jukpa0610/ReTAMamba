# -*- coding: utf-8 -*-
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class CVE(nn.Module):
    """Continuous Value Embedding used for time, value, and gap inputs."""

    def __init__(self, hid_dim: int):
        super().__init__()
        int_dim = max(4, int(np.sqrt(hid_dim)))
        self.W1 = nn.Parameter(torch.empty(1, int_dim), requires_grad=True)
        self.b1 = nn.Parameter(torch.zeros(int_dim), requires_grad=True)
        self.W2 = nn.Parameter(torch.empty(int_dim, hid_dim), requires_grad=True)
        nn.init.xavier_uniform_(self.W1)
        nn.init.xavier_uniform_(self.W2)
        self.activation = torch.tanh

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.unsqueeze(x, -1)
        x = torch.matmul(x, self.W1) + self.b1[None, None, :]
        x = self.activation(x)
        return torch.matmul(x, self.W2)


class EventTokenEmbedding(nn.Module):
    """Paper module: Event Token Embedding."""

    def __init__(self, input_dim: int, hid_dim: int, drop: float = 0.0):
        super().__init__()
        self.cve_time = CVE(hid_dim)
        self.cve_value = CVE(hid_dim)
        self.cve_dt = CVE(hid_dim)
        self.variable_emb = nn.Embedding(input_dim, hid_dim)
        self.dropout = nn.Dropout(drop)

    def forward(
        self,
        times_norm: torch.Tensor,
        values: torch.Tensor,
        var_idx: torch.Tensor,
        dt_norm01: torch.Tensor,
        use_dt_emb: bool = True,
    ) -> torch.Tensor:
        token_emb = (
            self.cve_time(times_norm)
            + self.cve_value(values)
            + self.variable_emb(var_idx)
        )
        if use_dt_emb:
            token_emb = token_emb + self.cve_dt(dt_norm01 * 2.0 - 1.0)
        return self.dropout(token_emb)
