# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn


class ChronologicalWeaving(nn.Module):
    """Paper module: Chronological Weaving across multi-scale bucket tokens."""

    def __init__(self, mode: str = "chrono", random_seed: int = 1, random_offset: int = 1009):
        super().__init__()
        self.mode = str(mode).lower()
        self.random_seed = int(random_seed)
        self.random_offset = int(random_offset)

    def _fixed_random_order(self, tok_mask: torch.Tensor) -> torch.Tensor:
        B, S = tok_mask.shape
        device = tok_mask.device
        base_order = torch.arange(S, device=device, dtype=torch.long)
        gen = torch.Generator(device=device)
        gen.manual_seed(self.random_seed + self.random_offset)
        perm = torch.randperm(S, generator=gen, device=device)
        order = base_order.gather(0, perm)
        return order.unsqueeze(0).expand(B, -1)

    def forward(
        self,
        tokens: torch.Tensor,
        mask: torch.Tensor,
        times_min: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        if self.mode == "none":
            return tokens, mask, times_min, None
        if self.mode == "random":
            order = self._fixed_random_order(mask)
        else:
            huge = torch.tensor(1e9, device=tokens.device, dtype=times_min.dtype)
            sort_key = times_min + (1.0 - mask) * huge
            order = sort_key.argsort(dim=1)
        tokens = tokens.gather(1, order.unsqueeze(-1).expand(-1, -1, tokens.shape[-1]))
        mask = mask.gather(1, order)
        times_min = times_min.gather(1, order)
        return tokens, mask, times_min, order
