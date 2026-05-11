# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import Tuple

import torch


def dense_to_observed_padded(
    values: torch.Tensor,
    obs_mask: torch.Tensor,
    times_exp: torch.Tensor,
    dt_flat: torch.Tensor,
    var_idx: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert dense flattened grid [B, N] to observed-only padded event sequences."""
    B, N = values.shape
    device = values.device
    mask_bool = obs_mask > 0

    idx = torch.arange(N, device=device).unsqueeze(0).expand(B, N)
    idx = idx.masked_fill(~mask_bool, N)
    idx_sorted, _ = idx.sort(dim=1)

    counts = mask_bool.sum(dim=1)
    E = int(counts.max().item()) if counts.numel() else 0
    E = max(E, 1)

    idx_sel = idx_sorted[:, :E]
    valid = idx_sel != N
    idx_g = idx_sel.clamp(0, N - 1)

    values_sel = values.gather(1, idx_g)
    times_sel = times_exp.gather(1, idx_g)
    dt_sel = dt_flat.gather(1, idx_g)
    var_sel = var_idx.gather(1, idx_g)
    obs_sel = valid.to(obs_mask.dtype)

    no_event = ~valid.any(dim=1)
    if no_event.any():
        obs_sel = obs_sel.clone()
        values_sel = values_sel.clone()
        times_sel = times_sel.clone()
        dt_sel = dt_sel.clone()
        var_sel = var_sel.clone()
        obs_sel[no_event, 0] = 1.0
        values_sel[no_event, 0] = 0.0
        times_sel[no_event, 0] = 0.0
        dt_sel[no_event, 0] = 0.0
        var_sel[no_event, 0] = 0

    return values_sel, obs_sel, times_sel, dt_sel, var_sel
