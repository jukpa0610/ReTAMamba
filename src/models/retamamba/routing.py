# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class BudgetedTokenRouter(nn.Module):
    """Paper module: soft training / hard inference token routing under a token budget."""

    def __init__(
        self,
        d_model: int,
        token_budget: Optional[int] = None,
        keep_first_last: bool = False,
        temperature: float = 1.0,
    ):
        super().__init__()
        self.token_budget = token_budget
        self.keep_first_last = keep_first_last
        self.temperature = float(temperature)
        self.score = nn.Linear(d_model, 1)

    def _boundary_mask(self, mask_bool: torch.Tensor) -> torch.Tensor:
        B, _ = mask_bool.shape
        boundary_mask = torch.zeros_like(mask_bool)
        if not self.keep_first_last:
            return boundary_mask

        valid_cnt = mask_bool.sum(dim=1).long()
        first_idx = torch.zeros(B, device=mask_bool.device, dtype=torch.long)
        last_idx = (valid_cnt - 1).clamp(min=0)
        boundary_mask[torch.arange(B, device=mask_bool.device), first_idx] = mask_bool[
            torch.arange(B, device=mask_bool.device), first_idx
        ]
        boundary_mask[torch.arange(B, device=mask_bool.device), last_idx] = mask_bool[
            torch.arange(B, device=mask_bool.device), last_idx
        ]
        return boundary_mask

    def _soft_route(
        self,
        tokens: torch.Tensor,
        mask: torch.Tensor,
        times_min: torch.Tensor,
        scores: torch.Tensor,
        mask_bool: torch.Tensor,
        return_xai: bool,
    ):
        temp = max(self.temperature, 1e-4)
        budget = min(int(self.token_budget), int(tokens.shape[1]))
        boundary_mask = self._boundary_mask(mask_bool)
        boundary_count = boundary_mask.sum(dim=1).to(tokens.dtype)
        budget_t = torch.full_like(boundary_count, float(budget))
        rem_budget = (budget_t - boundary_count).clamp(min=0.0)

        non_boundary_mask = mask_bool & (~boundary_mask)
        non_boundary_scores = scores.masked_fill(~non_boundary_mask, float("-inf"))
        all_blocked = ~non_boundary_mask.any(dim=1)
        if all_blocked.any():
            non_boundary_scores = non_boundary_scores.clone()
            non_boundary_scores[all_blocked, 0] = 0.0

        probs = torch.softmax(non_boundary_scores / temp, dim=1).to(tokens.dtype)
        probs = torch.where(non_boundary_mask, probs, torch.zeros_like(probs))
        gates = (probs * rem_budget.unsqueeze(1)).clamp_(0.0, 1.0)

        if self.keep_first_last:
            gates = torch.where(boundary_mask, torch.ones_like(gates), gates)

        gates = gates * mask.to(tokens.dtype)
        tokens_soft = tokens * gates.unsqueeze(-1)
        if return_xai:
            return tokens_soft, mask, times_min, scores, None, None, gates
        return tokens_soft, mask, times_min

    def forward(
        self,
        tokens: torch.Tensor,
        mask: torch.Tensor,
        times_min: torch.Tensor,
        return_xai: bool = False,
    ):
        if self.token_budget is None:
            if return_xai:
                return tokens, mask, times_min, None, None, None, None
            return tokens, mask, times_min

        B, S, D = tokens.shape
        k = int(self.token_budget)
        if k <= 0 or k >= S:
            if return_xai:
                scores = self.score(tokens).squeeze(-1).float()
                scores = scores.masked_fill(~(mask > 0), float("-inf"))
                return tokens, mask, times_min, scores, None, None, None
            return tokens, mask, times_min

        mask_bool = mask > 0
        scores = self.score(tokens).squeeze(-1).float()
        scores = scores.masked_fill(~mask_bool, float("-inf"))

        if self.training:
            return self._soft_route(tokens, mask, times_min, scores, mask_bool, return_xai)

        if self.keep_first_last:
            valid_cnt = mask_bool.sum(dim=1).long()
            first_idx = torch.zeros(B, device=tokens.device, dtype=torch.long)
            last_idx = (valid_cnt - 1).clamp(min=0)
            scores[torch.arange(B, device=tokens.device), first_idx] = float("inf")
            scores[torch.arange(B, device=tokens.device), last_idx] = float("inf")

        topk_idx = torch.topk(scores, k=k, dim=1).indices

        tokens_sel = tokens.gather(1, topk_idx.unsqueeze(-1).expand(-1, -1, D))
        mask_sel = mask.gather(1, topk_idx)
        times_sel = times_min.gather(1, topk_idx)

        huge = torch.tensor(1e9, device=tokens.device, dtype=times_sel.dtype)
        sort_key = times_sel + (1.0 - mask_sel) * huge
        order = sort_key.argsort(dim=1)
        tokens_sel = tokens_sel.gather(1, order.unsqueeze(-1).expand(-1, -1, D))
        mask_sel = mask_sel.gather(1, order)
        times_sel = times_sel.gather(1, order)

        if return_xai:
            selected_scores = scores.gather(1, topk_idx)
            selected_scores = selected_scores.gather(1, order)
            return tokens_sel, mask_sel, times_sel, scores, topk_idx, order, selected_scores
        return tokens_sel, mask_sel, times_sel
