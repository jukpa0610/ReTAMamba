# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

from .embedding import CVE


@dataclass
class MultiScaleConfig:
    scales: List[int]

    @staticmethod
    def from_cfg(cfg: Any) -> "MultiScaleConfig":
        raw = getattr(cfg, "temporal_scales", "60,120,240")
        scales = [int(x.strip()) for x in raw.split(",") if x.strip()]
        if not scales:
            scales = [60]
        return MultiScaleConfig(scales=scales)


class StatsAugment(nn.Module):
    """Paper module: Stats Augment."""

    def __init__(self, n_scales: int, d_model: int):
        super().__init__()
        self.var_norm = nn.LayerNorm(d_model)
        self.var_proj = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(n_scales)])
        self.bucket_feat_mlp = nn.Sequential(
            nn.Linear(4, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(
        self,
        mean: torch.Tensor,
        variance: torch.Tensor,
        bucket_stats: torch.Tensor,
        scale_idx: int,
    ) -> torch.Tensor:
        mean = mean + self.var_proj[scale_idx](self.var_norm(variance))
        return mean + self.bucket_feat_mlp(bucket_stats)


class MultiScaleAggregation(nn.Module):
    """Paper module: reliability-weighted multi-scale temporal aggregation."""

    def __init__(self, cfg: Any):
        super().__init__()
        self.cfg = MultiScaleConfig.from_cfg(cfg)
        self.scales = self.cfg.scales
        self.hid_dim = int(cfg.hidden_dim)

        self.scale_emb = nn.Embedding(len(self.scales), self.hid_dim)
        self.bucket_time_emb = CVE(self.hid_dim)
        self.stats_augment = StatsAugment(len(self.scales), self.hid_dim)
        self.scale_proj = nn.ModuleList([nn.Linear(self.hid_dim, self.hid_dim) for _ in self.scales])

        self.scale_drop = float(getattr(cfg, "scale_drop", 0.0))
        self.use_stats_augment = bool(getattr(cfg, "use_stats_augment", True))

    def forward(
        self,
        token_emb: torch.Tensor,
        times_norm: torch.Tensor,
        obs_mask: torch.Tensor,
        rel_weight: torch.Tensor,
        dt_feat_norm01: Optional[torch.Tensor],
        max_minute: float,
        return_xai: bool = False,
    ):
        B, _, D = token_emb.shape
        device = token_emb.device
        dtype = token_emb.dtype

        t_min = (times_norm + 1.0) / 2.0 * float(max_minute)
        t_min = torch.clamp(t_min, min=0.0)

        all_tokens: List[torch.Tensor] = []
        all_masks: List[torch.Tensor] = []
        all_times: List[torch.Tensor] = []

        xai_stats: Dict[str, List[torch.Tensor]] = {
            "scale_min": [],
            "cnt_obs": [],
            "coverage": [],
            "wsum": [],
            "dt_mean": [],
            "var_mean": [],
        }

        w_obs = obs_mask.to(dtype)
        w_rel = rel_weight.to(dtype)
        ones = torch.ones_like(w_obs)

        for si, scale in enumerate(self.scales):
            K = int(np.ceil(float(max_minute) / float(scale)))

            bidx = torch.floor(t_min / float(scale)).long()
            bidx = torch.clamp(bidx, 0, K - 1)
            idx3 = bidx.unsqueeze(-1).expand(-1, -1, D)

            sums = torch.zeros((B, K, D), device=device, dtype=dtype)
            sums.scatter_add_(1, idx3, token_emb * w_rel.unsqueeze(-1))

            wsum = torch.zeros((B, K), device=device, dtype=dtype)
            wsum.scatter_add_(1, bidx, w_rel)

            denom = wsum.clamp(min=1e-6).unsqueeze(-1)
            mean = sums / denom

            var = torch.zeros((B, K, D), device=device, dtype=dtype)
            var_mean = torch.zeros((B, K), device=device, dtype=dtype)
            if self.use_stats_augment:
                sums_sq = torch.zeros((B, K, D), device=device, dtype=dtype)
                sums_sq.scatter_add_(1, idx3, (token_emb * token_emb) * w_rel.unsqueeze(-1))
                var = (sums_sq / denom - mean * mean).clamp(min=0.0)
                var_mean = var.mean(dim=-1)

            cnt_obs = torch.zeros((B, K), device=device, dtype=dtype)
            cnt_obs.scatter_add_(1, bidx, w_obs)

            cnt_possible = torch.zeros((B, K), device=device, dtype=dtype)
            cnt_possible.scatter_add_(1, bidx, ones)
            coverage = cnt_obs / cnt_possible.clamp(min=1.0)

            if dt_feat_norm01 is not None:
                dt_sum = torch.zeros((B, K), device=device, dtype=dtype)
                dt_sum.scatter_add_(1, bidx, dt_feat_norm01.to(dtype) * w_rel)
                dt_mean = dt_sum / wsum.clamp(min=1e-6)
            else:
                dt_mean = torch.zeros((B, K), device=device, dtype=dtype)

            if self.use_stats_augment:
                feat = torch.stack(
                    [
                        torch.log1p(cnt_obs),
                        coverage,
                        torch.log1p(wsum),
                        dt_mean.clamp(0.0, 1.0),
                    ],
                    dim=-1,
                )
                mean = self.stats_augment(mean, var, feat, si)

            mean = mean + self.scale_emb(torch.full((B, K), si, device=device, dtype=torch.long))

            centers_min = (torch.arange(K, device=device, dtype=torch.float32) + 0.5) * float(scale)
            centers_norm = (centers_min / (float(max_minute) / 2.0)) - 1.0
            centers_norm = centers_norm.clamp(-1.0, 1.0).to(dtype)
            mean = mean + self.bucket_time_emb(centers_norm[None, :].expand(B, K))

            mean = self.scale_proj[si](mean)
            mask_k = (cnt_possible > 0).to(dtype)

            if self.training and self.scale_drop > 0.0:
                drop = (torch.rand((B, 1), device=device) < self.scale_drop).to(dtype)
                mask_k = mask_k * (1.0 - drop)

            all_tokens.append(mean)
            all_masks.append(mask_k)
            all_times.append(centers_min[None, :].to(dtype).expand(B, K))

            if return_xai:
                xai_stats["scale_min"].append(torch.full((1,), float(scale), device=device))
                xai_stats["cnt_obs"].append(cnt_obs.detach())
                xai_stats["coverage"].append(coverage.detach())
                xai_stats["wsum"].append(wsum.detach())
                xai_stats["dt_mean"].append(dt_mean.detach())
                xai_stats["var_mean"].append(var_mean.detach())

        tokens = torch.cat(all_tokens, dim=1)
        mask = torch.cat(all_masks, dim=1)
        times_min = torch.cat(all_times, dim=1)

        if return_xai:
            return tokens, mask, times_min, xai_stats
        return tokens, mask, times_min
