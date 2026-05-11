# -*- coding: utf-8 -*-
"""
ReTAMamba model assembly.

The paper-level modules are implemented in sibling files under ``src.models.retamamba``:
EventTokenEmbedding, ReliabilityGate, MultiScaleAggregation, ChronologicalWeaving,
BudgetedTokenRouter, MambaBackbone, and PredictionHead.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Tuple

import torch
import torch.nn as nn

from .aggregation import MultiScaleAggregation
from .backbone import MambaBackbone
from .embedding import EventTokenEmbedding
from .head import PredictionHead
from .pooling import MaskedAttPool
from .reliability import FixedReliabilityGate, ReliabilityGate, SharedReliabilityGate
from .routing import BudgetedTokenRouter
from .utils import dense_to_observed_padded
from .weaving import ChronologicalWeaving


class ReTAMamba(nn.Module):
    """Reliability-aware Temporal Aggregation with Mamba."""

    def __init__(self, cfg: Any):
        super().__init__()
        self.cfg = cfg
        self.hid_dim = int(cfg.hidden_dim)
        self.input_dim = int(getattr(cfg, "input_dim", 17))

        self.max_hour = float(getattr(cfg, "max_hour", 48.0))
        self.max_minute = self.max_hour * 60.0
        self.random_weaving_seed = int(getattr(cfg, "seed", 1))
        self.random_weaving_offset = int(getattr(cfg, "random_weaving_offset", 1009))
        drop = float(getattr(cfg, "dropout", 0.1))

        self.event_token_embedding = EventTokenEmbedding(self.input_dim, self.hid_dim, drop=drop)
        self.reliability_gate = self._build_reliability_gate(cfg)
        self.multi_scale_aggregation = MultiScaleAggregation(cfg)

        weaving_mode = str(getattr(cfg, "weaving_mode", "chrono")).lower()
        if not bool(getattr(cfg, "use_weaving", False)):
            weaving_mode = "none"
        self.chronological_weaving = ChronologicalWeaving(
            mode=weaving_mode,
            random_seed=self.random_weaving_seed,
            random_offset=self.random_weaving_offset,
        )

        token_budget = getattr(cfg, "token_budget", None)
        if token_budget is not None:
            token_budget = int(token_budget)
        self.budgeted_token_router = BudgetedTokenRouter(
            self.hid_dim,
            token_budget=token_budget,
            keep_first_last=bool(getattr(cfg, "keep_first_last", False)),
            temperature=float(getattr(cfg, "router_temperature", 1.0)),
        )

        self.mamba_backbone = MambaBackbone(
            self.hid_dim,
            n_layers=int(getattr(cfg, "n_layers", getattr(cfg, "layers", 4))),
            d_state=int(getattr(cfg, "mamba_d_state", 64)),
            d_conv=int(getattr(cfg, "mamba_d_conv", 4)),
            expand=int(getattr(cfg, "mamba_expand", 2)),
            drop=drop,
        )

        self.pool_type = getattr(cfg, "pool_type", "attn")
        self.pool = MaskedAttPool(self.hid_dim)
        self.dropout = nn.Dropout(drop)
        self.prediction_head = PredictionHead(self.hid_dim)

    def _build_reliability_gate(self, cfg: Any) -> nn.Module:
        decay_mode = str(getattr(cfg, "decay_mode", "variable")).lower()
        if decay_mode == "shared":
            return SharedReliabilityGate(
                min_decay=float(getattr(cfg, "dt_min_decay", 1e-3)),
                init_logit=float(getattr(cfg, "dt_init_logit", -2.0)),
            )
        if decay_mode == "fixed":
            return FixedReliabilityGate(
                fixed_decay=float(getattr(cfg, "fixed_decay", 0.1)),
            )
        return ReliabilityGate(
            n_vars=self.input_dim,
            min_decay=float(getattr(cfg, "dt_min_decay", 1e-3)),
            init_logit=float(getattr(cfg, "dt_init_logit", -2.0)),
        )

    @staticmethod
    def _pack_valid_tokens(
        tokens: torch.Tensor,
        mask: torch.Tensor,
        times_min: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Remove empty bucket tokens while keeping a padded batch tensor."""
        B, S, D = tokens.shape
        mask_bool = mask > 0
        counts = mask_bool.sum(dim=1).long()
        max_valid = int(counts.max().item()) if counts.numel() else 0
        max_valid = max(max_valid, 1)
        if max_valid == S and bool(mask_bool.all().item()):
            return tokens, mask, times_min

        ar = torch.arange(S, device=tokens.device).unsqueeze(0).expand(B, S)
        order_key = ar.masked_fill(~mask_bool, S)
        idx = order_key.sort(dim=1).values[:, :max_valid]
        valid = idx != S
        idx_g = idx.clamp(0, S - 1)

        tokens_packed = tokens.gather(1, idx_g.unsqueeze(-1).expand(-1, -1, D))
        mask_packed = valid.to(mask.dtype)
        times_packed = times_min.gather(1, idx_g)

        tokens_packed = tokens_packed * mask_packed.unsqueeze(-1)
        times_packed = times_packed.masked_fill(~valid, 1e9)
        return tokens_packed, mask_packed, times_packed

    def _flatten_events(
        self,
        x: torch.Tensor,
        m: torch.Tensor,
        t: torch.Tensor,
        dt: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, L, V = x.shape
        device = x.device
        values = x.reshape(B, L * V)
        obs_mask = m.reshape(B, L * V)
        times_exp = t.unsqueeze(-1).expand(B, L, V).reshape(B, L * V)
        var_idx = torch.arange(V, device=device).view(1, 1, V).expand(B, L, V).reshape(B, L * V)
        dt_flat = dt.reshape(B, L * V).clamp(min=0.0)

        tokenization_mode = str(getattr(self.cfg, "tokenization_mode", "dense")).lower()
        if tokenization_mode == "observed_only":
            values, obs_mask, times_exp, dt_flat, var_idx = dense_to_observed_padded(
                values=values,
                obs_mask=obs_mask,
                times_exp=times_exp,
                dt_flat=dt_flat,
                var_idx=var_idx,
            )
        return values, obs_mask, times_exp, dt_flat, var_idx

    def _pool_sequence(
        self,
        out: torch.Tensor,
        tok_mask: torch.Tensor,
        batch_size: int,
        return_xai: bool,
    ):
        pool_weights = None
        if self.pool_type == "attn":
            if return_xai:
                ts_emb, pool_weights = self.pool(out, tok_mask, return_weights=True)
            else:
                ts_emb = self.pool(out, tok_mask)
        elif self.pool_type == "mean":
            out_masked = out * tok_mask.unsqueeze(-1)
            ts_emb = out_masked.sum(dim=1) / tok_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        elif self.pool_type == "last":
            valid_cnt = tok_mask.sum(dim=1).long().clamp(min=1)
            last_idx = valid_cnt - 1
            ts_emb = out[torch.arange(batch_size, device=out.device), last_idx]
        else:
            if return_xai:
                ts_emb, pool_weights = self.pool(out, tok_mask, return_weights=True)
            else:
                ts_emb = self.pool(out, tok_mask)
        return ts_emb, pool_weights

    def forward(
        self,
        x: torch.Tensor,
        m: torch.Tensor,
        t: torch.Tensor,
        dt: torch.Tensor,
        t_out: Optional[torch.Tensor] = None,
        return_xai: bool = False,
        token_mask_override: Optional[torch.Tensor] = None,
    ):
        del t_out
        B = x.shape[0]

        values, obs_mask, times_exp, dt_flat, var_idx = self._flatten_events(x, m, t, dt)

        times_norm = (times_exp / (self.max_hour / 2.0)) - 1.0
        times_norm = times_norm.clamp(-1.0, 1.0)

        dt_norm01 = torch.log1p(dt_flat) / math.log1p(self.max_hour)
        dt_norm01 = dt_norm01.clamp(0.0, 1.0)

        if getattr(self.cfg, "use_rel_gate", True):
            rel_w = self.reliability_gate(dt_flat, var_idx, obs_mask)
        else:
            rel_w = obs_mask.to(dt_flat.dtype)

        token_emb = self.event_token_embedding(
            times_norm=times_norm,
            values=values,
            var_idx=var_idx,
            dt_norm01=dt_norm01,
            use_dt_emb=getattr(self.cfg, "use_dt_emb", True),
        )

        if return_xai:
            tokens, tok_mask, tok_times_min, bucket_stats = self.multi_scale_aggregation(
                token_emb=token_emb,
                times_norm=times_norm,
                obs_mask=obs_mask,
                rel_weight=rel_w,
                dt_feat_norm01=dt_norm01,
                max_minute=self.max_minute,
                return_xai=True,
            )
        else:
            tokens, tok_mask, tok_times_min = self.multi_scale_aggregation(
                token_emb=token_emb,
                times_norm=times_norm,
                obs_mask=obs_mask,
                rel_weight=rel_w,
                dt_feat_norm01=dt_norm01,
                max_minute=self.max_minute,
                return_xai=False,
            )
            bucket_stats = None

        tokens, tok_mask, tok_times_min, weaving_order = self.chronological_weaving(
            tokens, tok_mask, tok_times_min
        )
        tokens, tok_mask, tok_times_min = self._pack_valid_tokens(tokens, tok_mask, tok_times_min)

        tok_times_min_pre_router = tok_times_min.clone()
        tok_mask_pre_router = tok_mask.clone()

        router_scores, router_topk_idx, router_order, router_selected_scores = None, None, None, None
        if getattr(self.cfg, "use_router", True):
            if return_xai:
                tokens, tok_mask, tok_times_min, router_scores, router_topk_idx, router_order, router_selected_scores = (
                    self.budgeted_token_router(tokens, tok_mask, tok_times_min, return_xai=True)
                )
            else:
                tokens, tok_mask, tok_times_min = self.budgeted_token_router(
                    tokens, tok_mask, tok_times_min, return_xai=False
                )

        if token_mask_override is not None:
            assert token_mask_override.shape == tok_mask.shape, (
                f"override shape {token_mask_override.shape} != token mask shape {tok_mask.shape}"
            )
            tok_mask = tok_mask * token_mask_override.to(tok_mask.dtype)
            tokens = tokens * tok_mask.unsqueeze(-1)
            tok_times_min = tok_times_min.masked_fill(tok_mask == 0.0, 1e9)

        if (tok_mask.sum(dim=1) == 0).any():
            tok_mask = tok_mask.clone()
            tok_mask[:, 0] = 1.0
        tokens = tokens * tok_mask.unsqueeze(-1)

        out = self.mamba_backbone(tokens)
        ts_emb, pool_weights = self._pool_sequence(out, tok_mask, B, return_xai)
        ts_emb = self.dropout(ts_emb)
        logits = self.prediction_head(ts_emb)

        if not return_xai:
            return {"logits": logits, "emb": ts_emb}

        xai = {
            "rel_w": rel_w.detach(),
            "dt_norm01": dt_norm01.detach(),
            "obs_mask": obs_mask.detach(),
            "times_norm": times_norm.detach(),
            "var_idx": var_idx.detach(),
            "tok_mask": tok_mask.detach(),
            "tok_times_min": tok_times_min.detach(),
            "router_scores": None if router_scores is None else router_scores.detach(),
            "router_topk_idx": router_topk_idx.detach() if router_topk_idx is not None else None,
            "router_order": router_order.detach() if router_order is not None else None,
            "router_selected_scores": router_selected_scores.detach() if router_selected_scores is not None else None,
            "bucket_stats": bucket_stats,
            "tok_times_min_pre_router": tok_times_min_pre_router.detach(),
            "tok_mask_pre_router": tok_mask_pre_router.detach(),
            "weaving_order": weaving_order.detach() if weaving_order is not None else None,
            "pool_weights": pool_weights.squeeze(-1).detach() if pool_weights is not None else None,
        }
        return {"logits": logits, "emb": ts_emb, "xai": xai}
