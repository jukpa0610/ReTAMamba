from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset
from dataclasses import dataclass
from typing import Dict, Any, Optional

from src.data.npz_dataset import NPZShardDataset, NPZDatasetConfig
from src.data.stats import load_stats, apply_normalization


@dataclass
class BenchmarkDatasetConfig:
    shard_dir: str
    split: str  # train/val/test
    stats_path: str
    clip_value: float = 0.0
    cache_limit: int = 100
    
    # Task specific
    task: str = "forecasting"  # forecasting or classification

    # NEW: input length (hours/steps) used as model input.
    # Default keeps original protocol (0..23).
    # For the 48h mortality task, set in_len=48 for classification,
    # or in_len=24 for forecasting with 24-step prediction.
    in_len: int = 24


class BenchmarkDataset(Dataset):
    """
    Benchmark dataset for ReTAMamba ICU time-series experiments.

    Shards contain fixed 48h window (0..47h) aligned to 1h grid:
      X_raw: (48, F) forward-filled values
      M_raw: (48, F) observation mask (1=observed at that hour, 0=missing)
      DT_raw:(48, F) staleness (time since last observation)

    Output:
    - Input: 0..in_len-1
    - Target:
      - forecasting: in_len..47 (remaining steps)
      - classification: scalar label y
    - Normalization: train stats (mean/std) applied to X_raw (ffill preserved)

    Notes:
    - If you want classification to use full 48h context, set cfg.in_len=48.
    - Forecasting usually expects cfg.in_len < 48 (e.g., 24->24-step prediction).
    """

    def __init__(self, cfg: BenchmarkDatasetConfig):
        self.cfg = cfg

        # Validate task
        if self.cfg.task not in ("forecasting", "classification"):
            raise ValueError(f"cfg.task must be 'forecasting' or 'classification'. Got: {self.cfg.task}")

        # Validate in_len
        if not (1 <= int(self.cfg.in_len) <= 48):
            raise ValueError(f"cfg.in_len must be in [1,48]. Got: {self.cfg.in_len}")

        if self.cfg.task == "forecasting" and self.cfg.in_len >= 48:
            raise ValueError(f"For forecasting, cfg.in_len must be < 48. Got: {self.cfg.in_len}")

        # Initialize inner NPZ loader
        inner_cfg = NPZDatasetConfig(
            shard_dir=cfg.shard_dir,
            split=cfg.split,
            return_torch=False,     # we process numpy here
            cache_limit=cfg.cache_limit,
            normalize=False,        # manual normalization here
            stats_path=None,
            clip_value=0.0,
        )
        self.inner = NPZShardDataset(inner_cfg)

        # Load stats
        self.mean, self.std = load_stats(cfg.stats_path)

        # Pre-create time indices for speed (depend on in_len)
        self._t_in = torch.arange(self.cfg.in_len, dtype=torch.float32)  # 0..in_len-1
        self._t_out = None
        if self.cfg.task == "forecasting":
            self._t_out = torch.arange(self.cfg.in_len, 48, dtype=torch.float32)  # in_len..47

    def __len__(self):
        return len(self.inner)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        # Load raw arrays from shard
        X_raw, M_raw, DT_raw, y, stay_id, sub_id = self.inner[idx]

        # Sanity check shapes
        if X_raw.shape[0] != 48:
            raise ValueError(f"X_raw must have length 48. Got shape {X_raw.shape}")
        if M_raw.shape != X_raw.shape or DT_raw.shape != X_raw.shape:
            raise ValueError(
                f"Shape mismatch: X_raw={X_raw.shape}, M_raw={M_raw.shape}, DT_raw={DT_raw.shape}"
            )

        # Normalize X (ffill preserved)
        X_norm = apply_normalization(X_raw, self.mean, self.std, self.cfg.clip_value)

        # Safety: eliminate NaN/Inf
        X_norm = np.nan_to_num(X_norm, nan=0.0, posinf=0.0, neginf=0.0)

        # Sanitize DT
        DT_raw = np.nan_to_num(DT_raw, nan=0.0, posinf=0.0, neginf=0.0)
        DT_raw = np.maximum(DT_raw, 0.0)

        # Slice input according to cfg.in_len
        in_len = int(self.cfg.in_len)

        x_in = torch.from_numpy(X_norm[0:in_len].astype(np.float32, copy=False))
        m_in = torch.from_numpy(M_raw[0:in_len].astype(np.float32, copy=False))
        dt_in = torch.from_numpy(DT_raw[0:in_len].astype(np.float32, copy=False))

        out: Dict[str, Any] = {
            "t_in": self._t_in,
            "x_in": x_in,
            "m_in": m_in,
            "dt_in": dt_in,
            "y": torch.tensor(float(y), dtype=torch.float32),
        }

        # Forecasting target
        if self.cfg.task == "forecasting":
            out_len = 48 - in_len
            # Pre-created _t_out corresponds to in_len..47
            out["t_out"] = self._t_out
            out["x_out"] = torch.from_numpy(X_norm[in_len:48].astype(np.float32, copy=False))
            out["m_out"] = torch.from_numpy(M_raw[in_len:48].astype(np.float32, copy=False))

        return out
