from __future__ import annotations

import os
import bisect
from dataclasses import dataclass
from typing import List, Optional, Dict, Any, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.stats import load_stats, apply_normalization


@dataclass
class NPZDatasetConfig:
    shard_dir: str
    split: str  # train/val/test
    return_torch: bool = True
    cache_limit: int = 100  # Increased heavily to cache entire dataset in memory to prevent epoch bottleneck
    normalize: bool = True
    stats_path: Optional[str] = None
    clip_value: float = 0.0


class NPZShardDataset(Dataset):
    """
    Lazy dataset over many NPZ shards.

    Each shard contains arrays:
      - X: (N,T,F) or (N,1,T,F) float32 (forward-filled values)
      - M: (N,T,F) or (N,1,T,F) float32 (observed mask; 1=observed, 0=missing/pad)
      - DT: (N,T,F) or (N,1,T,F) float32 (raw elapsed time since last observation; NO phi transform)
      - y: (N,) (binary label)
      - stay_id: (N,)
      - subject_id: (N,)

    Performance design:
      - Keep shard arrays mmap-backed (no full materialization).
      - Apply normalization per-row in __getitem__.
      - Cache shards with LRU eviction.
      - Normalize shapes to (T,F) by squeezing a singleton leading dim if present.
    """

    def __init__(self, cfg: NPZDatasetConfig):
        self.cfg = cfg
        self.split_dir = os.path.join(cfg.shard_dir, cfg.split)
        if not os.path.isdir(self.split_dir):
            raise FileNotFoundError(f"Split dir not found: {self.split_dir}")

        self.shard_paths = sorted(
            [os.path.join(self.split_dir, f) for f in os.listdir(self.split_dir) if f.endswith(".npz")]
        )
        if len(self.shard_paths) == 0:
            raise FileNotFoundError(f"No npz shards found under: {self.split_dir}")

        # shard sizes and prefix sums for O(log #shards) indexing
        self._shard_sizes: List[int] = []
        self._prefix: List[int] = []
        total = 0
        for p in self.shard_paths:
            with np.load(p, allow_pickle=False) as z:
                n = int(z["y"].shape[0])
            self._shard_sizes.append(n)
            total += n
            self._prefix.append(total)
        self._n_total = total

        # shard cache: shard_idx -> dict (mmap-backed arrays)
        self._cache: Dict[int, Dict[str, Any]] = {}
        self._cache_order: List[int] = []  # LRU: most recent at end

        # normalization stats
        self.mean: Optional[np.ndarray] = None
        self.std: Optional[np.ndarray] = None
        if cfg.normalize:
            if not cfg.stats_path:
                raise ValueError("normalize=True requires stats_path")
            self.mean, self.std = load_stats(cfg.stats_path)

    def __len__(self) -> int:
        return self._n_total

    def _locate(self, idx: int) -> Tuple[int, int]:
        """Map global idx -> (shard_idx, row_idx) using prefix sums."""
        if idx < 0:
            idx = self._n_total + idx
        if idx < 0 or idx >= self._n_total:
            raise IndexError(f"Index out of range: {idx} (len={self._n_total})")

        shard_idx = bisect.bisect_right(self._prefix, idx)
        start = 0 if shard_idx == 0 else self._prefix[shard_idx - 1]
        row_idx = idx - start
        return shard_idx, row_idx

    def _touch_lru(self, shard_idx: int) -> None:
        try:
            self._cache_order.remove(shard_idx)
        except ValueError:
            pass
        self._cache_order.append(shard_idx)

    def _evict_if_needed(self) -> None:
        limit = int(self.cfg.cache_limit)
        if limit <= 0:
            self._cache.clear()
            self._cache_order.clear()
            return

        while len(self._cache_order) > limit:
            old = self._cache_order.pop(0)  # least-recent
            self._cache.pop(old, None)

    def _load_shard(self, shard_idx: int) -> Dict[str, Any]:
        if shard_idx in self._cache:
            self._touch_lru(shard_idx)
            return self._cache[shard_idx]

        p = self.shard_paths[shard_idx]
        # Load fully into RAM for extreme speed (eliminating mmap disk overhead)
        z = np.load(p, allow_pickle=False)

        shard = {
            "X": z["X"][:],
            "M": z["M"][:],
            "DT": z["DT"][:],
            "y": z["y"][:],
            "stay_id": z["stay_id"][:],
            "subject_id": z["subject_id"][:],
        }

        self._cache[shard_idx] = shard
        self._touch_lru(shard_idx)
        self._evict_if_needed()
        return shard

    @staticmethod
    def _ensure_TF(a: np.ndarray, name: str) -> np.ndarray:
        """
        Ensure per-sample array shape is (T,F).
        Accepts (T,F) or (1,T,F) and squeezes the singleton leading dim.
        """
        if a.ndim == 3 and a.shape[0] == 1:
            a = a[0]
        if a.ndim != 2:
            raise ValueError(f"{name} must be 2D (T,F) after squeeze. Got shape={a.shape}")
        return a

    def __getitem__(self, idx: int):
        shard_idx, row_idx = self._locate(idx)
        shard = self._load_shard(shard_idx)

        X = np.asarray(shard["X"][row_idx], dtype=np.float32)
        M = np.asarray(shard["M"][row_idx], dtype=np.float32)
        DT = np.asarray(shard["DT"][row_idx], dtype=np.float32)

        # Fix shape mismatch: (1,T,F) -> (T,F)
        X = self._ensure_TF(X, "X")
        M = self._ensure_TF(M, "M")
        DT = self._ensure_TF(DT, "DT")

        # Normalize per-row
        if self.cfg.normalize and self.mean is not None and self.std is not None:
            X = apply_normalization(X, self.mean, self.std, clip_value=self.cfg.clip_value)

        y = float(np.asarray(shard["y"][row_idx], dtype=np.float32))
        stay_id = int(np.asarray(shard["stay_id"][row_idx], dtype=np.int64))
        subject_id = int(np.asarray(shard["subject_id"][row_idx], dtype=np.int64))

        if self.cfg.return_torch:
            return (
                torch.from_numpy(X),
                torch.from_numpy(M),
                torch.from_numpy(DT),
                torch.tensor(y, dtype=torch.float32),
                torch.tensor(stay_id, dtype=torch.long),
                torch.tensor(subject_id, dtype=torch.long),
            )

        return X, M, DT, y, stay_id, subject_id
