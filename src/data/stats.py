# -*- coding: utf-8 -*-
from __future__ import annotations

import os
from typing import Iterable, Tuple, Dict, Literal, Optional

import numpy as np


StatsMode = Literal["observed", "filled", "observed_or_filled"]


def compute_mean_std_from_shards(
    shard_paths: Iterable[str],
    key_x: str = "X",
    key_m: str = "M",
    mode: StatsMode = "observed",
    eps: float = 1e-6,
    mask_clip: bool = True,
    verbose: bool = False,
) -> Dict[str, np.ndarray]:
    """
    Compute per-feature mean/std from shard NPZ files.

    Modes:
      - "observed": uses only observed entries (mask==1):
            mean_f = sum(x * m) / sum(m)
            var_f  = sum(x^2 * m) / sum(m) - mean_f^2
        This is the default ICU time-series normalization protocol used here.

      - "filled": uses all values in X (ignores mask):
            mean_f = mean over all (N,T) entries for each feature
            var_f  = E[x^2] - mean^2
        This matches some pipelines where X is already imputed/filled and stats are computed on the filled series.

      - "observed_or_filled": compute observed stats, but for features with sum(m)=0,
        fallback to filled stats for those features.

    Notes:
      - If your shard X is forward-filled, "observed" still works (because m gates contribution),
        but "filled" will include filled values by design.
      - For strict "observed raw-only stats", you should store raw_X separately at shard creation time.

    Returns:
      {"mean": (F,), "std": (F,), "count": (F,)} where count is denom used for stats
    """
    eps = float(eps)
    shard_paths = list(shard_paths)
    if len(shard_paths) == 0:
        raise ValueError("No shards provided.")

    # Accumulators (float64 for numeric stability)
    sum_x_obs = None
    sum_x2_obs = None
    sum_m = None

    # For filled stats
    sum_x_all = None
    sum_x2_all = None
    count_all = None

    for p in shard_paths:
        with np.load(p, allow_pickle=False) as z:
            X = np.asarray(z[key_x], dtype=np.float32)  # (N,T,F)
            M = np.asarray(z[key_m], dtype=np.float32)  # (N,T,F)

        # sanitize raw arrays (robustness)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        M = np.nan_to_num(M, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        if mask_clip:
            M = np.clip(M, 0.0, 1.0)

        # (F,)
        if mode in ("observed", "observed_or_filled"):
            xm = (X * M).sum(axis=(0, 1), dtype=np.float64)
            x2m = ((X * X) * M).sum(axis=(0, 1), dtype=np.float64)
            mm = M.sum(axis=(0, 1), dtype=np.float64)

            if sum_x_obs is None:
                sum_x_obs = xm
                sum_x2_obs = x2m
                sum_m = mm
            else:
                sum_x_obs += xm
                sum_x2_obs += x2m
                sum_m += mm

        if mode in ("filled", "observed_or_filled"):
            # count per feature = N*T (same for all features), but keep vector for consistency
            # X shape: (N,T,F)
            NT = float(X.shape[0] * X.shape[1])
            xa = X.sum(axis=(0, 1), dtype=np.float64)
            x2a = (X * X).sum(axis=(0, 1), dtype=np.float64)
            ca = np.full(X.shape[-1], NT, dtype=np.float64)

            if sum_x_all is None:
                sum_x_all = xa
                sum_x2_all = x2a
                count_all = ca
            else:
                sum_x_all += xa
                sum_x2_all += x2a
                count_all += ca

    F = None
    if sum_m is not None:
        F = sum_m.shape[0]
    elif count_all is not None:
        F = count_all.shape[0]
    else:
        raise ValueError("Failed to accumulate stats (unexpected).")

    def _finalize(sum_x, sum_x2, denom_vec):
        denom = np.maximum(denom_vec, eps)
        mean = sum_x / denom
        ex2 = sum_x2 / denom
        var = ex2 - (mean * mean)
        var = np.maximum(var, 0.0)
        std = np.sqrt(np.maximum(var, eps))

        mean = np.nan_to_num(mean, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        std = np.nan_to_num(std, nan=1.0, posinf=1.0, neginf=1.0).astype(np.float32)
        std = np.where(std < eps, 1.0, std).astype(np.float32)

        denom_out = np.nan_to_num(denom_vec, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        return mean, std, denom_out

    if mode == "observed":
        mean, std, cnt = _finalize(sum_x_obs, sum_x2_obs, sum_m)
        if verbose:
            zero = int(np.sum(cnt < eps))
            print(f"[stats] mode=observed | F={F} | zero-count-features={zero}")
        return {"mean": mean, "std": std, "count": cnt}

    if mode == "filled":
        mean, std, cnt = _finalize(sum_x_all, sum_x2_all, count_all)
        if verbose:
            print(f"[stats] mode=filled | F={F} | count-per-feature={cnt[0]:.1f}")
        return {"mean": mean, "std": std, "count": cnt}

    # observed_or_filled
    mean_obs, std_obs, cnt_obs = _finalize(sum_x_obs, sum_x2_obs, sum_m)
    mean_all, std_all, cnt_all = _finalize(sum_x_all, sum_x2_all, count_all)

    use_filled = cnt_obs < eps
    mean = mean_obs.copy()
    std = std_obs.copy()
    cnt = cnt_obs.copy()

    mean[use_filled] = mean_all[use_filled]
    std[use_filled] = std_all[use_filled]
    cnt[use_filled] = cnt_all[use_filled]

    if verbose:
        fallback = int(np.sum(use_filled))
        print(f"[stats] mode=observed_or_filled | F={F} | fallback-features={fallback}")

    return {"mean": mean, "std": std, "count": cnt}


# Backward-compatible alias (your existing imports may use this name)
def compute_masked_mean_std_from_shards(
    shard_paths: Iterable[str],
    key_x: str = "X",
    key_m: str = "M",
    eps: float = 1e-6,
) -> Dict[str, np.ndarray]:
    """
    Backward-compatible wrapper.
    Default behavior remains the same as your previous code: observed-only masked stats.
    """
    return compute_mean_std_from_shards(
        shard_paths=shard_paths,
        key_x=key_x,
        key_m=key_m,
        mode="observed",
        eps=eps,
        mask_clip=True,
        verbose=False,
    )


def save_stats(stats: Dict[str, np.ndarray], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    mean = np.asarray(stats["mean"], dtype=np.float32)
    std = np.asarray(stats["std"], dtype=np.float32)

    # optional: store count if present
    if "count" in stats:
        count = np.asarray(stats["count"], dtype=np.float32)
        np.savez_compressed(path, mean=mean, std=std, count=count)
    else:
        np.savez_compressed(path, mean=mean, std=std)


def load_stats(path: str) -> Tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        mean = np.asarray(z["mean"], dtype=np.float32)
        std = np.asarray(z["std"], dtype=np.float32)

    mean = np.nan_to_num(mean, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    std = np.nan_to_num(std, nan=1.0, posinf=1.0, neginf=1.0).astype(np.float32)

    eps = 1e-6
    std = np.where(std < eps, 1.0, std).astype(np.float32)

    return mean, std


def apply_normalization(
    X: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    clip_value: float = 0.0,
) -> np.ndarray:
    """
    Normalize X with safety:
      - accepts X as (T,F) or (N,T,F)
      - sanitizes X first (NaN/Inf -> 0)
      - safeguards std
      - optional clipping
      - sanitizes output again
    """
    X = np.asarray(X, dtype=np.float32)
    mean = np.asarray(mean, dtype=np.float32)
    std = np.asarray(std, dtype=np.float32)

    if mean.ndim != 1 or std.ndim != 1 or mean.shape != std.shape:
        raise ValueError(f"mean/std must be 1D and same shape. mean={mean.shape}, std={std.shape}")

    if X.ndim not in (2, 3):
        raise ValueError(f"X must be (T,F) or (N,T,F). got {X.shape}")

    if X.shape[-1] != mean.shape[0]:
        raise ValueError(f"feature dim mismatch: X={X.shape}, mean={mean.shape}, std={std.shape}")

    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    eps = 1e-6
    std_safe = np.where(std < eps, 1.0, std).astype(np.float32)

    if X.ndim == 2:
        Y = (X - mean[None, :]) / std_safe[None, :]
    else:
        Y = (X - mean[None, None, :]) / std_safe[None, None, :]

    cv = float(clip_value)
    if cv and cv > 0:
        Y = np.clip(Y, -cv, cv)

    Y = np.nan_to_num(Y, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return Y
