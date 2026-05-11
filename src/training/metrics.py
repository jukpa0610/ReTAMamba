from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score


def compute_ece(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """
    Expected Calibration Error for binary probabilities.

    Uses equal-width bins on [0, 1]. Lower is better.
    """
    y_true = np.asarray(y_true, dtype=np.float32).reshape(-1)
    y_prob = np.asarray(y_prob, dtype=np.float32).reshape(-1)

    if y_true.size == 0:
        return float("nan")

    y_true_bin = (y_true > 0.0).astype(np.float32)
    y_prob = np.clip(y_prob, 0.0, 1.0)

    edges = np.linspace(0.0, 1.0, int(n_bins) + 1, dtype=np.float32)
    ece = 0.0
    n = float(y_true_bin.size)

    for i in range(int(n_bins)):
        left = edges[i]
        right = edges[i + 1]
        if i == int(n_bins) - 1:
            mask = (y_prob >= left) & (y_prob <= right)
        else:
            mask = (y_prob >= left) & (y_prob < right)

        if not np.any(mask):
            continue

        conf = float(np.mean(y_prob[mask]))
        acc = float(np.mean(y_true_bin[mask]))
        weight = float(np.sum(mask)) / n
        ece += weight * abs(acc - conf)

    return float(ece)


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    ece_bins: int = 10,
) -> dict:
    """
    Binary metrics with robustness against NaN/Inf.

    - Flattens inputs
    - Drops non-finite pairs (y_true, y_prob)
    - Guards AUROC/AUPRC when only one class exists
    - Reports calibration metrics (Brier score, ECE)
    """
    y_true = np.asarray(y_true, dtype=np.float32).reshape(-1)
    y_prob = np.asarray(y_prob, dtype=np.float32).reshape(-1)

    if y_true.shape[0] != y_prob.shape[0]:
        raise ValueError(f"y_true/y_prob length mismatch: {y_true.shape} vs {y_prob.shape}")

    # Drop non-finite entries (prevents sklearn 'Input contains NaN.')
    finite = np.isfinite(y_true) & np.isfinite(y_prob)
    if not np.all(finite):
        n_bad = int((~finite).sum())
        print(f"[METRIC] Warning: non-finite values detected. Dropping {n_bad}/{y_true.size}.")
        y_true = y_true[finite]
        y_prob = y_prob[finite]

    if y_true.size == 0:
        return {
            "auroc": float("nan"),
            "auprc": float("nan"),
            "brier": float("nan"),
            "ece": float("nan"),
        }

    # Ensure y_true is in {0,1} if it comes as float (common in pipelines)
    # (If your pipeline already guarantees this, it's harmless.)
    # Values >0 treated as positive.
    y_true_bin = (y_true > 0.0).astype(np.int32)

    if len(np.unique(y_true_bin)) < 2:
        y_prob = np.clip(y_prob, 0.0, 1.0)
        brier = float(np.mean((y_prob - y_true_bin.astype(np.float32)) ** 2))
        ece = compute_ece(y_true_bin, y_prob, n_bins=ece_bins)
        return {
            "auroc": float("nan"),
            "auprc": float("nan"),
            "brier": brier,
            "ece": ece,
        }

    # Probabilities should be finite; optionally clamp to [0,1] for stability.
    y_prob = np.clip(y_prob, 0.0, 1.0)

    auroc = roc_auc_score(y_true_bin, y_prob)
    auprc = average_precision_score(y_true_bin, y_prob)
    brier = float(np.mean((y_prob - y_true_bin.astype(np.float32)) ** 2))
    ece = compute_ece(y_true_bin, y_prob, n_bins=ece_bins)
    return {
        "auroc": float(auroc),
        "auprc": float(auprc),
        "brier": brier,
        "ece": ece,
    }
