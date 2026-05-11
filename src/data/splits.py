# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import os
import random
import hashlib
from datetime import datetime, timezone
from typing import Dict, List, Sequence, Optional, Any, Literal


SplitDict = Dict[str, List[int]]
SplitFormat = Literal["simple", "with_meta"]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _fingerprint_subject_ids(subject_ids: Sequence[int]) -> str:
    """
    Stable fingerprint of the *set* of subject_ids.
    Useful to detect mismatched cohort vs split file.
    """
    arr = sorted(map(int, subject_ids))
    raw = ",".join(map(str, arr)).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def validate_splits(
    splits: SplitDict,
    subject_ids: Optional[Sequence[int]] = None,
    require_keys: Sequence[str] = ("train", "val", "test"),
) -> None:
    """
    Validates:
      - required keys exist
      - all entries are ints
      - no overlap between splits
      - (optional) union equals provided subject_ids set
    """
    for k in require_keys:
        if k not in splits:
            raise ValueError(f"Missing split key: {k}")

    train = list(map(int, splits["train"]))
    val = list(map(int, splits["val"]))
    test = list(map(int, splits["test"]))

    set_tr, set_va, set_te = set(train), set(val), set(test)

    if len(set_tr) != len(train) or len(set_va) != len(val) or len(set_te) != len(test):
        raise ValueError("Duplicate subject_id found within a split.")

    if (set_tr & set_va) or (set_tr & set_te) or (set_va & set_te):
        raise ValueError("Overlap detected across splits.")

    if subject_ids is not None:
        base = set(map(int, subject_ids))
        union = set_tr | set_va | set_te
        if union != base:
            missing = sorted(base - union)[:10]
            extra = sorted(union - base)[:10]
            raise ValueError(
                f"Split union != provided subject_ids. "
                f"missing(example)={missing}, extra(example)={extra}"
            )


def make_subject_splits(
    subject_ids: Sequence[int],
    seed: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    sort_before_shuffle: bool = True,
) -> SplitDict:
    """
    Deterministic subject-level split.

    Key point:
      - If subject_ids input order can vary across runs, you SHOULD sort first.
      - Then apply seeded shuffle.

    This prevents 'same seed but different cohort row order -> different split' issues.
    """
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("Ratios must sum to 1.0")

    subject_ids = list(map(int, subject_ids))
    if sort_before_shuffle:
        subject_ids = sorted(subject_ids)

    rng = random.Random(int(seed))
    rng.shuffle(subject_ids)

    n = len(subject_ids)
    n_train = int(n * float(train_ratio))
    n_val = int(n * float(val_ratio))
    n_test = n - n_train - n_val

    train = subject_ids[:n_train]
    val = subject_ids[n_train:n_train + n_val]
    test = subject_ids[n_train + n_val:]

    assert len(train) + len(val) + len(test) == n
    assert len(test) == n_test

    splits = {"train": train, "val": val, "test": test}
    validate_splits(splits)  # internal consistency
    return splits


def make_subject_splits_with_meta(
    subject_ids: Sequence[int],
    seed: int,
    train_ratio: float = 0.70,
    val_ratio: float = 0.10,
    test_ratio: float = 0.20,
    sort_before_shuffle: bool = True,
    tag: str = "",
) -> Dict[str, Any]:
    """
    Returns a dict containing both splits and metadata.

    Format:
      {
        "meta": {...},
        "splits": {"train":[...], "val":[...], "test":[...]}
      }
    """
    splits = make_subject_splits(
        subject_ids=subject_ids,
        seed=seed,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        sort_before_shuffle=sort_before_shuffle,
    )

    meta = {
        "created_utc": _utc_now_iso(),
        "seed": int(seed),
        "ratios": {"train": float(train_ratio), "val": float(val_ratio), "test": float(test_ratio)},
        "n_subjects": int(len(list(subject_ids))),
        "subject_fingerprint": _fingerprint_subject_ids(subject_ids),
        "sort_before_shuffle": bool(sort_before_shuffle),
        "tag": str(tag),
        "format_version": 1,
    }
    return {"meta": meta, "splits": splits}


def save_splits(
    splits: SplitDict,
    path: str,
    ensure_ascii: bool = False,
) -> None:
    """
    Backward-compatible save: stores only the splits dict.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    validate_splits(splits)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2, ensure_ascii=ensure_ascii)


def save_splits_with_meta(
    payload: Dict[str, Any],
    path: str,
    ensure_ascii: bool = False,
) -> None:
    """
    Saves {"meta":..., "splits":...}.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if "splits" not in payload:
        raise ValueError("payload must include 'splits'")
    validate_splits(payload["splits"])
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=ensure_ascii)


def load_splits(path: str) -> SplitDict:
    """
    Backward-compatible load:
      - if file contains {"train":..., "val":..., "test":...} -> return it
      - if file contains {"meta":..., "splits":...} -> return "splits"
    """
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)

    if "splits" in d and isinstance(d["splits"], dict):
        splits = {k: list(map(int, v)) for k, v in d["splits"].items()}
    else:
        splits = {k: list(map(int, v)) for k, v in d.items()}

    validate_splits(splits)
    return splits


def load_splits_with_meta(path: str) -> Dict[str, Any]:
    """
    Loads a splits file.
    If only splits are present, returns {"meta":{}, "splits":...}.
    """
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)

    if "splits" in d and isinstance(d["splits"], dict):
        payload = d
        validate_splits(payload["splits"])
        return payload

    splits = {k: list(map(int, v)) for k, v in d.items()}
    validate_splits(splits)
    return {"meta": {}, "splits": splits}
