#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
src/data/build_physionet2012_shards.py

Build PhysioNet 2012 cohort, parse txt records, extract features,
aggregate into hourly bins, apply filters, and shard into NPZ.
Maintains identical NPZ structure to MIMIC-IV shards.
"""

from __future__ import annotations

import os
import gc
import json
import argparse
import random
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.config.configs import PathsConfig, DataConfig
from src.data.preprocessing_constants import FEATURES_17

# PhysioNet 2012 specific mappings to FEATURES_17
# Values must exactly match FEATURES_17 elements
PHYSIONET_TO_MIMIC = {
    # Non-invasive BPs
    "NIDiasABP": ("Diastolic blood pressure", False),
    "NISysABP": ("Systolic blood pressure", False),
    "NIMAP": ("Mean blood pressure", False),
    
    # Invasive BPs (higher priority)
    "DiasABP": ("Diastolic blood pressure", True),
    "SysABP": ("Systolic blood pressure", True),
    "MAP": ("Mean blood pressure", True),

    "FiO2": ("Fraction inspired oxygen", True),
    "GCS": ("Glasgow Coma Scale total", True), 
    "Glucose": ("Glucose", True),
    "HR": ("Heart Rate", True),
    "Height": ("Height", True),
    "SaO2": ("Oxygen saturation", True),
    "RespRate": ("Respiratory rate", True),
    "Temp": ("Temperature", True),
    "Weight": ("Weight", True),
    "pH": ("pH", True),
    
    # Note: Capillary refill rate, GCS eye/motor/verbal are generally not present 
    # as hourly variables in PhysioNet2012 in the same way, or not mapped standardly.
}

def _try_import_splits():
    try:
        from src.data.splits import make_subject_splits, save_splits, load_splits
        return make_subject_splits, save_splits, load_splits
    except Exception:
        return None, None, None

def _try_import_stats():
    try:
        from src.data.stats import compute_mean_std_from_shards, save_stats
        return compute_mean_std_from_shards, save_stats
    except Exception:
        try:
            from src.data.stats import compute_masked_mean_std_from_shards as compute_mean_std_from_shards
            from src.data.stats import save_stats
            return compute_mean_std_from_shards, save_stats
        except Exception:
            return None, None

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def _ffill_and_dt(
    X: np.ndarray,
    M: np.ndarray,
    dt_cap: float,
    init_dt: str = "cap",
) -> Tuple[np.ndarray, np.ndarray]:
    L, F = X.shape
    X_out = X.copy().astype(np.float32)
    DT = np.zeros((L, F), dtype=np.float32)

    last_obs_val = np.full(F, np.nan, dtype=np.float32)

    if init_dt == "zero":
        time_since_last = np.zeros(F, dtype=np.float32)
    else:
        time_since_last = np.full(F, dt_cap, dtype=np.float32)

    for t in range(L):
        mask_t = (M[t] == 1)
        DT[t, mask_t] = 0.0
        DT[t, ~mask_t] = time_since_last[~mask_t]

        last_obs_val[mask_t] = X[t, mask_t]
        X_out[t, ~mask_t] = last_obs_val[~mask_t]

        time_since_last[~mask_t] = np.minimum(time_since_last[~mask_t] + 1.0, dt_cap)
        time_since_last[mask_t] = 0.0

    return X_out, DT

def _default_splits_path(paths: PathsConfig, task_name: str) -> str:
    return os.path.join(paths.artifacts_task_dir(task_name), "splits.json")

def load_physionet_outcomes(data_dir: str) -> pd.DataFrame:
    print("[1/3] Loading Cohort Outcomes...")
    dfs = []
    for s in ["a", "b", "c"]:
        p = os.path.join(data_dir, f"Outcomes-{s}.txt")
        if os.path.exists(p):
            # Skip the first row if it contains headers, but pandas usually handles this.
            # RecordID,SAPS-I,SOFA,Length_of_stay,Survival,In-hospital_death
            df = pd.read_csv(p)
            dfs.append(df)
        else:
            print(f"Warning: {p} not found.")
    
    if not dfs:
        raise FileNotFoundError(f"No Outcomes-*.txt files found in {data_dir}. Please ensure dataset is populated.")
        
    outcomes = pd.concat(dfs, ignore_index=True)
    outcomes = outcomes[["RecordID", "In-hospital_death"]].rename(
        columns={"RecordID": "stay_id", "In-hospital_death": "label"}
    )
    return outcomes

def parse_physionet_record(filepath: str, window_hours: int) -> pd.DataFrame:
    """
    Parses a single patient txt file.
    Format: Time,Parameter,Value
    Example: 00:42,HR,73
    """
    try:
        # First check if the file has a header.
        with open(filepath, 'r') as f:
            first_line = f.readline().strip()
            if first_line == "Time,Parameter,Value":
                df = pd.read_csv(filepath, header=0)
            else:
                df = pd.read_csv(filepath, header=None, names=["Time", "Parameter", "Value"])
    except Exception:
        return pd.DataFrame()
        
    if df.empty:
        return df

    # CRITICAL: Missing values are represented as -1.
    df.loc[df["Value"] == -1, "Value"] = np.nan
    df = df.dropna(subset=["Value"])

    # Parse Time (hh:mm)
    time_parts = df["Time"].str.split(":", expand=True)
    if time_parts.shape[1] != 2:
        return pd.DataFrame()

    df["hh"] = pd.to_numeric(time_parts[0], errors="coerce")
    df["mm"] = pd.to_numeric(time_parts[1], errors="coerce")
    df = df.dropna(subset=["hh", "mm"])
    
    # CRITICAL: Hour Binning Policy
    df["t_minutes"] = df["hh"] * 60 + df["mm"]
    df["hour_idx"] = (df["t_minutes"] // 60).astype(int)
    
    df = df[(df["hour_idx"] >= 0) & (df["hour_idx"] < window_hours)]
    
    # Needs mapping
    df["mapped_feature"] = df["Parameter"].map(lambda x: PHYSIONET_TO_MIMIC.get(x, (None, False))[0])
    df["is_invasive"] = df["Parameter"].map(lambda x: PHYSIONET_TO_MIMIC.get(x, (None, False))[1])
    
    df = df.dropna(subset=["mapped_feature"])
    
    return df[["hour_idx", "mapped_feature", "is_invasive", "Value"]]

def build_patient_matrix(
    df_events: pd.DataFrame, 
    window_hours: int, 
    agg_rule: str,
    feature_to_idx: Dict[str, int]
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Applies aggregation and invasive vs non-invasive collision policies.
    Returns X (W, F) and M (W, F)
    """
    W = window_hours
    F = len(FEATURES_17)
    
    X = np.full((W, F), np.nan, dtype=np.float32)
    M = np.zeros((W, F), dtype=np.float32)
    
    if df_events.empty:
        return X, M

    # Sort to ensure `last` works correctly.
    # We sort by is_invasive (False then True) so True comes last and overrides if agg_rule="last"
    # Actually wait, `agg_rule` needs to be applied *within* the priority.
    
    # Separate invasive and non-invasive
    df_noninv = df_events[~df_events["is_invasive"]]
    df_inv = df_events[df_events["is_invasive"]]
    
    def _agg(chunk):
        if chunk.empty: return chunk
        if agg_rule == "mean": return chunk.groupby(["hour_idx", "mapped_feature"])["Value"].mean().reset_index()
        if agg_rule == "median": return chunk.groupby(["hour_idx", "mapped_feature"])["Value"].median().reset_index()
        # else "last"
        return chunk.groupby(["hour_idx", "mapped_feature"])["Value"].last().reset_index()

    agg_noninv = _agg(df_noninv)
    agg_inv = _agg(df_inv)
    
    # Fill non-invasive first
    for _, row in agg_noninv.iterrows():
        h = int(row["hour_idx"])
        f_idx = feature_to_idx.get(row["mapped_feature"])
        if f_idx is not None and 0 <= h < W:
            X[h, f_idx] = float(row["Value"])
            M[h, f_idx] = 1.0

    # Fill invasive (overwrites non-invasive if present in same hour)
    for _, row in agg_inv.iterrows():
        h = int(row["hour_idx"])
        f_idx = feature_to_idx.get(row["mapped_feature"])
        if f_idx is not None and 0 <= h < W:
            X[h, f_idx] = float(row["Value"])
            M[h, f_idx] = 1.0
            
    return X, M

def _save_shard(
    paths: PathsConfig,
    task_name: str,
    split: str,
    idx: int,
    Xs: List[np.ndarray],
    Ms: List[np.ndarray],
    DTs: List[np.ndarray],
    ys: List[float],
    stay_ids: List[int],
    feature_names: List[str]
):
    out_dir = os.path.join(paths.artifacts_task_dir(task_name), "shards", split)
    ensure_dir(out_dir)
    path = os.path.join(out_dir, f"shard{idx:04d}.npz")

    np.savez_compressed(
        path,
        X=np.stack(Xs),
        M=np.stack(Ms),
        DT=np.stack(DTs),
        y=np.array(ys, dtype=np.float32),
        stay_id=np.array(stay_ids, dtype=np.int64),
        subject_id=np.array(stay_ids, dtype=np.int64), # subject=stay in PhysioNet
        feature_names=np.array(feature_names, dtype=str)
    )
    print(f"     Saved {path} ({len(Xs)} samples)")

def build_physionet2012_shards(args, paths: PathsConfig, data: DataConfig):
    data_dir = os.path.join(paths.project_root, "physionet.org", "files", "challenge-2012", "1.0.0")
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Missing physionet data directory: {data_dir}")

    cohort = load_physionet_outcomes(data_dir)
    print(f"   -> Cohort size: {len(cohort)} stays")

    # 2) Splits
    make_subject_splits, save_splits, load_splits = _try_import_splits()
    if make_subject_splits is None:
        raise RuntimeError("src.data.splits is not importable.")

    splits_path = args.splits_path.strip() if args.splits_path else _default_splits_path(paths, data.task_name)

    if os.path.exists(splits_path) and not args.force_resplit:
        splits_subj = load_splits(splits_path)
        print(f"[2/3] Loaded splits from {splits_path}")
    else:
        print("[2/3] Creating new patient-level splits...")
        all_subjects = sorted(map(int, cohort["stay_id"].unique().tolist()))
        splits_subj = make_subject_splits(
            subject_ids=all_subjects,
            seed=int(args.split_seed),
            train_ratio=float(args.train_ratio),
            val_ratio=float(args.val_ratio),
            test_ratio=float(args.test_ratio),
        )
        ensure_dir(os.path.dirname(splits_path))
        save_splits(splits_subj, splits_path)
        print(f"       Saved splits to {splits_path}")

    # Map back to stays
    splits = {
        "train": set(splits_subj["train"]),
        "val": set(splits_subj["val"]),
        "test": set(splits_subj["test"]),
    }

    cohort_idx = cohort.set_index("stay_id")

    # Feature mapping
    feature_to_idx = {name: i for i, name in enumerate(FEATURES_17)}
    W = int(args.window_hours)
    F = len(FEATURES_17)
    
    print(f"[3/3] Sharding with W={W}, F={F}...")
    
    # Locate all patient files
    patient_files = {}
    for subset in ["set-a", "set-b", "set-c"]:
        subset_dir = os.path.join(data_dir, subset)
        if os.path.exists(subset_dir):
            for file in os.listdir(subset_dir):
                if file.endswith(".txt"):
                    stay_id = int(file.split(".")[0])
                    patient_files[stay_id] = os.path.join(subset_dir, file)

    for split_name in ["train", "val", "test"]:
        stay_ids = splits[split_name]
        if not stay_ids:
            continue
            
        print(f"   -> Generating {split_name} shards ({len(stay_ids)} stays)...")
        stay_list = sorted(list(stay_ids)) 
        
        BATCH_SIZE = int(args.stay_batch_size)
        shard_idx = 0
        
        X_list, M_list, DT_list, y_list, sid_list = [], [], [], [], []
        
        for i in tqdm(range(0, len(stay_list), BATCH_SIZE)):
            batch_stays = stay_list[i: i + BATCH_SIZE]
            
            for stay_id in batch_stays:
                if stay_id not in cohort_idx.index: continue
                if stay_id not in patient_files: continue
                
                label = float(cohort_idx.loc[stay_id, "label"])
                fpath = patient_files[stay_id]
                
                df_events = parse_physionet_record(fpath, W)
                X, M = build_patient_matrix(df_events, W, str(args.agg_rule).lower(), feature_to_idx)
                
                X_ffill, DT = _ffill_and_dt(X, M, float(args.dt_cap), init_dt=str(args.dt_init))
                
                X_list.append(X_ffill)
                M_list.append(M)
                DT_list.append(DT.astype(np.float32))
                y_list.append(label)
                sid_list.append(int(stay_id))
                
                if len(X_list) >= int(args.shard_size):
                    _save_shard(paths, data.task_name, split_name, shard_idx, X_list, M_list, DT_list, y_list, sid_list, FEATURES_17)
                    shard_idx += 1
                    X_list, M_list, DT_list, y_list, sid_list = [], [], [], [], []
                    
            gc.collect()

        if X_list:
            _save_shard(paths, data.task_name, split_name, shard_idx, X_list, M_list, DT_list, y_list, sid_list, FEATURES_17)

    # Stats
    print("[4/4] Done. Computing Stats (Train Split Only)...")
    import glob
    compute_mean_std_from_shards, save_stats = _try_import_stats()
    stats_path = os.path.join(paths.artifacts_task_dir(data.task_name), "stats_train.npz")
    shard_pattern = os.path.join(paths.artifacts_task_dir(data.task_name), "shards", "train", "*.npz")
    shard_files = sorted(glob.glob(shard_pattern))

    if shard_files and compute_mean_std_from_shards:
        try:
            stats = compute_mean_std_from_shards(
                shard_paths=shard_files, key_x="X", key_m="M",
                mode=str(args.stats_mode), eps=float(args.stats_eps),
                mask_clip=True, verbose=True,
            )
        except TypeError:
            stats = compute_mean_std_from_shards(
                shard_paths=shard_files, key_x="X", key_m="M", eps=float(args.stats_eps)
            )
        save_stats(stats, stats_path)
        print(f"     Saved stats to {stats_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_root", type=str, default=".")
    parser.add_argument("--task_name", type=str, default="physionet2012_mortality_W48")
    parser.add_argument("--window_hours", type=int, default=48)
    parser.add_argument("--dt_cap", type=float, default=48.0)
    parser.add_argument("--dt_init", type=str, default="cap", choices=["cap", "zero"])
    parser.add_argument("--agg_rule", type=str, default="mean", choices=["last", "mean", "median"])
    parser.add_argument("--shard_size", type=int, default=2048)
    parser.add_argument("--stay_batch_size", type=int, default=2048)
    parser.add_argument("--split_seed", type=int, default=42)
    parser.add_argument("--splits_path", type=str, default="")
    parser.add_argument("--force_resplit", action="store_true")
    parser.add_argument("--train_ratio", type=float, default=0.70)
    parser.add_argument("--val_ratio", type=float, default=0.10)
    parser.add_argument("--test_ratio", type=float, default=0.20)
    parser.add_argument("--stats_mode", type=str, default="observed", choices=["observed", "filled", "observed_or_filled"])
    parser.add_argument("--stats_eps", type=float, default=1e-6)

    args = parser.parse_args()
    paths = PathsConfig(project_root=args.project_root)
    data = DataConfig(task_name=args.task_name)
    data.shard_size = args.shard_size
    data.window_hours = args.window_hours
    data.dt_cap = args.dt_cap

    random.seed(args.split_seed)
    np.random.seed(args.split_seed)

    build_physionet2012_shards(args, paths, data)
