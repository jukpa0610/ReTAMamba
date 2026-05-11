#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
src/data/build_eicu_shards.py

Build eICU cohort, extract features from vitalPeriodic/vitalAperiodic/lab,
aggregate into hourly bins, apply filters, and shard into NPZ.
Maintains identical NPZ structure to MIMIC-IV shards.
"""

from __future__ import annotations

import os
import gc
import json
import argparse
import random
import re
from typing import Dict, List, Tuple

import duckdb
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.config.configs import PathsConfig, DataConfig
from src.data.preprocessing_constants import FEATURES_17, OUTLIER_RANGES

# ========================================
# Pre-defined Mappings & Policies
# ========================================

# For Vitals (direct table extraction)
# (feature_name, is_invasive)
EICU_PERIODIC_MAP = {
    "heartrate": ("Heart Rate", False), 
    "temperature": ("Temperature", False),
    "sao2": ("Oxygen saturation", False),
    "respiration": ("Respiratory rate", False),
    "systemicsystolic": ("Systolic blood pressure", True),
    "systemicdiastolic": ("Diastolic blood pressure", True),
    "systemicmean": ("Mean blood pressure", True)
}

EICU_APERIODIC_MAP = {
    "noninvasivesystolic": ("Systolic blood pressure", False),
    "noninvasivediastolic": ("Diastolic blood pressure", False),
    "noninvasivemean": ("Mean blood pressure", False)
}

# For Labs (whitelist filters)
# The key is the target FEATURE_17 name. The values are mandatory substrings 
# the `labname` must contain (all MUST match, lowercased). Exception filters defined logically below.
EICU_LAB_WHITELIST = {
    "Glucose": [["glucose"]],
    "pH": [["ph"]],
    "Fraction inspired oxygen": [["fio2"], ["fi o2"], ["fraction of inspired oxygen"]]
}
EICU_LAB_BLACKLIST = {
    "Glucose": ["urine", "csf", "fluid", "pleural", "estimated"],
    "pH": ["urine", "pleural", "fluid", "stool", "gastric"]
}

def parse_fio2(v_str):
    if pd.isna(v_str): return None
    s = str(v_str)
    found = re.findall(r"[-+]?\d*\.?\d+", s)
    if not found: return None
    try:
        v = float(found[0])
        # percent vs fraction
        if v > 1.5:
            v = v / 100.0
        return min(max(v, 0.21), 1.0)
    except Exception:
        return None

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


def build_cohort(con: duckdb.DuckDBPyConnection, req_min_los: float, eicu_dir: str) -> pd.DataFrame:
    print(f"[1/5] Building eICU Cohort (Min LOS >= {req_min_los:.0f}h)...")
    
    patient_path = os.path.join(eicu_dir, "patient.csv.gz")
    if not os.path.exists(patient_path):
        raise FileNotFoundError(f"Missing eICU table: {patient_path}")
        
    con.execute(f"CREATE OR REPLACE VIEW patient AS SELECT * FROM read_csv_auto('{patient_path}')")
    
    # CRITICAL: Age parsing. '> 89' maps to 90.
    # CRITICAL: Label is 'Expired' in hospitalDischargeStatus
    # CRITICAL: LOS filter logic: unitdischargeoffset >= 48*60
    
    req_min_offset = req_min_los * 60.0
    
    query = f"""
    WITH parsed_age AS (
        SELECT 
            patientunitstayid AS stay_id,
            uniquepid AS subject_str,
            DENSE_RANK() OVER (ORDER BY uniquepid) AS subject_id,
            CASE 
                WHEN age = '> 89' THEN 90
                WHEN age IS NULL OR age = '' THEN NULL
                WHEN age = '0.00' OR age = '0' THEN 0
                ELSE TRY_CAST(age AS FLOAT)
            END AS age_num,
            unitdischargeoffset,
            CASE WHEN hospitalDischargeStatus = 'Expired' THEN 1 ELSE 0 END AS label
        FROM patient
    )
    SELECT
        stay_id, subject_id, age_num AS age, unitdischargeoffset / 60.0 AS los_hours, label
    FROM parsed_age
    WHERE age_num >= 18
      AND unitdischargeoffset >= {req_min_offset}
    ORDER BY subject_id, stay_id
    """
    
    df = con.execute(query).df()
    print(f"   -> Cohort size: {len(df)} stays")
    return df

def aggregate_and_assign(
    con: duckdb.DuckDBPyConnection, 
    window_hours: int,
    agg_rule: str
):
    """
    Applies the actual hourly binning and overrides non-invasive BP with invasive BP 
    if both exist in the same hour.
    """
    print("   -> Aggregating events into hourly bins (handling Invasive overrides)...")
    
    # events table: (stay_id, hour_idx, is_invasive, mapped_feature, valuenum)
    con.execute("CREATE TABLE IF NOT EXISTS agg_events (stay_id BIGINT, hour_idx INTEGER, mapped_feature VARCHAR, val FLOAT)")
    con.execute("DELETE FROM agg_events")
    
    if agg_rule == "mean": agg_sql = "AVG(valuenum)"
    elif agg_rule == "median": agg_sql = "MEDIAN(valuenum)"
    else: agg_sql = "LAST(valuenum)"
    
    # Separate invasive and non-invasive events, aggregate each locally, then UNION and LAST.
    # Group by stay, hour, and feature to apply the required rule.
    con.execute(f"""
        INSERT INTO agg_events
        WITH agg_base AS (
            SELECT 
                stay_id, hour_idx, mapped_feature, is_invasive,
                {agg_sql} AS val
            FROM events
            GROUP BY stay_id, hour_idx, mapped_feature, is_invasive
        ),
        ranked AS (
            SELECT 
                stay_id, hour_idx, mapped_feature, val,
                ROW_NUMBER() OVER(PARTITION BY stay_id, hour_idx, mapped_feature ORDER BY is_invasive ASC) as rn
            FROM agg_base
        )
        SELECT stay_id, hour_idx, mapped_feature, val
        FROM ranked 
        -- rn=1 is non-invasive, rn=2 is invasive. If both exist, we want the highest rn to overwrite.
        -- We can just select the MAX rn.
        WHERE rn = (SELECT MAX(rn) FROM ranked r2 WHERE r2.stay_id=ranked.stay_id AND r2.hour_idx=ranked.hour_idx AND r2.mapped_feature=ranked.mapped_feature)
    """)

def process_and_store_events(
    con: duckdb.DuckDBPyConnection,
    eicu_dir: str,
    cohort: pd.DataFrame,
    window_hours: int,
    agg_rule: str
):
    print("[3/5] Processing eICU Events (Extracting structured Vitals & Labs)...")
    
    # Intermediate event storage. Hour binning applied directly here: offset // 60
    con.execute("CREATE TABLE IF NOT EXISTS events (stay_id BIGINT, hour_idx INTEGER, mapped_feature VARCHAR, is_invasive BOOLEAN, valuenum FLOAT)")
    con.execute("DELETE FROM events")
    
    stay_ids_set = set(cohort["stay_id"])
    wanted_stays_str = ",".join(map(str, stay_ids_set))
    CHUNKSIZE = 2_000_000
    
    # --- 1. Vital Periodic ---
    periodic_path = os.path.join(eicu_dir, "vitalPeriodic.csv.gz")
    if os.path.exists(periodic_path):
        print("   -> Processing vitalPeriodic (Invasive BPs & Vitals)...")
        for chunk in pd.read_csv(periodic_path, chunksize=CHUNKSIZE, usecols=["patientunitstayid", "observationoffset", "temperature", "sao2", "heartrate", "respiration", "systemicsystolic", "systemicdiastolic", "systemicmean"]):
            chunk = chunk[chunk["patientunitstayid"].isin(stay_ids_set)]
            if chunk.empty: continue
            
            chunk["hour_idx"] = (chunk["observationoffset"] // 60).astype(int)
            chunk = chunk[(chunk["hour_idx"] >= 0) & (chunk["hour_idx"] < window_hours)]
            if chunk.empty: continue
            
            # Melt the distinct vital columns into a long format
            melted = chunk.melt(id_vars=["patientunitstayid", "hour_idx"], value_vars=EICU_PERIODIC_MAP.keys(), var_name="vital_name", value_name="valuenum")
            melted = melted.dropna(subset=["valuenum"])
            if melted.empty: continue
            
            melted["mapped_feature"] = melted["vital_name"].map(lambda x: EICU_PERIODIC_MAP[x][0])
            melted["is_invasive"] = melted["vital_name"].map(lambda x: EICU_PERIODIC_MAP[x][1])
            
            con.from_df(melted[["patientunitstayid", "hour_idx", "mapped_feature", "is_invasive", "valuenum"]].rename(columns={"patientunitstayid": "stay_id"})).insert_into("events")

    # --- 2. Vital Aperiodic ---
    aperiodic_path = os.path.join(eicu_dir, "vitalAperiodic.csv.gz")
    if os.path.exists(aperiodic_path):
        print("   -> Processing vitalAperiodic (Non-Invasive BPs)...")
        cols = ["patientunitstayid", "observationoffset"] + list(EICU_APERIODIC_MAP.keys())
        for chunk in pd.read_csv(aperiodic_path, chunksize=CHUNKSIZE, usecols=lambda c: c in cols):
            chunk = chunk[chunk["patientunitstayid"].isin(stay_ids_set)]
            if chunk.empty: continue
            
            chunk["hour_idx"] = (chunk["observationoffset"] // 60).astype(int)
            chunk = chunk[(chunk["hour_idx"] >= 0) & (chunk["hour_idx"] < window_hours)]
            if chunk.empty: continue
            
            # Melt
            melted = chunk.melt(id_vars=["patientunitstayid", "hour_idx"], value_vars=[c for c in cols if c in EICU_APERIODIC_MAP], var_name="vital_name", value_name="valuenum")
            melted = melted.dropna(subset=["valuenum"])
            if melted.empty: continue
            
            melted["mapped_feature"] = melted["vital_name"].map(lambda x: EICU_APERIODIC_MAP[x][0])
            melted["is_invasive"] = melted["vital_name"].map(lambda x: EICU_APERIODIC_MAP[x][1])
            
            con.from_df(melted[["patientunitstayid", "hour_idx", "mapped_feature", "is_invasive", "valuenum"]].rename(columns={"patientunitstayid": "stay_id"})).insert_into("events")
            
    # --- 3. Labs ---
    lab_path = os.path.join(eicu_dir, "lab.csv.gz")
    if os.path.exists(lab_path):
        print("   -> Processing lab (Whitelist Mapping)...")
        for chunk in pd.read_csv(lab_path, chunksize=CHUNKSIZE, usecols=["patientunitstayid", "labresultoffset", "labname", "labresult"]):
            chunk = chunk[chunk["patientunitstayid"].isin(stay_ids_set)]
            if chunk.empty: continue
            
            chunk["hour_idx"] = (chunk["labresultoffset"] // 60).astype(int)
            chunk = chunk[(chunk["hour_idx"] >= 0) & (chunk["hour_idx"] < window_hours)]
            chunk = chunk.dropna(subset=["labname", "labresult"])
            if chunk.empty: continue
            
            # Whitelist match (case converted)
            chunk["labname_lower"] = chunk["labname"].str.lower().str.strip()
            
            # Logic to assign `mapped_feature`
            def get_lab_mapping(lab_str):
                # O(N) over whitelist for each row, but using pandas apply is fine for this size
                for target_feat, required_substrings_list in EICU_LAB_WHITELIST.items():
                    # check negative lists first
                    if any(bad in lab_str for bad in EICU_LAB_BLACKLIST.get(target_feat, [])):
                        continue
                        
                    # check required lists (OR between outer lists, AND inside)
                    matched_any = False
                    for req_list in required_substrings_list:
                        if all(req in lab_str for req in req_list):
                            matched_any = True
                            break
                    if matched_any:
                        return target_feat
                return None
            
            chunk["mapped_feature"] = chunk["labname_lower"].map(get_lab_mapping)
            chunk = chunk.dropna(subset=["mapped_feature"])
            if chunk.empty: continue
            
            chunk["is_invasive"] = False # Not relevant for labs
            
            fio2_mask = chunk["mapped_feature"] == "Fraction inspired oxygen"
            if fio2_mask.any():
                chunk.loc[fio2_mask, "valuenum"] = chunk.loc[fio2_mask, "labresult"].apply(parse_fio2)
                chunk.loc[~fio2_mask, "valuenum"] = pd.to_numeric(chunk.loc[~fio2_mask, "labresult"], errors="coerce")
            else:
                chunk["valuenum"] = pd.to_numeric(chunk["labresult"], errors="coerce")
                
            chunk = chunk.dropna(subset=["valuenum"])
            if chunk.empty: continue
            
            con.from_df(chunk[["patientunitstayid", "hour_idx", "mapped_feature", "is_invasive", "valuenum"]].rename(columns={"patientunitstayid": "stay_id"})).insert_into("events")

    # --- 4. Respiratory Charting ---
    resp_path = os.path.join(eicu_dir, "respiratoryCharting.csv.gz")
    if os.path.exists(resp_path):
        print("   -> Processing respiratoryCharting (FiO2 extraction)...")
        for chunk in pd.read_csv(resp_path, chunksize=CHUNKSIZE, usecols=lambda c: c in ["patientunitstayid", "respchartoffset", "respchartvaluelabel", "respchartvalue"]):
            chunk = chunk[chunk["patientunitstayid"].isin(stay_ids_set)]
            if chunk.empty: continue
            
            chunk["offset_num"] = pd.to_numeric(chunk["respchartoffset"], errors="coerce")
            chunk = chunk.dropna(subset=["offset_num"])
            if chunk.empty: continue
            
            chunk["hour_idx"] = (chunk["offset_num"] // 60).astype(int)
            chunk = chunk[(chunk["hour_idx"] >= 0) & (chunk["hour_idx"] < window_hours)]
            chunk = chunk.dropna(subset=["respchartvaluelabel", "respchartvalue"])
            if chunk.empty: continue
            
            chunk["label_lower"] = chunk["respchartvaluelabel"].astype(str).str.strip().str.lower()
            mask = chunk["label_lower"].isin(["fio2", "fi o2"]) | chunk["label_lower"].str.contains("fio2", na=False) | chunk["label_lower"].str.contains("fraction of inspired oxygen", na=False)
            chunk = chunk[mask]
            if chunk.empty: continue
            
            chunk["valuenum"] = chunk["respchartvalue"].apply(parse_fio2)
            chunk = chunk.dropna(subset=["valuenum"])
            if chunk.empty: continue
            
            chunk["mapped_feature"] = "Fraction inspired oxygen"
            chunk["is_invasive"] = False
            
            con.from_df(chunk[["patientunitstayid", "hour_idx", "mapped_feature", "is_invasive", "valuenum"]].rename(columns={"patientunitstayid": "stay_id"})).insert_into("events")


    # Final Aggregation and Collision Handling
    aggregate_and_assign(con, window_hours, agg_rule)
    
    # Outlier Filter
    print("   -> Applying Clinical Outlier Filters...")
    for feat, (lo, hi) in OUTLIER_RANGES.items():
        con.execute(f"UPDATE agg_events SET val = NULL WHERE mapped_feature = '{feat}' AND (val < {lo} OR val > {hi})")
    con.execute("DELETE FROM agg_events WHERE val IS NULL")
    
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
    subject_ids: List[int],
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
        subject_id=np.array(subject_ids, dtype=np.int64), 
        feature_names=np.array(feature_names, dtype=str)
    )
    print(f"     Saved {path} ({len(Xs)} samples)")

def build_eicu_shards(args, paths: PathsConfig, data: DataConfig):
    con = duckdb.connect(database=":memory:")
    
    eicu_dir = os.path.join(paths.project_root, "physionet.org", "files", "eicu-crd", "2.0")
    if not os.path.exists(eicu_dir):
        raise FileNotFoundError(f"Missing eICU directory: {eicu_dir}")
        
    cohort = build_cohort(con, float(args.req_min_los_hours), eicu_dir)

    # 2) Splits
    make_subject_splits, save_splits, load_splits = _try_import_splits()
    splits_path = args.splits_path.strip() if args.splits_path else _default_splits_path(paths, data.task_name)

    if os.path.exists(splits_path) and not args.force_resplit:
        splits_subj = load_splits(splits_path)
        print(f"[2/5] Loaded splits from {splits_path}")
    else:
        print("[2/5] Creating new patient-level splits...")
        all_subjects = sorted(map(int, cohort["subject_id"].unique().tolist()))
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
        "train": set(cohort[cohort["subject_id"].isin(splits_subj["train"])]["stay_id"].tolist()),
        "val": set(cohort[cohort["subject_id"].isin(splits_subj["val"])]["stay_id"].tolist()),
        "test": set(cohort[cohort["subject_id"].isin(splits_subj["test"])]["stay_id"].tolist()),
    }
    
    # 3) Process events
    process_and_store_events(
        con=con,
        eicu_dir=eicu_dir,
        cohort=cohort,
        window_hours=int(args.window_hours),
        agg_rule=str(args.agg_rule).lower(),
    )
    
    # 4) Shard
    W = int(args.window_hours)
    F = len(FEATURES_17)
    
    feature_to_idx = {name: i for i, name in enumerate(FEATURES_17)}
    cohort_idx = cohort.set_index("stay_id")
    
    print(f"[4/5] Sharding with W={W}, F={F}...")
    
    for split_name, stay_ids in splits.items():
        if not stay_ids: continue
        print(f"   -> Generating {split_name} shards ({len(stay_ids)} stays)...")
        
        stay_list = sorted(map(int, stay_ids)) 
        BATCH = int(args.stay_batch_size)
        shard_idx = 0
        
        X_list, M_list, DT_list, y_list, sid_list, sub_list = [], [], [], [], [], []
        
        for i in tqdm(range(0, len(stay_list), BATCH)):
            batch_stays = stay_list[i : i + BATCH]
            placeholders = ",".join([str(s) for s in batch_stays])
            
            df_events = con.execute(f"SELECT stay_id, hour_idx, mapped_feature, val FROM agg_events WHERE stay_id IN ({placeholders})").df()
            grp = df_events.groupby("stay_id") if not df_events.empty else None
            
            for stay_id in batch_stays:
                row = cohort_idx.loc[stay_id]
                label = float(row["label"])
                subj_id = int(row["subject_id"])
                
                X = np.full((W, F), np.nan, dtype=np.float32)
                M = np.zeros((W, F), dtype=np.float32)
                
                if grp is not None and stay_id in grp.groups:
                    g = grp.get_group(stay_id)
                    for r in g.itertuples(index=False):
                        h = int(r.hour_idx)
                        f_idx = feature_to_idx.get(r.mapped_feature)
                        v = float(r.val)
                        if 0 <= h < W and f_idx is not None:
                            X[h, f_idx] = v
                            # Important: mask tracks ORIGINAL observations, identical strictly to MIMIC.
                            M[h, f_idx] = 1.0
                            
                X_ffill, DT = _ffill_and_dt(X, M, float(args.dt_cap), init_dt=str(args.dt_init))
                X_list.append(X_ffill)
                M_list.append(M)
                DT_list.append(DT.astype(np.float32))
                y_list.append(label)
                sid_list.append(int(stay_id))
                sub_list.append(int(subj_id))
                
                if len(X_list) >= int(args.shard_size):
                    _save_shard(paths, data.task_name, split_name, shard_idx, X_list, M_list, DT_list, y_list, sid_list, sub_list, FEATURES_17)
                    shard_idx += 1
                    X_list, M_list, DT_list, y_list, sid_list, sub_list = [], [], [], [], [], []
                    
            del df_events
            gc.collect()

        if X_list:
            _save_shard(paths, data.task_name, split_name, shard_idx, X_list, M_list, DT_list, y_list, sid_list, sub_list, FEATURES_17)
            
    # 5) Stats
    print("[5/5] Done. Computing Stats (Train Split Only)...")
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
    parser.add_argument("--task_name", type=str, default="eicu_mortality_W48")
    parser.add_argument("--window_hours", type=int, default=48)
    parser.add_argument("--req_min_los_hours", type=float, default=48.0)
    parser.add_argument("--dt_cap", type=float, default=48.0)
    parser.add_argument("--dt_init", type=str, default="cap", choices=["cap", "zero"])
    parser.add_argument("--agg_rule", type=str, default="mean", choices=["last", "mean", "median"])
    parser.add_argument("--shard_size", type=int, default=2048)
    parser.add_argument("--stay_batch_size", type=int, default=1024)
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

    build_eicu_shards(args, paths, data)
