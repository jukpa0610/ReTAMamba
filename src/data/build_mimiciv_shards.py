#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
src/data/build_mimiciv_shards.py

Build ICU cohort, extract events (chartevents/labevents/outputevents),
aggregate into hourly bins, apply cleaning/outlier filters, then shard into NPZ.

Key fixes:
- Apply --agg_rule in aggregation (mean/median/last)
- Deterministic cohort ordering + deterministic split (save/load splits.json)
- Remove hard-coded hour_idx limit; use window_hours (W)
- Deterministic shard order (sorted stay_ids)
- _ffill_and_dt init_dt protocol selectable (cap/zero)
- Optional: synthesize "Glasgow Coma Scale total" from components when missing
- Stats computation supports stats_mode (observed/filled/observed_or_filled), with robust fallback
"""

from __future__ import annotations

import os
import gc
import json
import argparse
import random
from typing import Dict, List, Tuple, Optional

import duckdb
import numpy as np
import pandas as pd

from src.config.configs import PathsConfig, DataConfig
from src.data.preprocessing_constants import OUTLIER_RANGES, FEATURES_17


# ----------------------
# Optional imports (robust to project state)
# ----------------------
def _try_import_splits():
    try:
        from src.data.splits import make_subject_splits, save_splits, load_splits
        return make_subject_splits, save_splits, load_splits
    except Exception:
        return None, None, None

def _try_import_stats():
    # Prefer your “new” API if present, else fallback to old masked-only stats.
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


# ======================
# Helpers
# ======================
def _connect_duckdb(read_only: bool = False) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(database=":memory:", read_only=read_only)

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def apply_transform_np(vals: np.ndarray, method: str) -> np.ndarray:
    if method == "identity":
        return vals
    if method == "f_to_c":
        return (vals - 32.0) * 5.0 / 9.0
    if method == "inch_to_cm":
        return vals * 2.54
    if method == "lb_to_kg":
        return vals * 0.453592
    if method == "fio2_pct_to_frac":
        return np.where(vals > 1.0, vals / 100.0, vals)
    return vals

def apply_outlier_filters(df: pd.DataFrame, feature_col: str = "var", value_col: str = "valuenum") -> pd.DataFrame:
    if df.empty:
        return df

    present_vars = df[feature_col].unique()
    for v in present_vars:
        if v in OUTLIER_RANGES:
            lo, hi = OUTLIER_RANGES[v]
            mask = (df[feature_col] == v)
            vals = df.loc[mask, value_col]
            outliers = (vals < lo) | (vals > hi)
            if outliers.any():
                df.loc[mask & outliers, value_col] = np.nan
    return df

def _ffill_and_dt(
    X: np.ndarray,
    M: np.ndarray,
    dt_cap: float,
    init_dt: str = "cap",  # {"cap","zero"}
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Forward-fill and compute DT (time since last observation) per feature.

    init_dt:
      - "cap": time_since_last starts at dt_cap (strongly indicates never-observed)
      - "zero": time_since_last starts at 0 (more neutral)
    """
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

def _aggregate_grouped_series(g: pd.core.groupby.generic.SeriesGroupBy, agg_rule: str) -> pd.Series:
    agg_rule = str(agg_rule).lower()
    if agg_rule == "mean":
        return g.mean()
    if agg_rule == "median":
        return g.median()
    return g.last()

def _default_splits_path(paths: PathsConfig, task_name: str) -> str:
    return os.path.join(paths.artifacts_task_dir(task_name), "splits.json")

def load_feature_map(paths: PathsConfig, task_name: str) -> Tuple[Dict[int, int], Dict[int, str], List[str]]:
    map_path = os.path.join(paths.artifacts_task_dir(task_name), "feature_map.json")
    if not os.path.exists(map_path):
        raise FileNotFoundError(
            f"feature_map.json not found at {map_path}. "
            "Run python -m src.data.build_mimiciv_feature_map first."
        )

    with open(map_path, "r", encoding="utf-8") as f:
        m = json.load(f)

    itemid_to_fid = {int(k): int(v) for k, v in m["itemid_to_fid"].items()}
    itemid_to_transform = {int(k): str(v) for k, v in m["itemid_to_transform"].items()}
    feature_names = list(m["feature_names"])
    return itemid_to_fid, itemid_to_transform, feature_names

def _apply_transforms_inplace(df: pd.DataFrame, itemid_to_transform: Dict[int, str], value_col: str = "valuenum") -> pd.DataFrame:
    if df.empty:
        return df

    df["transform"] = df["itemid"].map(itemid_to_transform).fillna("identity")
    for trans_name in df["transform"].unique():
        if trans_name == "identity":
            continue
        mask = (df["transform"] == trans_name)
        vals = df.loc[mask, value_col].to_numpy(dtype=np.float64, copy=False)
        df.loc[mask, value_col] = apply_transform_np(vals, trans_name)
    return df

def _maybe_synthesize_gcs_total(X: np.ndarray, M: np.ndarray, feature_names: List[str]) -> None:
    """
    If 'Glasgow Coma Scale total' is missing as a direct itemid (common in MIMIC-IV),
    synthesize it as (eye + verbal + motor) when all three are observed at the same hour.

    This modifies X and M in-place.
    """
    try:
        fid_total = feature_names.index("Glasgow Coma Scale total")
        fid_eye = feature_names.index("Glasgow Coma Scale eye opening")
        fid_verbal = feature_names.index("Glasgow Coma Scale verbal response")
        fid_motor = feature_names.index("Glasgow Coma Scale motor response")
    except ValueError:
        return

    # Only fill if total is missing but components present
    comp_mask = (M[:, fid_eye] == 1.0) & (M[:, fid_verbal] == 1.0) & (M[:, fid_motor] == 1.0)
    need_mask = comp_mask & (M[:, fid_total] == 0.0)

    if np.any(need_mask):
        X[need_mask, fid_total] = (
            X[need_mask, fid_eye] + X[need_mask, fid_verbal] + X[need_mask, fid_motor]
        ).astype(np.float32)
        M[need_mask, fid_total] = 1.0


# ======================
# Cohort
# ======================
def build_cohort(con: duckdb.DuckDBPyConnection, paths: PathsConfig, data: DataConfig, req_min_los: float) -> pd.DataFrame:
    print(f"[1/5] Building Cohort with Strict Filtering (LOS >= {req_min_los:.0f}h)...")

    icu_dir = paths.raw_icu_dir()
    hosp_dir = paths.raw_hosp_dir()

    con.execute(
        f"CREATE OR REPLACE VIEW icustays AS SELECT * FROM read_csv_auto('{os.path.join(icu_dir, 'icustays.csv')}')"
    )
    con.execute(
        f"CREATE OR REPLACE VIEW admissions AS SELECT * FROM read_csv_auto('{os.path.join(hosp_dir, 'admissions.csv')}')"
    )
    con.execute(
        f"CREATE OR REPLACE VIEW patients AS SELECT * FROM read_csv_auto('{os.path.join(hosp_dir, 'patients.csv')}')"
    )

    if data.first_icu_stay_only:
        query = f"""
        WITH base AS (
            SELECT
                i.stay_id, i.hadm_id, i.subject_id,
                i.intime::TIMESTAMP AS intime,
                i.outtime::TIMESTAMP AS outtime,
                a.deathtime::TIMESTAMP AS deathtime,
                p.anchor_age + (date_part('year', i.intime) - p.anchor_year) AS age,
                p.gender,
                (date_diff('second', i.intime, i.outtime) / 3600.0) AS los_hours
            FROM icustays i
            JOIN admissions a ON i.hadm_id = a.hadm_id
            JOIN patients p ON i.subject_id = p.subject_id
        ),
        ranked AS (
            SELECT *,
                   ROW_NUMBER() OVER (PARTITION BY subject_id ORDER BY intime) AS rn
            FROM base
            WHERE age >= {data.adult_age_min}
        )
        SELECT
            stay_id, hadm_id, subject_id, intime, outtime, deathtime, age, gender, los_hours,
            CASE WHEN deathtime IS NOT NULL THEN 1 ELSE 0 END AS label
        FROM ranked
        WHERE rn = 1
          AND los_hours >= {req_min_los}
        ORDER BY subject_id, intime
        """
    else:
        query = f"""
        WITH base AS (
            SELECT
                i.stay_id, i.hadm_id, i.subject_id,
                i.intime::TIMESTAMP AS intime,
                i.outtime::TIMESTAMP AS outtime,
                a.deathtime::TIMESTAMP AS deathtime,
                p.anchor_age + (date_part('year', i.intime) - p.anchor_year) AS age,
                p.gender,
                (date_diff('second', i.intime, i.outtime) / 3600.0) AS los_hours
            FROM icustays i
            JOIN admissions a ON i.hadm_id = a.hadm_id
            JOIN patients p ON i.subject_id = p.subject_id
        )
        SELECT
            stay_id, hadm_id, subject_id, intime, outtime, deathtime, age, gender, los_hours,
            CASE WHEN deathtime IS NOT NULL THEN 1 ELSE 0 END AS label
        FROM base
        WHERE age >= {data.adult_age_min}
          AND los_hours >= {req_min_los}
        ORDER BY subject_id, intime
        """

    df = con.execute(query).df()
    print(f"   -> Cohort size: {len(df)} stays (Min LOS {req_min_los:.0f}h)")
    return df


# ======================
# Events
# ======================
def process_and_store_events(
    con: duckdb.DuckDBPyConnection,
    paths: PathsConfig,
    cohort: pd.DataFrame,
    maps: Tuple[Dict[int, int], Dict[int, str], List[str]],
    window_hours: int,
    agg_rule: str,
):
    print("[3/5] Processing Events (Filter -> Clean -> Aggregate)...")

    itemid_to_fid, itemid_to_transform, feature_names = maps
    fid_to_name = {i: name for i, name in enumerate(feature_names)}
    wanted_itemids = set(itemid_to_fid.keys())

    con.execute("CREATE TABLE IF NOT EXISTS events (stay_id BIGINT, hour_idx INTEGER, fid INTEGER, val FLOAT)")
    con.execute("DELETE FROM events")

    stay_intime = cohort.set_index("stay_id")["intime"].to_dict()
    stay_ids_set = set(stay_intime.keys())

    # Pre-extract for labevents merge
    df_times_lab = cohort[["hadm_id", "stay_id", "intime"]].drop_duplicates()
    wanted_hadms = set(df_times_lab["hadm_id"].unique())

    CHUNKSIZE = 2_000_000

    # ----------------
    # 1) Chartevents
    # ----------------
    print("   -> Processing Chartevents...")
    chart_path = os.path.join(paths.raw_icu_dir(), "chartevents.csv")
    for chunk in pd.read_csv(
        chart_path,
        chunksize=CHUNKSIZE,
        usecols=["stay_id", "charttime", "itemid", "valuenum"],
        parse_dates=["charttime"],
    ):
        chunk = chunk[chunk["stay_id"].isin(stay_ids_set)]
        chunk = chunk[chunk["itemid"].isin(wanted_itemids)]
        if chunk.empty:
            continue

        chunk_stays = chunk["stay_id"].unique()
        df_times = pd.DataFrame({"stay_id": chunk_stays, "intime": [stay_intime[s] for s in chunk_stays]})
        chunk = chunk.merge(df_times, on="stay_id", how="inner")

        chunk["hour_idx"] = ((chunk["charttime"] - chunk["intime"]).dt.total_seconds() / 3600.0).astype(int)
        chunk = chunk[(chunk["hour_idx"] >= 0) & (chunk["hour_idx"] < window_hours)]
        if chunk.empty:
            continue

        chunk = _apply_transforms_inplace(chunk, itemid_to_transform, value_col="valuenum")

        chunk["fid"] = chunk["itemid"].map(itemid_to_fid)
        chunk["var"] = chunk["fid"].map(fid_to_name)

        chunk = apply_outlier_filters(chunk, feature_col="var", value_col="valuenum")
        chunk = chunk.dropna(subset=["valuenum"])
        if chunk.empty:
            continue

        # ensure last() is meaningful
        chunk = chunk.sort_values("charttime")

        g = chunk.groupby(["stay_id", "hour_idx", "fid"])["valuenum"]
        agg = _aggregate_grouped_series(g, agg_rule).reset_index()
        con.from_df(agg.rename(columns={"valuenum": "val"})).insert_into("events")

    # ----------------
    # 2) Labevents
    # ----------------
    print("   -> Processing Labevents...")
    lab_path = os.path.join(paths.raw_hosp_dir(), "labevents.csv")
    for chunk in pd.read_csv(
        lab_path,
        chunksize=CHUNKSIZE,
        usecols=["hadm_id", "charttime", "itemid", "valuenum"],
        parse_dates=["charttime"],
    ):
        chunk = chunk[chunk["hadm_id"].isin(wanted_hadms)]
        chunk = chunk[chunk["itemid"].isin(wanted_itemids)]
        if chunk.empty:
            continue

        # merge with all stay_intervals for these hadm_ids
        chunk = chunk.merge(df_times_lab, on="hadm_id", how="inner")

        chunk["hour_idx"] = ((chunk["charttime"] - chunk["intime"]).dt.total_seconds() / 3600.0).astype(int)
        chunk = chunk[(chunk["hour_idx"] >= 0) & (chunk["hour_idx"] < window_hours)]
        if chunk.empty:
            continue

        chunk = _apply_transforms_inplace(chunk, itemid_to_transform, value_col="valuenum")
        chunk["fid"] = chunk["itemid"].map(itemid_to_fid)
        chunk["var"] = chunk["fid"].map(fid_to_name)

        chunk = apply_outlier_filters(chunk, feature_col="var", value_col="valuenum")
        chunk = chunk.dropna(subset=["valuenum"])
        if chunk.empty:
            continue

        chunk = chunk.sort_values("charttime")

        g = chunk.groupby(["stay_id", "hour_idx", "fid"])["valuenum"]
        agg = _aggregate_grouped_series(g, agg_rule).reset_index()
        con.from_df(agg.rename(columns={"valuenum": "val"})).insert_into("events")

    # ----------------
    # 3) Outputevents (optional)
    # ----------------
    out_path = os.path.join(paths.raw_icu_dir(), "outputevents.csv")
    if os.path.exists(out_path):
        print("   -> Processing Outputevents...")
        for chunk in pd.read_csv(
            out_path,
            chunksize=CHUNKSIZE,
            usecols=["stay_id", "charttime", "itemid", "value"],
            parse_dates=["charttime"],
        ):
            chunk = chunk[chunk["stay_id"].isin(stay_ids_set)]
            chunk = chunk[chunk["itemid"].isin(wanted_itemids)]
            if chunk.empty:
                continue

            chunk_stays = chunk["stay_id"].unique()
            df_times = pd.DataFrame({"stay_id": chunk_stays, "intime": [stay_intime[s] for s in chunk_stays]})
            chunk = chunk.merge(df_times, on="stay_id", how="inner")

            chunk["hour_idx"] = ((chunk["charttime"] - chunk["intime"]).dt.total_seconds() / 3600.0).astype(int)
            chunk = chunk[(chunk["hour_idx"] >= 0) & (chunk["hour_idx"] < window_hours)]
            if chunk.empty:
                continue

            chunk["valuenum"] = chunk["value"]
            chunk = _apply_transforms_inplace(chunk, itemid_to_transform, value_col="valuenum")

            chunk["fid"] = chunk["itemid"].map(itemid_to_fid)
            chunk["var"] = chunk["fid"].map(fid_to_name)

            chunk = apply_outlier_filters(chunk, feature_col="var", value_col="valuenum")
            chunk = chunk.dropna(subset=["valuenum"])
            if chunk.empty:
                continue

            chunk = chunk.sort_values("charttime")

            # Urine output: sum is common
            is_uo = chunk["var"].str.contains("Urine", case=False, na=False)
            if is_uo.any():
                uo_chunk = chunk[is_uo]
                g_uo = uo_chunk.groupby(["stay_id", "hour_idx", "fid"])["valuenum"]
                agg_uo = g_uo.sum().reset_index()
                con.from_df(agg_uo.rename(columns={"valuenum": "val"})).insert_into("events")

                chunk = chunk[~is_uo]
                if chunk.empty:
                    continue

            g = chunk.groupby(["stay_id", "hour_idx", "fid"])["valuenum"]
            agg = _aggregate_grouped_series(g, agg_rule).reset_index()
            con.from_df(agg.rename(columns={"valuenum": "val"})).insert_into("events")


# ======================
# Sharding
# ======================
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
    )
    print(f"     Saved {path} ({len(Xs)} samples)")


def build_mimiciv_shards(args, paths: PathsConfig, data: DataConfig):
    con = _connect_duckdb()

    # 1) Cohort
    cohort = build_cohort(con, paths, data, req_min_los=float(args.req_min_los_hours))

    # 2) Splits
    make_subject_splits, save_splits, load_splits = _try_import_splits()
    if make_subject_splits is None:
        raise RuntimeError("src.data.splits is not importable. Check your PYTHONPATH or project structure.")

    splits_path = args.splits_path.strip() if args.splits_path else ""
    if not splits_path:
        splits_path = _default_splits_path(paths, data.task_name)

    if os.path.exists(splits_path) and not args.force_resplit:
        splits_subj = load_splits(splits_path)
        train_subj = set(splits_subj["train"])
        val_subj = set(splits_subj["val"])
        test_subj = set(splits_subj["test"])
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
        save_splits(splits_subj, splits_path)
        print(f"       Saved splits to {splits_path}")

        train_subj = set(splits_subj["train"])
        val_subj = set(splits_subj["val"])
        test_subj = set(splits_subj["test"])

    # Map back to stays
    splits = {
        "train": set(cohort[cohort["subject_id"].isin(train_subj)]["stay_id"].tolist()),
        "val": set(cohort[cohort["subject_id"].isin(val_subj)]["stay_id"].tolist()),
        "test": set(cohort[cohort["subject_id"].isin(test_subj)]["stay_id"].tolist()),
    }

    for sn in ["train", "val", "test"]:
        ys = cohort[cohort["stay_id"].isin(splits[sn])]["label"].values
        if len(ys) > 0:
            pos = float(np.sum(ys))
            print(f"       Split {sn}: stays={len(ys)} | Pos={int(pos)} Neg={int(len(ys)-pos)} PosRate={pos/len(ys):.4f}")

    # 3) Feature map
    maps = load_feature_map(paths, data.task_name)
    feature_names = maps[2]

    # 4) Process events
    process_and_store_events(
        con=con,
        paths=paths,
        cohort=cohort,
        maps=maps,
        window_hours=int(args.window_hours),
        agg_rule=str(args.agg_rule).lower(),
    )

    # 5) Shard
    W = int(args.window_hours)
    F = len(feature_names)
    print(f"[4/5] Sharding with W={W}, F={F}...")

    cohort_idx = cohort.set_index("stay_id")

    for split_name, stay_ids in splits.items():
        if not stay_ids:
            continue
        print(f"   -> Generating {split_name} shards ({len(stay_ids)} stays)...")

        stay_list = sorted(map(int, stay_ids))  # IMPORTANT: deterministic order
        BATCH = int(args.stay_batch_size)
        shard_idx = 0

        X_list: List[np.ndarray] = []
        M_list: List[np.ndarray] = []
        DT_list: List[np.ndarray] = []
        y_list: List[float] = []
        sid_list: List[int] = []
        sub_list: List[int] = []

        for i in range(0, len(stay_list), BATCH):
            batch_stays = stay_list[i : i + BATCH]
            placeholders = ",".join([str(s) for s in batch_stays])

            df_events = con.execute(
                f"SELECT stay_id, hour_idx, fid, val FROM events WHERE stay_id IN ({placeholders})"
            ).df()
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
                        f = int(r.fid)
                        v = float(r.val)
                        if 0 <= h < W and 0 <= f < F:
                            X[h, f] = v
                            M[h, f] = 1.0

                # NEW: Synthesize GCS total if missing
                if args.synthesize_gcs_total:
                    _maybe_synthesize_gcs_total(X, M, feature_names)

                X_ffill, DT = _ffill_and_dt(X, M, float(args.dt_cap), init_dt=str(args.dt_init))
                X_list.append(X_ffill)
                M_list.append(M)
                DT_list.append(DT.astype(np.float32))
                y_list.append(label)
                sid_list.append(int(stay_id))
                sub_list.append(int(subj_id))

                if len(X_list) >= int(args.shard_size):
                    _save_shard(paths, data.task_name, split_name, shard_idx, X_list, M_list, DT_list, y_list, sid_list, sub_list)
                    shard_idx += 1
                    X_list, M_list, DT_list, y_list, sid_list, sub_list = [], [], [], [], [], []

            del df_events
            gc.collect()

        if X_list:
            _save_shard(paths, data.task_name, split_name, shard_idx, X_list, M_list, DT_list, y_list, sid_list, sub_list)

    # 6) Stats
    print("[5/5] Done. Computing Stats...")
    import glob

    compute_mean_std_from_shards, save_stats = _try_import_stats()
    if compute_mean_std_from_shards is None:
        print("Warning: stats module not importable. Skipping stats computation.")
        return

    stats_path = os.path.join(paths.artifacts_task_dir(data.task_name), "stats_train.npz")
    shard_pattern = os.path.join(paths.artifacts_task_dir(data.task_name), "shards", "train", "*.npz")
    shard_files = sorted(glob.glob(shard_pattern))

    if not shard_files:
        print("Warning: No train shards found for stats computation.")
        return

    # Try “new API” signature first, else fallback to observed-only masked stats
    try:
        stats = compute_mean_std_from_shards(
            shard_paths=shard_files,
            key_x="X",
            key_m="M",
            mode=str(args.stats_mode),
            eps=float(args.stats_eps),
            mask_clip=True,
            verbose=True,
        )
    except TypeError:
        # fallback (old signature): observed-only masked mean/std
        stats = compute_mean_std_from_shards(
            shard_paths=shard_files,
            key_x="X",
            key_m="M",
            eps=float(args.stats_eps),
        )

    save_stats(stats, stats_path)
    print(f"     Saved stats to {stats_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--project_root", type=str, default=".")
    parser.add_argument("--task_name", type=str, default="mimiciv_mortality_W48")

    parser.add_argument("--window_hours", type=int, default=48)
    parser.add_argument("--dt_cap", type=float, default=48.0)
    parser.add_argument("--dt_init", type=str, default="cap", choices=["cap", "zero"])

    parser.add_argument("--agg_rule", type=str, default="mean", choices=["last", "mean", "median"])

    parser.add_argument("--shard_size", type=int, default=2048)
    parser.add_argument("--stay_batch_size", type=int, default=2048)

    # cohort protocol knobs
    parser.add_argument("--req_min_los_hours", type=float, default=48.0)

    # splits protocol knobs
    parser.add_argument("--split_seed", type=int, default=42)
    parser.add_argument("--splits_path", type=str, default="")
    parser.add_argument("--force_resplit", action="store_true")
    parser.add_argument("--train_ratio", type=float, default=0.70)
    parser.add_argument("--val_ratio", type=float, default=0.10)
    parser.add_argument("--test_ratio", type=float, default=0.20)

    # NEW: synthesize GCS total
    parser.add_argument("--synthesize_gcs_total", action="store_true")

    # NEW: stats mode knobs
    parser.add_argument(
        "--stats_mode",
        type=str,
        default="observed",
        choices=["observed", "filled", "observed_or_filled"],
        help="How to compute normalization stats from shards (if supported by stats.py).",
    )
    parser.add_argument("--stats_eps", type=float, default=1e-6)

    args = parser.parse_args()

    paths = PathsConfig(project_root=args.project_root)
    data = DataConfig(task_name=args.task_name)

    # keep data config in sync
    data.shard_size = args.shard_size
    data.window_hours = args.window_hours
    data.dt_cap = args.dt_cap

    random.seed(args.split_seed)
    np.random.seed(args.split_seed)

    build_mimiciv_shards(args, paths, data)
