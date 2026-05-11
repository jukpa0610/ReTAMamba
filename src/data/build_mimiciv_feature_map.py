#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
src/data/build_mimiciv_feature_map.py

Generate artifacts/<task>/feature_map.json for Harutyunyan-17 (MIMIC-IV).

What this does:
- Uses the canonical 17 feature names (must match src/data/preprocessing_constants.py: FEATURES_17)
- Uses published MIMIC-IV itemid lists (commonly used in benchmark adaptations)
- Reads unit/label info from dataset/icu/d_items.csv and dataset/hosp/d_labitems.csv when available
- Assigns per-itemid transforms using BOTH unitname and label text (robust to NaN unitname):
    - Temperature: F -> C
    - Weight: lb -> kg (also detects "lbs" in label even if unit is NaN)
    - Height: inch -> cm
    - FiO2: percent -> fraction (forced for FiO2 itemids; runtime also safe)
- Writes:
    artifacts/<task>/feature_map.json
  Optionally writes:
    artifacts/<task>/feature_map_debug.json

Notes:
- "Glasgow Coma Scale total" often has no direct itemid in MIMIC-IV; left empty here.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional

import pandas as pd

# Make project root importable when this file is executed directly.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config.configs import PathsConfig
from src.data.preprocessing_constants import FEATURES_17


# ----------------------
# Published itemid sets (MIMIC-IV)
# ----------------------
FEATURE_TO_ITEMIDS: Dict[str, List[int]] = {
    "Capillary refill rate": [223951, 224308],
    "Diastolic blood pressure": [220051, 220180, 224643, 225310, 227242],
    "Fraction inspired oxygen": [223835],
    "Glasgow Coma Scale eye opening": [220739],
    "Glasgow Coma Scale motor response": [223901],
    "Glasgow Coma Scale total": [],
    "Glasgow Coma Scale verbal response": [223900],
    "Glucose": [220621, 225664, 226537, 228388],
    "Heart Rate": [220045],
    "Height": [226707, 226730],
    "Mean blood pressure": [220052, 220181],
    "Oxygen saturation": [220227, 220277],
    "Respiratory rate": [220210, 223851, 224689, 224690],
    "Systolic blood pressure": [220050, 220179, 224167, 225309, 227243],
    "Temperature": [223761, 223762, 224027],
    "Weight": [224639, 226512, 226531],
    "pH": [220274, 220734, 223830, 228243],
}


def _safe_str(x) -> str:
    if x is None:
        return ""
    s = str(x)
    return "" if s.lower() == "nan" else s


def _read_units(paths: PathsConfig) -> Dict[int, Dict[str, str]]:
    """
    Return: itemid -> {"label":..., "unit":..., "source":...}
    Reads:
      - dataset/icu/d_items.csv
      - dataset/hosp/d_labitems.csv
    """
    out: Dict[int, Dict[str, str]] = {}

    d_items_path = os.path.join(paths.raw_icu_dir(), "d_items.csv")
    if os.path.exists(d_items_path):
        df = pd.read_csv(d_items_path)
        col_item = "itemid"
        col_label = "label" if "label" in df.columns else None
        col_unit = "unitname" if "unitname" in df.columns else None

        for _, r in df.iterrows():
            try:
                itemid = int(r[col_item])
            except Exception:
                continue
            label = _safe_str(r[col_label]) if col_label else ""
            unit = _safe_str(r[col_unit]) if col_unit else ""
            out[itemid] = {"label": label, "unit": unit, "source": "icu.d_items"}

    d_labitems_path = os.path.join(paths.raw_hosp_dir(), "d_labitems.csv")
    if os.path.exists(d_labitems_path):
        df = pd.read_csv(d_labitems_path)
        col_item = "itemid"
        col_label = "label" if "label" in df.columns else None
        col_unit = "unitname" if "unitname" in df.columns else None

        for _, r in df.iterrows():
            try:
                itemid = int(r[col_item])
            except Exception:
                continue
            label = _safe_str(r[col_label]) if col_label else ""
            unit = _safe_str(r[col_unit]) if col_unit else ""
            if itemid not in out:
                out[itemid] = {"label": label, "unit": unit, "source": "hosp.d_labitems"}

    return out


def _infer_transform(feature_name: str, unit: str, label: str) -> Optional[str]:
    """
    Infer transform based on feature name + unit string + label text.
    Returns transform name used by build_mimiciv_shards.py:
      f_to_c, inch_to_cm, lb_to_kg, fio2_pct_to_frac (or None)
    """
    u = _safe_str(unit).strip().lower()
    lab = _safe_str(label).strip().lower()

    if feature_name == "Fraction inspired oxygen":
        if "%" in u or "percent" in u or "%" in lab or "percent" in lab:
            return "fio2_pct_to_frac"
        return None

    if feature_name == "Temperature":
        if u in ("f", "°f") or ("fahrenheit" in u) or ("degf" in u) or ("°f" in u):
            return "f_to_c"
        if ("fahrenheit" in lab) or ("degf" in lab) or ("°f" in lab):
            return "f_to_c"
        return None

    if feature_name == "Height":
        if u in ("in", "inch", "inches") or ("inch" in u):
            return "inch_to_cm"
        if ("inch" in lab) or ("inches" in lab):
            return "inch_to_cm"
        return None

    if feature_name == "Weight":
        if u in ("lb", "lbs") or ("pound" in u) or ("lb" in u) or ("lbs" in u):
            return "lb_to_kg"
        if ("lb" in lab) or ("lbs" in lab) or ("pound" in lab):
            return "lb_to_kg"
        return None

    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project_root", type=str, default=".")
    ap.add_argument("--task", type=str, required=True)
    ap.add_argument("--dump_debug", action="store_true")
    args = ap.parse_args()

    paths = PathsConfig(project_root=args.project_root)
    task = args.task

    out_dir = paths.artifacts_task_dir(task)
    os.makedirs(out_dir, exist_ok=True)

    unit_info = _read_units(paths)

    feature_names = list(FEATURES_17)
    itemid_to_fid: Dict[int, int] = {}
    itemid_to_transform: Dict[int, str] = {}

    missing = [f for f in feature_names if f not in FEATURE_TO_ITEMIDS]
    if missing:
        raise RuntimeError("FEATURE_TO_ITEMIDS missing: " + ", ".join(missing))

    for fid, feat in enumerate(feature_names):
        for itemid in FEATURE_TO_ITEMIDS.get(feat, []):
            itemid = int(itemid)
            itemid_to_fid[itemid] = int(fid)

            info = unit_info.get(itemid, {})
            unit = info.get("unit", "")
            label = info.get("label", "")

            t = _infer_transform(feat, unit, label)
            if t:
                itemid_to_transform[itemid] = t

    # Force FiO2 conversion to match common benchmark practice (safe at runtime)
    for itemid in FEATURE_TO_ITEMIDS.get("Fraction inspired oxygen", []):
        itemid_to_transform[int(itemid)] = "fio2_pct_to_frac"

    payload = {
        "itemid_to_fid": itemid_to_fid,
        "F": len(feature_names),
        "fids": list(range(len(feature_names))),
        "feature_names": feature_names,
        "itemid_to_transform": itemid_to_transform,
    }

    out_path = os.path.join(out_dir, "feature_map.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"Wrote: {out_path}")
    print(f"Mapped itemids: {len(itemid_to_fid)}")
    print(f"Transforms set: {len(itemid_to_transform)}")

    if args.dump_debug:
        debug = {
            "task": task,
            "feature_names": feature_names,
            "feature_to_itemids": FEATURE_TO_ITEMIDS,
            "itemid_details_used": {
                str(k): unit_info.get(k, {"label": "", "unit": "", "source": ""})
                for k in sorted(itemid_to_fid.keys())
            },
            "itemid_to_transform": {str(k): v for k, v in itemid_to_transform.items()},
        }
        dbg_path = os.path.join(out_dir, "feature_map_debug.json")
        with open(dbg_path, "w", encoding="utf-8") as f:
            json.dump(debug, f, indent=2, ensure_ascii=False)
        print(f"Wrote debug: {dbg_path}")


if __name__ == "__main__":
    main()
