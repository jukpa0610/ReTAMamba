
from typing import Dict, Tuple

# ============
# Harutyunyan 17 Features (Legacy Source Truth)
# ============
# These must match exactly what is in src/data/build_mimiciv_feature_map.py
FEATURES_17 = [
    "Capillary refill rate",
    "Diastolic blood pressure",
    "Fraction inspired oxygen",
    "Glasgow Coma Scale eye opening",
    "Glasgow Coma Scale motor response",
    "Glasgow Coma Scale total",
    "Glasgow Coma Scale verbal response",
    "Glucose",
    "Heart Rate",
    "Height",
    "Mean blood pressure",
    "Oxygen saturation",
    "Respiratory rate",
    "Systolic blood pressure",
    "Temperature",
    "Weight",
    "pH",
]

# ============
# Outlier Ranges (Clinically Valid)
# ============
# Mapping: Harutyunyan Feature Name -> Range (Low, High)
# Based on ICUProject logic but adapted for these specific names.
OUTLIER_RANGES: Dict[str, Tuple[float, float]] = {
    # Vitals
    "Heart Rate": (0, 300),
    "Systolic blood pressure": (0, 375),
    "Diastolic blood pressure": (0, 375),
    "Mean blood pressure": (0, 375), # Broadened slightly for safety or keep strict? ICUProject said 0-250 for DBP/MAP, 0-350 SBP.
    "Respiratory rate": (0, 100),
    "Temperature": (25, 45),  # Celsius; MIMIC-IV feature map converts F to C.
    "Oxygen saturation": (0, 100),
    "Fraction inspired oxygen": (0, 1.0),  # MIMIC-IV feature map converts percent to fraction.
    
    # GCS
    "Glasgow Coma Scale eye opening": (1, 4),
    "Glasgow Coma Scale motor response": (1, 6),
    "Glasgow Coma Scale verbal response": (1, 5),
    "Glasgow Coma Scale total": (3, 15),
    
    # Labs
    "Glucose": (0, 2000), # ICUProject: 0-1500. Harutyunyan often wider. kept safe.
    "pH": (6.5, 8.0),
    
    # Others
    "Weight": (0, 500), # kg
    "Height": (0, 300), # cm
    "Capillary refill rate": (0, 10), # obscure, usually 0-1 or seconds? assume < 10s if numeric
}

# Note: "Fraction inspired oxygen" in build_mimiciv_feature_map.py
# Spec: transform="fio2_pct_to_frac".
# So values will be 0.21 etc. Range (0, 1.0) is correct.
