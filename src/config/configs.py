# -*- coding: utf-8 -*-
from __future__ import annotations

import os
from dataclasses import dataclass, asdict
from typing import Optional, Literal, Dict, Any

AggRule = Literal["mean", "last"]
PhiType = Literal["identity", "log1p", "sqrt", "exp"]

PoolingType = Literal["last", "mean", "attn"]
PosEmbType = Literal["learned", "sinusoidal", "none"]

TokenizerType = Literal["vector", "vartok"]
ConditioningMode = Literal["full", "gate_only", "film_only"]
RelSummaryMode = Literal["full", "obs_only", "miss_only", "none"]


@dataclass
class PathsConfig:
    project_root: str = "."
    raw_dataset_dir: str = "dataset"
    artifacts_dir: str = "artifacts"
    run_dir: str = "outputs/runs"

    def raw_icu_dir(self) -> str:
        return os.path.join(self.project_root, self.raw_dataset_dir, "icu")

    def raw_hosp_dir(self) -> str:
        return os.path.join(self.project_root, self.raw_dataset_dir, "hosp")

    def artifacts_task_dir(self, task_name: str) -> str:
        return os.path.join(self.project_root, self.artifacts_dir, task_name)

    def ensure_dirs(self, task_name: str) -> None:
        os.makedirs(self.artifacts_task_dir(task_name), exist_ok=True)
        os.makedirs(os.path.join(self.project_root, self.run_dir), exist_ok=True)


@dataclass
class DataConfig:
    task_name: str = "mimiciv_mortality_W48"
    window_hours: int = 48
    dt_cap: Optional[float] = 24.0
    agg_rule: AggRule = "mean"
    shard_size: int = 2048
    stay_batch_size: int = 2048
    split_seed: int = 42
    train_ratio: float = 0.70
    val_ratio: float = 0.10
    test_ratio: float = 0.20
    adult_age_min: int = 18
    first_icu_stay_only: bool = True
    feature_set_name: str = "harutyunyan_17"
    normalize: bool = True
    clip_value: float = 0.0
    phi_type: PhiType = "identity"


@dataclass
class TrainConfig:
    device: str = "cuda"
    amp: bool = True
    epochs: int = 50
    batch_size: int = 64

    # TUNED BEST
    lr: float = 0.0005904216215113579
    weight_decay: float = 1.7094126280509886e-06

    use_pos_weight: bool = True
    pos_weight_clip: float = 50.0
    grad_clip_norm: float = 0.5
    early_stop_patience: int = 10
    monitor_metric: str = "val_auprc"

    num_workers: int = 8
    pin_memory: bool = True
    persistent_workers: bool = True
    prefetch_factor: int = 4

    # 5 seeds default
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)


@dataclass
class ModelConfig:
    # Shared
    input_dim: Optional[int] = None

    # TUNED BEST
    hidden_dim: int = 96
    dropout: float = 0.03160558136833838

    # keep both names for compatibility
    n_layers: int = 5
    layers: int = 5

    # dropout settings
    attn_dropout: float = 0.1
    ffn_dropout: float = 0.1
    var_attn_every: int = 1

    # heads tuned
    n_heads: int = 16
    heads: int = 16

    # Time-series model compatibility knobs
    mlp_ratio: float = 4.0
    dt_phi_clamp: float = 24.0

    # TUNED BEST (fixed)
    mamba_d_state: int = 96
    mamba_d_conv: int = 2
    mamba_expand: int = 3

    # ReTAMamba specific
    temporal_scales: str = "60,120,240"
    scale_drop: float = 0.0
    token_budget: Optional[int] = 32
    max_hour: float = 48.0
    dt_min_decay: float = 0.000428894112472012
    dt_init_logit: float = -2.717467486710301

    # ReTAMamba Ablations
    use_rel_gate: bool = True
    use_dt_emb: bool = True
    use_stats_augment: bool = True

    use_weaving: bool = True

    # Keep router switch
    use_router: bool = True
    router_temperature: float = 1.0
    keep_first_last: bool = False

    # TUNED BEST
    pos_emb: PosEmbType = "none"
    pool_type: PoolingType = "last"

    # Head
    n_targets: int = 1
    head_hidden: Optional[int] = None


def dump_config(cfg: Dict[str, Any], path: str) -> None:
    import json
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)


def asdict_all(paths: PathsConfig, data: DataConfig, train: TrainConfig, model: ModelConfig) -> Dict[str, Any]:
    return {
        "paths": asdict(paths),
        "data": asdict(data),
        "train": asdict(train),
        "model": asdict(model),
    }
