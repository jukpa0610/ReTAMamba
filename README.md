# ReTAMamba

Official code package for:

`ReTAMamba: Reliability-Aware Temporal Aggregation with Mamba for Irregular Clinical Time Series Prediction`

This archive contains the core ReTAMamba source code, preprocessing code,
training/evaluation code, and configuration files. It intentionally excludes raw
datasets, processed shards, checkpoints, experiment outputs, shell wrappers, and
auxiliary test files.

## Package Layout

```text
ReTAMamba_final_code/
  configs/                  Paper hyperparameters for ReTAMamba
  src/
    config/                 Dataclass defaults and shared configuration
    data/                   Dataset loaders, split utilities, preprocessing, shard builders
    models/
      retamamba/            ReTAMamba model package and paper modules
    training/               Training loop and metrics
    registry.py             Model registry; key: retamamba
  requirements.txt
```

The main model implementation is:

```text
src/models/retamamba/model.py
src/models/retamamba/
```

Paper modules are implemented as:

- `EventTokenEmbedding`
- `ReliabilityGate`
- `MultiScaleAggregation`
- `StatsAugment`
- `ChronologicalWeaving`
- `BudgetedTokenRouter`
- `MambaBackbone`
- `PredictionHead`
- `ReTAMamba`

These classes map directly to the paper modules: Event Token Embedding,
Reliability Gate, Multi-scale Aggregation, Stats Augment, Chronological
Weaving, Budgeted Token Router, Mamba Backbone, and Prediction Head.

## Environment

```bash
conda create -n retamamba python=3.10 -y
conda activate retamamba
pip install -r requirements.txt
```

The implementation uses the official `mamba-ssm` backend. A CUDA-enabled
environment is recommended for training and evaluation. If installation fails,
follow the official installation instructions for the installed PyTorch/CUDA version.

## Data

Data is not included. After preprocessing, the code expects:

```text
artifacts/<task_name>/
  feature_names.json
  splits.json
  stats_train.npz
  shards/
    train/*.npz
    val/*.npz
    test/*.npz
```

Supported task names:

- `mimiciv_mortality_W48`
- `eicu_mortality_W48`
- `physionet2012_mortality_W48`

Preprocessing entry points are in `src/data/`.
All dataset builders use the same 48-hour window, 17-variable feature set,
patient-level split protocol, forward filling, time-gap construction, and mean
aggregation for duplicate measurements within each hourly bin.

MIMIC-IV:

```bash
export PYTHONPATH=$PWD
python -m src.data.build_mimiciv_feature_map --task mimiciv_mortality_W48
python -m src.data.build_mimiciv_shards --task_name mimiciv_mortality_W48 --agg_rule mean
```

eICU:

```bash
export PYTHONPATH=$PWD
python -m src.data.build_eicu_shards --task_name eicu_mortality_W48 --agg_rule mean
```

PhysioNet 2012:

```bash
export PYTHONPATH=$PWD
python -m src.data.build_physionet2012_shards --task_name physionet2012_mortality_W48 --agg_rule mean
```

## Train

```bash
export PYTHONPATH=$PWD
python -m src.training.train \
  --model retamamba \
  --task_name mimiciv_mortality_W48 \
  --config_json configs/retamamba_mimiciv_mortality_W48.json \
  --epochs 50 \
  --batch_size 64 \
  --in_len 48 \
  --save_name retamamba_mimic
```

For paper-style 5-seed runs, repeat the command with seeds `0, 1, 2, 3, 4`.
For example:

```bash
for seed in 0 1 2 3 4; do
  python -m src.training.train \
    --model retamamba \
    --task_name mimiciv_mortality_W48 \
    --config_json configs/retamamba_mimiciv_mortality_W48.json \
    --epochs 50 \
    --batch_size 64 \
    --in_len 48 \
    --seed "${seed}" \
    --save_name "retamamba_mimic_seed${seed}"
done
```

## Syntax Check

```bash
export PYTHONPATH=$PWD
python -m py_compile \
  src/config/configs.py \
  src/data/stats.py \
  src/data/build_mimiciv_feature_map.py \
  src/data/build_mimiciv_shards.py \
  src/data/build_eicu_shards.py \
  src/data/build_physionet2012_shards.py \
  src/data/npz_dataset.py \
  src/data/benchmark_dataset.py \
  src/training/metrics.py \
  src/training/train.py \
  src/models/retamamba/*.py \
  src/registry.py
```

## Excluded From This Archive

- raw datasets
- processed data shards under `artifacts/`
- checkpoints such as `.pt`, `.pth`, `.ckpt`
- result directories such as `results/` and `paper_outputs/`
- shell wrapper scripts
- auxiliary experiment scripts such as sweeps, galleries, and interpretability plotting
- Python caches and local patch files
