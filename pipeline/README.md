# End-to-end data pipeline

The reproducibility pipeline consists of five independently executable stages:

1. stochastic geological-model generation;
2. elastic finite-difference waveform simulation;
3. propagation-time, circular-phase, quality, and geometry extraction;
4. deterministic train/validation/test split construction;
5. estimation of physics-observation statistics from training data only.

## Scripts currently included

- `extract_features.py` extracts the exact 40-channel network input from the
  six-frequency waveform records.
- `split_dataset.py` reproduces the fixed 1,400/400/200 split, optionally
  materializes the split directories, and records file sizes and SHA-256
  checksums in `split_manifest.csv`.
- `fit_physics_statistics.py` estimates the confidence-weight statistics used
  by the physics-guided losses. It must be run on the training subset only.

Example commands:

```bash
python pipeline/extract_features.py \
  --active-root /path/to/forward_records \
  --output-dir /path/to/features

python pipeline/split_dataset.py \
  --feature-dir /path/to/features \
  --label-dir /path/to/velocity_models \
  --output-dir /path/to/release_manifest \
  --materialize copy

python pipeline/fit_physics_statistics.py \
  --feature-dir /path/to/release_manifest/train/features \
  --output-dir /path/to/physics_statistics
```

## Geological-model generation

`generate_geological_models.py` is the unified borehole-constrained generator.
It supports both background-only and weak-layer families, a fixed master seed,
and exact replay from the parameter manifests used in the reported experiments.

The published 2,000-model dataset contains 1,000 background-only models and
1,000 weak-layer models. The latter comprise 300 continuous, 500 mostly
continuous, and 200 segmented low-Vs layers.

Generate a new deterministic dataset:

```bash
python pipeline/generate_geological_models.py \
  --out_root /path/to/background_models \
  --model_family no_anomaly \
  --start_id 1 --num_models 1000 --master_seed 42

python pipeline/generate_geological_models.py \
  --out_root /path/to/weak_layer_models \
  --model_family weak_layer \
  --start_id 1001 --num_models 1000 --master_seed 42
```

Reconstruct the models used in the paper from their archived parameter tables:

```bash
python pipeline/generate_geological_models.py \
  --out_root /path/to/replayed_background \
  --model_family no_anomaly \
  --replay_manifest /path/to/background_parameters.csv

python pipeline/generate_geological_models.py \
  --out_root /path/to/replayed_weak_layers \
  --model_family weak_layer \
  --replay_manifest /path/to/weak_layer_parameters.csv
```

The replay path preserves the historical BH3 sliding-surface depth used when
the reported weak-layer models were generated. Use
`scripts/compare_geological_models.py` to require element-wise equality against
an archived reference directory.

## Elastic finite-difference simulation

The independent public forward-modeling implementation is split into
`fd_core.py`, `elastic_fd_solver.py`, and `simulate_active_source.py`. The locked
numerical and acquisition settings are stored in
`configs/forward_modeling.yaml`; the formulation and command-line workflow are
documented in `docs/forward_modeling.md`.

Validate a model and the resolved stability indicators before a production run:

```bash
python pipeline/simulate_active_source.py \
  --model /path/to/vs_model1.mat \
  --output-dir /path/to/forward_records \
  --dry-run
```

After simulation, validate an individual frequency file with
`scripts/inspect_forward_output.py`. Its output directory layout is consumed
directly by `extract_features.py`.

## Field virtual-source reconstruction

`convert_field_records.py` exports the seven approved SAC traces to documented
CSV files with per-station metadata and checksums.
`reconstruct_field_virtual_sources.py` performs the locked 1000-Hz field
preprocessing, 60-s window QC, cross-correlation, accepted-window stacking, and
7 by 7 virtual-source reconstruction. See `configs/field_processing.yaml` and
`docs/field_processing.md` for the exact settings and equations.

`qc_field_frequency_bands.py` and `build_field_features.py` continue only as far
as the raw 7 by 7 by 40 field-input tensor. They do not load trained weights or
run inversion.

