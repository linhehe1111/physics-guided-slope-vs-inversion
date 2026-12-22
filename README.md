# Physics-Guided Shear-Wave Velocity Inversion for Complex Slopes

This repository contains the code accompanying a physics-guided neural
inversion framework for reconstructing two-dimensional shear-wave velocity
(`Vs`) structures beneath topographically complex slopes. The proposed model
combines a progressive U-Net, a trainable-then-frozen teacher branch, bounded
background correction, receiver travel-time consistency, a source-time
condition, Eikonal regularization, adjacent-frequency circular-phase
consistency, and teacher-student distillation.

## Repository status

The neural inversion core has been separated from the original research
workspace and contains no private absolute paths. The borehole-constrained
geological-model generator, independent elastic finite-difference solver,
active-source driver, feature extractor, and deterministic split builder are
included. Synthetic training, validation, and test datasets and pretrained
weights will be released as versioned research artifacts. Sanjiacun field
seismic data and their processed derivatives are not part of the public
release. See `docs/data_release_plan.md`.

## Repository structure

```text
configs/       Code-verified configuration of the Proposed method
src/           Model, loss, training, physics, and inference code
scripts/       Lightweight software validation scripts
pipeline/      Dataset-generation and waveform-processing pipeline
examples/      Synthetic interface examples without research observations
data/          Data-format notes; research data are not stored in Git history
checkpoints/   Instructions for obtaining released model weights
docs/          Detailed reproducibility documentation
```

## Installation

The code was tested with Python 3.10.14 and PyTorch 2.0.1 with CUDA 11.8.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

Install a CUDA-specific PyTorch build using the official PyTorch instructions
when GPU training is required.

## Software smoke test

The smoke test constructs the complete teacher-student model and verifies all
major output shapes without using research data:

```bash
python scripts/smoke_test.py
```

## Synthetic-data pipeline

The complete public data-generation workflow stops after the deterministic
split and training-only physics statistics. It does not process Sanjiacun field
observations and does not execute neural-network inversion.

Print the planned commands without running them:

```bash
python scripts/run_synthetic_pipeline.py \
  --workspace /path/to/release_workspace \
  --plan-only
```

Remove `--plan-only` to execute the requested stage range. Existing paper-model
parameter tables can be supplied through `--background-parameter-manifest` and
`--weak-layer-parameter-manifest`.

After freezing the final synthetic archive, create its file inventory and
SHA-256 checksums with:

```bash
python scripts/create_release_manifest.py \
  --archive-root /path/to/final_synthetic_archive \
  --output-dir /path/to/final_synthetic_archive/metadata
```

## Training

```bash
python src/train.py \
  --train-feature-dir DATA/train/features \
  --train-label-dir DATA/train/labels \
  --validation-feature-dir DATA/validation/features \
  --validation-label-dir DATA/validation/labels \
  --test-feature-dir DATA/test/features \
  --test-label-dir DATA/test/labels \
  --physics-statistics DATA/physics_observation_statistics.npz \
  --output-dir outputs/proposed_v68
```

All paper settings are recorded in `configs/proposed_v68.yaml`. The train,
validation, and test directories must be mutually disjoint. Test labels are
used only after validation-based checkpoint selection.

## Inference

```bash
python src/infer.py \
  --feature-file examples/example_feature.npz \
  --checkpoint checkpoints/best_model.pt \
  --normalization checkpoints/normalization.npz \
  --output-dir outputs/example \
  --device cuda
```

The inference command writes NumPy, MATLAB, and PNG outputs. See
`docs/inference.md` for details.

## Input representation

Each main input tensor has shape `(7, 7, 40)`. Thirty channels contain six
frequencies multiplied by five propagation attributes, and ten channels encode
source-receiver geometry. Two additional two-dimensional surface-context
channels are constructed during training and inference. See
`docs/data_format.md` for the exact channel order and array definitions.

## Data and pretrained weights

The versioned synthetic training, validation, and test datasets are distributed
as GitHub Release assets rather than committed to Git history. Release `v1.0.0`
contains separate archives for the three fixed subsets, dataset metadata, and
SHA-256 checksums. Sanjiacun field observations are explicitly excluded. See
`docs/data_release_plan.md`.

## Reproducibility

The refactored network loads the original paper checkpoint with strict state
dictionary matching. A Proposed-only field inference test and a random-input
forward test have both passed. Further instructions are provided in
`docs/reproducibility.md`.

## Citation and license

The source code is licensed under the MIT License; see `LICENSE`. The released
synthetic dataset is licensed separately under the Creative Commons Attribution
4.0 International License (CC BY 4.0); see `DATA_LICENSE.md`. Citation metadata
for the software and its contributors are provided in `CITATION.cff`. The
associated manuscript, *Physics-Guided Imaging of Laterally Heterogeneous Slope
Structures Using Multi-Frequency Ambient-Noise*, has not yet been published;
therefore, no journal or DOI is claimed here.

