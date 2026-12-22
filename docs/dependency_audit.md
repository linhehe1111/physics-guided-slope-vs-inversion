# Dependency and portability audit

## Local Python modules

The public training and inference entry points depend only on the modules in
`src/`: `models.py`, `teacher_student.py`, `training.py`, and
`physics_guidance.py`. No early-version training script is imported.

## External Python packages

- NumPy
- SciPy
- Matplotlib
- PyTorch
- PyYAML

## Runtime inputs

Training paths are supplied explicitly on the command line. The physics-weight
statistics are fitted using training data only and are supplied with
`--physics-statistics`. Inference requires a feature NPZ, `best_model.pt`, and
`normalization.npz`.

## Portability checks completed

- No absolute Windows project path remains in public Python, YAML, or Markdown.
- A CPU forward-pass smoke test succeeds for a 40-channel, 7-by-7 input.
- The refactored model accepts the original paper checkpoint with
  `strict=True` state-dictionary loading.
- Proposed-only field inference completes without importing ablation models.
