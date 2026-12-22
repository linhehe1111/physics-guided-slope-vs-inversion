# Proposed-method inference

## Command

```powershell
python src/infer.py `
  --feature-file DATA\field\features_site.npz `
  --checkpoint checkpoints\best_model.pt `
  --normalization checkpoints\normalization.npz `
  --output-dir outputs\field_prediction `
  --device cuda
```

## Required artifacts

The checkpoint and normalization file must originate from the same training
run. The field feature file must follow `docs/data_format.md` and contain a
surface curve. Channel order must match the training data exactly.

## Outputs

- `proposed_prediction.npz`: velocity, surface, solid mask, and checkpoint path;
- `proposed_prediction.mat`: MATLAB-compatible velocity result;
- `proposed_prediction.png`: quick-look velocity image.

The quick-look image is not intended to replace publication-quality plotting.

