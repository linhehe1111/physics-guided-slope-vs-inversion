# Training the Proposed model

## Data separation

Provide explicit and mutually disjoint train, validation, and test directories.
The code checks model-name overlap before training. Input normalization, the
reference velocity model, and physics-confidence statistics must be estimated
without test data.

## Command

```powershell
python src/train.py `
  --train-feature-dir DATA\train\features `
  --train-label-dir DATA\train\labels `
  --validation-feature-dir DATA\validation\features `
  --validation-label-dir DATA\validation\labels `
  --test-feature-dir DATA\test\features `
  --test-label-dir DATA\test\labels `
  --physics-statistics DATA\physics_observation_statistics.npz `
  --output-dir outputs\proposed_v68 `
  --device cuda
```

## Training schedule

The code-verified configuration uses 180 maximum epochs, batch size 2, Adam
optimization with an initial learning rate of `2e-4`, weight decay `1e-4`, and
random seed 42. During the first sixty epochs, the student and teacher receive
supervised training. The teacher is then frozen, and travel-time, Eikonal,
phase, and distillation terms guide the student. Final test evaluation occurs
only after the validation-selected checkpoint is restored.

## Outputs

The output directory includes the selected checkpoint, training history,
normalization statistics, test predictions, metrics, and training curves.
Large checkpoints and prediction arrays should be attached to a versioned data
or software release rather than committed to Git history.

