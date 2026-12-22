# Data directory

Research data are not stored in the Git repository. Training requires disjoint
train, validation, and test directories containing paired `features_*.npz` and
velocity-model label files (`.mat`, `.npy`, or `.npz`).

Each feature file contains `features` with shape `(7, 7, 40)`. Physics-guided
training additionally requires `propagation_time_s`, `envelope_snr`,
`valid_mask`, `geometry`, and `frequency_hz`. The phase term uses `phase_cos`,
`phase_sin`, `phase_amplitude`, and `reference_receiver_index`. Field inference
also requires `surface_z`.

The training-only physics statistics file is passed explicitly with
`--physics-statistics`. No path to private field data is embedded in the code.

Labels are two-dimensional Vs arrays and may use the key `vs_model`, `vs`, or
`vmodel`. Air cells are represented by non-positive values.


