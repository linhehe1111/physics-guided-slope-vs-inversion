# Elastic finite-difference forward modeling

## Public components

- `pipeline/fd_core.py` provides material loading, empirical Vp and density
  conversion, grid expansion, M-PML coefficients, and shared utilities.
- `pipeline/elastic_fd_solver.py` implements the NumPy and PyTorch versions of
  the multi-component-source elastic solver.
- `pipeline/simulate_active_source.py` constructs the deterministic acquisition
  geometry, runs each frequency and virtual-source position, resamples the
  receiver records, and writes the feature-extraction-compatible NPZ files.
- `configs/forward_modeling.yaml` records the locked experiment settings.

## Numerical formulation

The solver advances the two-dimensional isotropic elastic velocity-stress
system on a staggered grid. Fourth-order spatial differences use coefficients
`c1 = 1.125` and `c2 = -0.04166667`. The staggered leapfrog update has
second-order temporal accuracy. The physical model contains 280 by 140 cells
with `dx = dz = 1 m`, and the locked internal time step is `0.00015 s`.

For a Vs-only input, solid-cell properties are calculated as

```text
Vp = 1.73 Vs
rho = 1000 * 1.74 * (Vp / 1000)^0.25
lambda = rho * (Vp^2 - 2 Vs^2)
mu = rho * Vs^2
```

Non-positive Vs cells represent air. Their velocities remain zero, a positive
density placeholder prevents division by zero, and velocity and stress fields
are explicitly reset to zero in those cells at every update.

The model is extended by a 20-cell multi-axial PML on the left, right, and
bottom. No PML is added above the topographic surface. The target PML reflection
coefficient is `1e-4`, and the multi-axial coupling coefficient is `0.20`.

## Acquisition and output

Seven surface stations act as sources in turn and all seven stations are used
as receivers. Sources and receivers are placed 1 m below the local surface. A
vertical Ricker force is simulated independently at 4, 6, 8, 10, 12, and 15 Hz.
The primary dataset is lossless; the optional GSLS attenuation implementation
is retained but disabled by default.

Each frequency directory contains `active_source_records.npz`. Its principal
array, `active_records`, has shape `(number_of_sources, number_of_receivers,
number_of_output_samples)`. The file also stores raw records, time axes,
coordinates, source-receiver offsets, numerical parameters, and model identity.
The output interval is `0.001 s`, corresponding to 1000-Hz records.

## Example

```bash
python pipeline/simulate_active_source.py \
  --model /path/to/vs_model1.mat \
  --output-dir /path/to/forward_records \
  --source-mode all \
  --source-frequencies-hz 4,6,8,10,12,15 \
  --backend torch --device cuda --frequency-workers 1
```

Use `--dry-run` first to print geometry, material ranges, the Courant indicator,
and cells per minimum S wavelength without executing the simulation.
