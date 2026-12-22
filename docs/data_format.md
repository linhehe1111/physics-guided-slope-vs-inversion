# Input and label format

## Main input tensor

The `features` array has shape `(7, 7, 40)`, corresponding to seven virtual or
active sources, seven receivers, and forty channels. For each frequency in
`[4, 6, 8, 10, 12, 15] Hz`, the following five channels are appended in this
exact order:

1. `propagation_time_s_band_<frequency>`
2. `phase_cos_band_<frequency>`
3. `phase_sin_band_<frequency>`
4. `envelope_snr_band_<frequency>` stored as `log1p(max(SNR, 0))`
5. `valid_mask_band_<frequency>`

The resulting thirty propagation channels are followed by ten geometry
channels:

1. `source_x_m`
2. `source_z_m`
3. `receiver_x_m`
4. `receiver_z_m`
5. `dx_m`
6. `dz_m`
7. `distance_m`
8. `midpoint_x_m`
9. `midpoint_z_m`
10. `angle_rad`

## Required NPZ arrays

| Array | Expected shape | Description |
|---|---:|---|
| `features` | `(7, 7, 40)` | Main network observations |
| `frequency_hz` | `(6,)` | Target center frequencies |
| `propagation_time_s` | `(7, 7, 6)` | Relative envelope-peak delays |
| `envelope_snr` | `(7, 7, 6)` | Untransformed envelope SNR |
| `valid_mask` | `(7, 7, 6)` | Valid-observation indicator |
| `geometry` | `(7, 7, 10)` | Source-receiver geometry |
| `phase_cos` | `(7, 7, 6)` | Cosine of relative circular phase |
| `phase_sin` | `(7, 7, 6)` | Sine of relative circular phase |
| `phase_amplitude` | `(7, 7, 6)` | Windowed spectral amplitude |
| `reference_receiver_index` | `(7, 6)` | Reference receiver for each source-frequency pair |
| `surface_z` | `(280,)` | Surface position on the output grid for field inference |

The phase arrays are required when the phase-consistency term is enabled. A
feature file lacking the complete physics arrays can still be loaded as a main
input tensor, but physics-guided losses cannot be reproduced.

## Surface-context channels

The surface curve is converted at runtime into two arrays of shape
`(140, 280)`:

- normalized signed depth relative to the local surface;
- a binary solid-domain mask.

These arrays are not part of the forty main channels.

## Labels

Each label is a two-dimensional `Vs` model. Supported formats are MATLAB,
NumPy, and compressed NumPy files. Recognized array names include `vs_model`,
`vs`, and `vmodel`. Non-positive cells denote air. The published dataset must
state the spatial sampling, units, and coordinate convention explicitly.

## Physics-weight statistics

The training-only statistics NPZ contains `frequency_hz`, `snr_log_center`,
`snr_log_scale`, `velocity_lower_mps`, `velocity_upper_mps`,
`velocity_edge_scale_mps`, and `reciprocity_scale_s`. It must be estimated from
the training subset only.

