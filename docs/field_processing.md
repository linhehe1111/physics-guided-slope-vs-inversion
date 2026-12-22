# Sanjiacun field-data processing

## Scope

The public field workflow uses only the seven vertical-component station records
needed for the reported experiment. The records contain 24 h of synchronous
observations sampled at 1000 Hz. Station IDs 15 through 21 are mapped to the RTK
coordinate table in the same sorted order as the seven SAC files.

`pipeline/convert_field_records.py` exports the original SAC traces to seven
CSV files and writes one JSON metadata file per station plus a checksum
manifest. CSV is provided for accessibility; SAC remains the preferred compact
input for computation because a 24-h, 1000-Hz text file is very large.

## Preprocessing and quality control

`pipeline/reconstruct_field_virtual_sources.py` applies the following locked
operations:

1. verify sampling consistency and truncate all stations to their common length;
2. remove the mean and linear trend;
3. apply a fourth-order, zero-phase Butterworth 1--20 Hz band-pass filter;
4. retain a copy of the pre-normalization records for transient QC;
5. apply 10-s running-absolute-mean normalization;
6. apply phase-only spectral whitening from 1 to 20 Hz with a 0.5-Hz edge taper;
7. divide the synchronous records into non-overlapping 60-s windows and apply a
   Tukey taper with `alpha = 0.05`;
8. reject a window when its joint seven-station RMS is non-finite or exceeds six
   times the median RMS of all candidate windows.

For the reported 24-h dataset, 1,345 of 1,440 candidate windows were accepted
and 95 were rejected. The public output stores the acceptance mask, RMS value of
each window, and the numerical rejection threshold, rather than only reporting
the final counts.

## Cross-correlation and stacking

For window `k`, receiver `r`, and virtual source `s`, the implementation forms
the FFT-domain cross-spectrum

```text
U_r^(k)(f) * conjugate(U_s^(k)(f))
```

and transforms it back to the lag domain. The accepted-window correlations are
arithmetically averaged. Each of the seven stations acts as the virtual source,
producing a `(7, 7, 6001)` array over lags from -3 to +3 s at 0.001-s intervals.
No elevation static correction or zero-lag mute is applied in the reported
configuration.

Positive and negative lag branches are retained in the archived virtual-source
file. Their causal--acausal symmetric average is formed later by the feature
construction stage:

```text
C_sym(t) = 0.5 * (C(t) + C(-t)),  t >= 0.
```

## Commands

Export the seven human-readable CSV files:

```bash
python pipeline/convert_field_records.py \
  --input-dir /path/to/seven_sac_files \
  --output-dir /path/to/station_csv
```

Reconstruct the 7 by 7 virtual-source records:

```bash
python pipeline/reconstruct_field_virtual_sources.py \
  --sac_dir /path/to/seven_sac_files \
  --geometry_csv /path/to/station_coordinates.csv \
  --output_dir /path/to/virtual_source_output \
  --pattern "*.sac" --save_preview
```

The locked settings are recorded in `configs/field_processing.yaml`.

## Six-frequency features

`pipeline/qc_field_frequency_bands.py` forms the causal--acausal symmetric
record, applies the six 2-Hz-wide analysis bands, picks the positive-lag group
envelope peak within the 80--1200 m/s propagation window, and evaluates SNR,
cross-frequency velocity consistency, and spatial continuity. The output stores
absolute peak time, relative propagation time, apparent velocity, SNR, and all
intermediate and refined validity masks.

```bash
python pipeline/qc_field_frequency_bands.py \
  --input-npz /path/to/virtual_source_records_si.npz \
  --output-dir /path/to/six_band_qc
```

`pipeline/build_field_features.py` then calculates the circular phase cosine and
sine relative to the same-source autocorrelation, assembles five attributes for
each of six frequencies, and appends the ten source-receiver geometry channels.
This produces the raw `(7, 7, 40)` field-input tensor.

```bash
python pipeline/build_field_features.py \
  --virtual-source-npz /path/to/virtual_source_records_si.npz \
  --qc-picks-npz /path/to/six_band_qc/six_band_qc_picks.npz \
  --output-dir /path/to/field_features
```

The optional `--normalization-npz` argument generates only a feature-domain
shift report. This stage does not load a neural-network checkpoint, execute
inference, or generate a Vs model.
