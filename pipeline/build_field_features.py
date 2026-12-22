"""Build the final 7 x 7 x 40 Sanjiacun field feature tensor."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

from qc_field_frequency_bands import BANDS_HZ, FREQUENCIES_HZ, positive_symmetric_records


GEOMETRY_NAMES = (
    "source_x_m",
    "source_z_m",
    "receiver_x_m",
    "receiver_z_m",
    "dx_m",
    "dz_m",
    "distance_m",
    "midpoint_x_m",
    "midpoint_z_m",
    "angle_rad",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create field features compatible with the trained 40-channel models.")
    parser.add_argument(
        "--virtual-source-npz",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--qc-picks-npz",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--normalization-npz",
        type=Path,
        default=None,
        help="Optional training normalization used only for a domain-shift report.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--horizontal-padding-m", type=float, default=30.0)
    parser.add_argument("--air-padding-m", type=float, default=12.0)
    parser.add_argument("--model-nx", type=int, default=280)
    parser.add_argument("--phase-window-cycles", type=float, default=3.0)
    parser.add_argument("--filter-order", type=int, default=4)
    return parser.parse_args()


def build_geometry(station_x_m: np.ndarray, station_z_m: np.ndarray) -> np.ndarray:
    source_x = station_x_m[:, None]
    source_z = station_z_m[:, None]
    receiver_x = station_x_m[None, :]
    receiver_z = station_z_m[None, :]
    delta_x = receiver_x - source_x
    delta_z = receiver_z - source_z
    distance = np.sqrt(np.square(delta_x) + np.square(delta_z))
    midpoint_x = 0.5 * (receiver_x + source_x)
    midpoint_z = 0.5 * (receiver_z + source_z)
    return np.stack(
        (
            np.broadcast_to(source_x, delta_x.shape),
            np.broadcast_to(source_z, delta_x.shape),
            np.broadcast_to(receiver_x, delta_x.shape),
            np.broadcast_to(receiver_z, delta_x.shape),
            delta_x,
            delta_z,
            distance,
            midpoint_x,
            midpoint_z,
            np.arctan2(delta_z, delta_x),
        ),
        axis=-1,
    ).astype(np.float32)


def complex_window_coefficient(trace: np.ndarray, time_s: np.ndarray, center_s: float, frequency_hz: float, cycles: float) -> complex:
    half_width_s = 0.5 * cycles / frequency_hz
    indices = np.flatnonzero(np.abs(time_s - center_s) <= half_width_s)
    if indices.size < 8:
        return 0.0j
    taper = np.hanning(indices.size)
    kernel = np.exp(-2j * np.pi * frequency_hz * time_s[indices])
    return complex(np.sum(trace[indices] * taper * kernel))


def robust_noise(envelope_like: np.ndarray) -> float:
    values = np.abs(envelope_like)
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    return median + 1.4826 * mad + 1e-12


def main() -> None:
    args = parse_args()
    for path in (args.virtual_source_npz, args.qc_picks_npz):
        if not path.exists():
            raise FileNotFoundError(path)
    if args.normalization_npz is not None and not args.normalization_npz.exists():
        raise FileNotFoundError(args.normalization_npz)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with np.load(args.virtual_source_npz, allow_pickle=True) as data:
        records = np.asarray(data["virtual_records"], dtype=np.float64)
        lag_times = np.asarray(data["lag_times"], dtype=np.float64)
        record_dt = float(np.asarray(data["dt"]))
        track_distance_m = np.asarray(data["receiver_distance_m"], dtype=np.float64)
        elevation_m = np.asarray(data["receiver_elevation_m"], dtype=np.float64)
        station_ids = np.asarray(data["receiver_station_id"], dtype=np.int32)
        virtual_stations = np.asarray(data["virtual_stations"]).astype(str)
        receiver_stations = np.asarray(data["receiver_stations"]).astype(str)

    with np.load(args.qc_picks_npz, allow_pickle=True) as data:
        propagation_time_s = np.asarray(data["propagation_time_s"], dtype=np.float32)
        arrival_absolute_s = np.asarray(data["arrival_absolute_s"], dtype=np.float32)
        envelope_snr = np.asarray(data["envelope_snr"], dtype=np.float32)
        valid_mask = np.asarray(data["valid_mask"], dtype=bool)
        qc_frequencies = np.asarray(data["frequency_hz"], dtype=np.float32)

    if records.shape[:2] != (7, 7) or propagation_time_s.shape != (7, 7, 6):
        raise ValueError(f"Unexpected record/pick shapes: {records.shape}, {propagation_time_s.shape}")
    if not np.allclose(qc_frequencies, FREQUENCIES_HZ):
        raise ValueError(f"Unexpected QC frequencies: {qc_frequencies}")

    dt = record_dt
    sample_rate_hz = 1.0 / dt
    if not np.isclose(sample_rate_hz, 1000.0, atol=0.1, rtol=0.0):
        raise ValueError(f"Expected 1000 Hz records, got {sample_rate_hz:.6f} Hz")
    symmetric_records, positive_time_s = positive_symmetric_records(records, lag_times)

    phase_cos = np.ones((7, 7, 6), dtype=np.float32)
    phase_sin = np.zeros((7, 7, 6), dtype=np.float32)
    phase_amplitude = np.zeros((7, 7, 6), dtype=np.float32)
    reference_receiver_index = np.broadcast_to(np.arange(7, dtype=np.int16)[:, None], (7, 6)).copy()

    for frequency_index, ((low_hz, high_hz), frequency_hz) in enumerate(zip(BANDS_HZ, FREQUENCIES_HZ)):
        sos = butter(args.filter_order, [low_hz, high_hz], btype="bandpass", fs=sample_rate_hz, output="sos")
        filtered = sosfiltfilt(sos, symmetric_records, axis=-1)
        for source_index in range(7):
            reference_trace = filtered[source_index, source_index]
            reference = complex_window_coefficient(
                reference_trace, positive_time_s, 0.0, float(frequency_hz), args.phase_window_cycles
            )
            reference_noise = robust_noise(reference_trace[positive_time_s >= max(0.5, 5.0 / frequency_hz)])
            reference_signal = float(np.max(np.abs(reference_trace[positive_time_s <= 1.5 / frequency_hz])))
            envelope_snr[source_index, source_index, frequency_index] = reference_signal / reference_noise
            for receiver_index in range(7):
                if not valid_mask[source_index, receiver_index, frequency_index]:
                    continue
                center_s = float(propagation_time_s[source_index, receiver_index, frequency_index])
                coefficient = complex_window_coefficient(
                    filtered[source_index, receiver_index],
                    positive_time_s,
                    center_s,
                    float(frequency_hz),
                    args.phase_window_cycles,
                )
                product = coefficient * np.conj(reference)
                amplitude = abs(product)
                if amplitude <= np.finfo(np.float64).eps:
                    valid_mask[source_index, receiver_index, frequency_index] = False
                    continue
                phase_cos[source_index, receiver_index, frequency_index] = product.real / amplitude
                phase_sin[source_index, receiver_index, frequency_index] = product.imag / amplitude
                phase_amplitude[source_index, receiver_index, frequency_index] = abs(coefficient)

    station_x_m = args.horizontal_padding_m + track_distance_m
    station_z_m = args.air_padding_m + (float(np.max(elevation_m)) - elevation_m)
    geometry = build_geometry(station_x_m, station_z_m)
    model_x_m = np.arange(args.model_nx, dtype=np.float64)
    surface_z = np.interp(model_x_m, station_x_m, station_z_m, left=station_z_m[0], right=station_z_m[-1]).astype(np.float32)

    channel_names: list[str] = []
    channel_arrays: list[np.ndarray] = []
    for frequency_index, frequency_hz in enumerate(FREQUENCIES_HZ):
        label = f"{frequency_hz:g}hz"
        channel_names.extend(
            (
                f"propagation_time_s_band_{label}",
                f"phase_cos_band_{label}",
                f"phase_sin_band_{label}",
                f"envelope_snr_band_{label}",
                f"valid_mask_band_{label}",
            )
        )
        mask = valid_mask[..., frequency_index]
        channel_arrays.extend(
            (
                np.where(mask, propagation_time_s[..., frequency_index], 0.0),
                np.where(mask, phase_cos[..., frequency_index], 1.0),
                np.where(mask, phase_sin[..., frequency_index], 0.0),
                np.log1p(np.maximum(envelope_snr[..., frequency_index], 0.0)),
                mask.astype(np.float32),
            )
        )
    channel_names.extend(GEOMETRY_NAMES)
    channel_arrays.extend(geometry[..., index] for index in range(len(GEOMETRY_NAMES)))
    features = np.stack(channel_arrays, axis=-1).astype(np.float32)
    if features.shape != (7, 7, 40) or not np.isfinite(features).all():
        raise ValueError(f"Invalid final features: shape={features.shape}, finite={np.isfinite(features).all()}")

    output_path = args.output_dir / "features_sanjiacun.npz"
    np.savez_compressed(
        output_path,
        features=features,
        channel_names=np.asarray(channel_names, dtype="U64"),
        frequency_hz=FREQUENCIES_HZ.astype(np.float32),
        band_edges_hz=BANDS_HZ.astype(np.float32),
        propagation_time_s=propagation_time_s,
        arrival_absolute_s=arrival_absolute_s,
        phase_cos=phase_cos,
        phase_sin=phase_sin,
        phase_amplitude=phase_amplitude,
        envelope_snr=envelope_snr,
        valid_mask=valid_mask,
        geometry=geometry,
        source_x_m=station_x_m.astype(np.float32),
        source_z_m=station_z_m.astype(np.float32),
        receiver_x_m=station_x_m.astype(np.float32),
        receiver_z_m=station_z_m.astype(np.float32),
        surface_z=surface_z,
        reference_receiver_index=reference_receiver_index,
        receiver_station_id=station_ids,
        virtual_stations=virtual_stations,
        receiver_stations=receiver_stations,
        target_sample_rate_hz=np.asarray(sample_rate_hz, dtype=np.float32),
        minimum_velocity_mps=np.asarray(80.0, dtype=np.float32),
        maximum_velocity_mps=np.asarray(1200.0, dtype=np.float32),
        minimum_snr=np.asarray(3.0, dtype=np.float32),
        phase_definition=np.asarray("windowed symmetric-correlation coefficient relative to same-source autocorrelation"),
        propagation_time_definition=np.asarray("positive-lag symmetric-correlation group-envelope time after QC"),
    )

    normalized = None
    report_rows = []
    if args.normalization_npz is not None:
        with np.load(args.normalization_npz, allow_pickle=False) as data:
            input_mean = np.asarray(data["input_mean"], dtype=np.float64)
            input_std = np.asarray(data["input_std"], dtype=np.float64)
        normalized = (features.astype(np.float64) - input_mean) / np.maximum(input_std, 1e-8)
        for index, name in enumerate(channel_names):
            values = normalized[..., index]
            report_rows.append(
                {
                    "channel_index": index,
                    "channel_name": name,
                    "normalized_min": float(np.min(values)),
                    "normalized_max": float(np.max(values)),
                    "fraction_abs_gt_3": float(np.mean(np.abs(values) > 3.0)),
                    "fraction_abs_gt_5": float(np.mean(np.abs(values) > 5.0)),
                }
            )
        report_csv = args.output_dir / "feature_domain_shift_report.csv"
        with report_csv.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(report_rows[0]))
            writer.writeheader()
            writer.writerows(report_rows)
    summary = {
        "feature_shape": list(features.shape),
        "sample_rate_hz": sample_rate_hz,
        "valid_fraction_all": float(valid_mask.mean()),
        "valid_fraction_off_diagonal": float(valid_mask[~np.eye(7, dtype=bool)].mean()),
        "normalized_fraction_abs_gt_3": None if normalized is None else float(np.mean(np.abs(normalized) > 3.0)),
        "normalized_fraction_abs_gt_5": None if normalized is None else float(np.mean(np.abs(normalized) > 5.0)),
        "station_x_m": station_x_m.tolist(),
        "station_z_m": station_z_m.tolist(),
        "surface_z_min": float(surface_z.min()),
        "surface_z_max": float(surface_z.max()),
    }
    summary_path = args.output_dir / "feature_validation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved field model input: {output_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
