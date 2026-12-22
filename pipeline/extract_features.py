"""Extract propagation-time, phase, quality, and geometry model inputs.

The script processes synthetic active-source records arranged as::

    output_active_source/<model_name>/f4hz/active_source_records.npz

High-rate ``raw_active_records`` are anti-alias resampled to the target sample
rate (1000 Hz by default). For every frequency and source-receiver pair, it
extracts a narrow-band envelope group time, a wave-packet phase relative to the
same-source zero-offset trace, an envelope SNR, and a validity mask.

The output ``features_<model_name>.npz`` has shape::

    (n_source, n_receiver, 5 * n_frequency + 10)

This file intentionally does not replace the older extraction script.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

try:
    from scipy.signal import butter, detrend, hilbert, resample_poly, sosfiltfilt
except ImportError as exc:
    raise SystemExit("SciPy is required: install it with `pip install scipy`.") from exc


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


def scalar(value, default=None):
    if value is None:
        return default
    array = np.asarray(value)
    if array.size == 0:
        return default
    item = array.reshape(-1)[0]
    if isinstance(item, bytes):
        return item.decode("utf-8", errors="replace")
    return item.item() if hasattr(item, "item") else item


def natural_sort_key(value):
    parts = []
    token = ""
    token_is_digit = None
    for character in str(value):
        character_is_digit = character.isdigit()
        if token_is_digit is None or character_is_digit == token_is_digit:
            token += character
        else:
            parts.append(int(token) if token_is_digit else token.lower())
            token = character
        token_is_digit = character_is_digit
    if token:
        parts.append(int(token) if token_is_digit else token.lower())
    return parts


def load_record_file(path):
    with np.load(path, allow_pickle=True) as data:
        if "raw_active_records" in data:
            records = np.asarray(data["raw_active_records"], dtype=np.float64)
            time_s = np.asarray(data["raw_time_s"], dtype=np.float64)
            sample_interval_s = float(scalar(data["raw_dt"]))
        else:
            records = np.asarray(data["active_records"], dtype=np.float64)
            time_s = np.asarray(data["time_s"], dtype=np.float64)
            sample_interval_s = float(scalar(data["dt"]))

        metadata = {
            "model_name": str(scalar(data.get("model_name"), path.parent.parent.name)),
            "model_path": str(scalar(data.get("model_path"), "")),
            "source_frequency_hz": float(scalar(data.get("source_frequency_hz"), np.nan)),
            "source_t0_s": float(scalar(data.get("source_t0_s"), 0.0)),
        }
        geometry = {
            name: np.asarray(data[name], dtype=np.float64).copy()
            for name in ("source_x_m", "source_z_m", "receiver_x_m", "receiver_z_m")
        }

    if records.ndim != 3:
        raise ValueError(f"{path}: records must be [source, receiver, time], got {records.shape}")
    if records.shape[-1] != time_s.size:
        raise ValueError(f"{path}: record and time lengths differ")
    if not np.isfinite(records).all() or not np.isfinite(time_s).all():
        raise ValueError(f"{path}: records or time axis contain NaN/Inf")
    if time_s.size < 32 or np.any(np.diff(time_s) <= 0.0):
        raise ValueError(f"{path}: invalid time axis")
    return records, time_s, sample_interval_s, metadata, geometry


def build_geometry(geometry):
    source_x = geometry["source_x_m"][:, None]
    source_z = geometry["source_z_m"][:, None]
    receiver_x = geometry["receiver_x_m"][None, :]
    receiver_z = geometry["receiver_z_m"][None, :]
    delta_x = receiver_x - source_x
    delta_z = receiver_z - source_z
    distance = np.hypot(delta_x, delta_z)
    midpoint_x = 0.5 * (receiver_x + source_x)
    midpoint_z = 0.5 * (receiver_z + source_z)
    return np.stack(
        [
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
        ],
        axis=-1,
    ).astype(np.float32)


def resample_records(records, input_sample_interval_s, target_sample_rate_hz):
    input_sample_rate_hz = 1.0 / float(input_sample_interval_s)
    if math.isclose(input_sample_rate_hz, target_sample_rate_hz, rel_tol=0.0, abs_tol=1e-6):
        return records.copy(), 1.0 / target_sample_rate_hz
    ratio = Fraction(target_sample_rate_hz / input_sample_rate_hz).limit_denominator(100000)
    output = resample_poly(
        records,
        up=ratio.numerator,
        down=ratio.denominator,
        axis=-1,
        window=("kaiser", 8.0),
        padtype="line",
    )
    return np.asarray(output, dtype=np.float64), 1.0 / target_sample_rate_hz


def preprocess_records(records):
    records = detrend(records, axis=-1, type="linear")
    median = np.median(records, axis=-1, keepdims=True)
    return records - median


def bandpass_records(records, sample_rate_hz, low_hz, high_hz, order):
    nyquist_hz = 0.5 * sample_rate_hz
    if not (0.0 < low_hz < high_hz < nyquist_hz):
        raise ValueError(f"Invalid band [{low_hz}, {high_hz}] Hz for fs={sample_rate_hz}")
    sos = butter(order, [low_hz, high_hz], btype="bandpass", fs=sample_rate_hz, output="sos")
    return sosfiltfilt(sos, records, axis=-1)


def robust_noise_level(envelope, time_s, source_t0_s):
    pre_source = envelope[time_s < source_t0_s]
    if pre_source.size < 16:
        pre_source = envelope[: max(16, envelope.size // 10)]
    median = float(np.median(pre_source))
    mad = float(np.median(np.abs(pre_source - median)))
    return median + 1.4826 * mad + 1e-12


def parabolic_peak_time(values, peak_index, sample_interval_s):
    if peak_index <= 0 or peak_index >= values.size - 1:
        return peak_index * sample_interval_s
    left, center, right = values[peak_index - 1 : peak_index + 2]
    denominator = left - 2.0 * center + right
    if abs(denominator) < 1e-20:
        offset = 0.0
    else:
        offset = 0.5 * (left - right) / denominator
        offset = float(np.clip(offset, -1.0, 1.0))
    return (peak_index + offset) * sample_interval_s


def pick_group_times(
    filtered_records,
    time_s,
    geometry_features,
    source_t0_s,
    minimum_velocity_mps,
    maximum_velocity_mps,
    minimum_snr,
    reference_search_half_width_s,
    arrival_guard_s,
):
    n_source, n_receiver, _ = filtered_records.shape
    envelope = np.abs(hilbert(filtered_records, axis=-1))
    sample_interval_s = float(np.median(np.diff(time_s)))
    distance_m = geometry_features[..., GEOMETRY_NAMES.index("distance_m")]
    arrival_absolute_s = np.full((n_source, n_receiver), np.nan, dtype=np.float64)
    propagation_time_s = np.full_like(arrival_absolute_s, np.nan)
    envelope_snr = np.zeros_like(arrival_absolute_s, dtype=np.float64)
    valid = np.zeros_like(arrival_absolute_s, dtype=bool)
    reference_indices = np.argmin(distance_m, axis=1)

    for source_index in range(n_source):
        reference_receiver = int(reference_indices[source_index])
        reference_envelope = envelope[source_index, reference_receiver]
        reference_mask = (
            (time_s >= source_t0_s - reference_search_half_width_s)
            & (time_s <= source_t0_s + reference_search_half_width_s)
        )
        reference_candidates = np.flatnonzero(reference_mask)
        if reference_candidates.size == 0:
            continue
        reference_peak_index = int(
            reference_candidates[np.argmax(reference_envelope[reference_candidates])]
        )
        reference_time_s = parabolic_peak_time(
            reference_envelope,
            reference_peak_index,
            sample_interval_s,
        )

        for receiver_index in range(n_receiver):
            distance = float(distance_m[source_index, receiver_index])
            trace_envelope = envelope[source_index, receiver_index]
            if receiver_index == reference_receiver:
                search_start_s = reference_time_s - arrival_guard_s
                search_end_s = reference_time_s + arrival_guard_s
            else:
                search_start_s = reference_time_s + distance / maximum_velocity_mps - arrival_guard_s
                search_end_s = reference_time_s + distance / minimum_velocity_mps + arrival_guard_s
            search_start_s = max(float(time_s[0]), search_start_s)
            search_end_s = min(float(time_s[-1]), search_end_s)
            candidates = np.flatnonzero(
                (time_s >= search_start_s) & (time_s <= search_end_s)
            )
            if candidates.size < 3:
                continue
            peak_index = int(candidates[np.argmax(trace_envelope[candidates])])
            peak_time_s = parabolic_peak_time(trace_envelope, peak_index, sample_interval_s)
            noise = robust_noise_level(trace_envelope, time_s, source_t0_s)
            snr = float(trace_envelope[peak_index] / noise)
            delay_s = max(0.0, peak_time_s - reference_time_s)
            apparent_velocity = distance / max(delay_s, sample_interval_s)
            physically_valid = receiver_index == reference_receiver or (
                minimum_velocity_mps * 0.9
                <= apparent_velocity
                <= maximum_velocity_mps * 1.1
            )
            is_valid = math.isfinite(snr) and snr >= minimum_snr and physically_valid
            arrival_absolute_s[source_index, receiver_index] = peak_time_s
            propagation_time_s[source_index, receiver_index] = delay_s
            envelope_snr[source_index, receiver_index] = snr
            valid[source_index, receiver_index] = is_valid

    return arrival_absolute_s, propagation_time_s, envelope_snr, valid, reference_indices


def extract_windowed_relative_phase(
    filtered_records,
    time_s,
    arrival_absolute_s,
    reference_indices,
    frequency_hz,
    window_cycles,
    valid,
):
    n_source, n_receiver, _ = filtered_records.shape
    coefficients = np.zeros((n_source, n_receiver), dtype=np.complex128)
    half_width_s = 0.5 * window_cycles / frequency_hz

    for source_index in range(n_source):
        for receiver_index in range(n_receiver):
            center_s = arrival_absolute_s[source_index, receiver_index]
            if not math.isfinite(center_s):
                continue
            indices = np.flatnonzero(np.abs(time_s - center_s) <= half_width_s)
            if indices.size < 8:
                continue
            taper = np.hanning(indices.size)
            kernel = np.exp(-2j * np.pi * frequency_hz * time_s[indices])
            coefficients[source_index, receiver_index] = np.sum(
                filtered_records[source_index, receiver_index, indices] * taper * kernel
            )

    relative = np.zeros_like(coefficients)
    for source_index in range(n_source):
        reference = coefficients[source_index, int(reference_indices[source_index])]
        product = coefficients[source_index] * np.conj(reference)
        amplitude = np.abs(product)
        usable = amplitude > np.finfo(np.float64).eps
        relative[source_index, usable] = product[usable] / amplitude[usable]
        valid[source_index] &= usable

    return (
        relative.real.astype(np.float32),
        relative.imag.astype(np.float32),
        np.abs(coefficients).astype(np.float32),
        valid,
    )


def same_geometry(first_geometry, candidate_geometry):
    return all(
        np.allclose(first_geometry[name], candidate_geometry[name], atol=1e-5)
        for name in first_geometry
    )


def extract_one_model(model_name, record_paths, output_dir, args):
    frequency_results = []
    reference_geometry = None
    reference_metadata = None

    for record_path in record_paths:
        records, input_time_s, input_dt, metadata, geometry = load_record_file(record_path)
        if reference_geometry is None:
            reference_geometry = geometry
            reference_metadata = metadata
        elif not same_geometry(reference_geometry, geometry):
            raise ValueError(f"{record_path}: acquisition geometry differs across frequencies")

        records, output_dt = resample_records(records, input_dt, args.target_sample_rate_hz)
        time_s = float(input_time_s[0]) + np.arange(records.shape[-1]) * output_dt
        records = preprocess_records(records)
        frequency_hz = float(metadata["source_frequency_hz"])
        low_hz = frequency_hz - args.band_half_width_hz
        high_hz = frequency_hz + args.band_half_width_hz
        filtered = bandpass_records(records, args.target_sample_rate_hz, low_hz, high_hz, args.filter_order)
        geometry_features = build_geometry(geometry)
        arrival, propagation, snr, valid, reference_indices = pick_group_times(
            filtered,
            time_s,
            geometry_features,
            metadata["source_t0_s"],
            args.minimum_velocity_mps,
            args.maximum_velocity_mps,
            args.minimum_snr,
            args.reference_search_half_width_s,
            args.arrival_guard_s,
        )
        phase_cos, phase_sin, phase_amplitude, valid = extract_windowed_relative_phase(
            filtered,
            time_s,
            arrival,
            reference_indices,
            frequency_hz,
            args.phase_window_cycles,
            valid,
        )
        frequency_results.append(
            {
                "frequency_hz": frequency_hz,
                "band_edges_hz": (low_hz, high_hz),
                "arrival_absolute_s": arrival,
                "propagation_time_s": propagation,
                "phase_cos": phase_cos,
                "phase_sin": phase_sin,
                "phase_amplitude": phase_amplitude,
                "envelope_snr": snr.astype(np.float32),
                "valid": valid,
                "reference_receiver_index": reference_indices,
            }
        )

    frequency_results.sort(key=lambda item: item["frequency_hz"])
    geometry_features = build_geometry(reference_geometry)
    frequencies = np.asarray([item["frequency_hz"] for item in frequency_results], dtype=np.float32)
    band_edges = np.asarray([item["band_edges_hz"] for item in frequency_results], dtype=np.float32)
    propagation_time = np.stack([item["propagation_time_s"] for item in frequency_results], axis=-1).astype(np.float32)
    phase_cos = np.stack([item["phase_cos"] for item in frequency_results], axis=-1)
    phase_sin = np.stack([item["phase_sin"] for item in frequency_results], axis=-1)
    phase_amplitude = np.stack([item["phase_amplitude"] for item in frequency_results], axis=-1)
    envelope_snr = np.stack([item["envelope_snr"] for item in frequency_results], axis=-1)
    valid = np.stack([item["valid"] for item in frequency_results], axis=-1)
    arrival_absolute = np.stack([item["arrival_absolute_s"] for item in frequency_results], axis=-1).astype(np.float32)
    reference_receiver_index = np.stack([item["reference_receiver_index"] for item in frequency_results], axis=-1)

    channel_names = []
    channel_arrays = []
    for frequency_index, frequency_hz in enumerate(frequencies):
        label = f"{frequency_hz:g}hz"
        channel_names.extend(
            [
                f"propagation_time_s_band_{label}",
                f"phase_cos_band_{label}",
                f"phase_sin_band_{label}",
                f"envelope_snr_band_{label}",
                f"valid_mask_band_{label}",
            ]
        )
        channel_arrays.extend(
            [
                np.nan_to_num(propagation_time[..., frequency_index], nan=0.0),
                phase_cos[..., frequency_index],
                phase_sin[..., frequency_index],
                np.log1p(np.maximum(envelope_snr[..., frequency_index], 0.0)),
                valid[..., frequency_index].astype(np.float32),
            ]
        )
    channel_names.extend(GEOMETRY_NAMES)
    channel_arrays.extend([geometry_features[..., index] for index in range(len(GEOMETRY_NAMES))])
    features = np.stack(channel_arrays, axis=-1).astype(np.float32)
    output_path = output_dir / f"features_{model_name}.npz"
    np.savez_compressed(
        output_path,
        features=features,
        channel_names=np.asarray(channel_names, dtype="U64"),
        frequency_hz=frequencies,
        band_edges_hz=band_edges,
        propagation_time_s=propagation_time,
        arrival_absolute_s=arrival_absolute,
        phase_cos=phase_cos,
        phase_sin=phase_sin,
        phase_amplitude=phase_amplitude,
        envelope_snr=envelope_snr,
        valid_mask=valid,
        geometry=geometry_features,
        source_x_m=reference_geometry["source_x_m"].astype(np.float32),
        source_z_m=reference_geometry["source_z_m"].astype(np.float32),
        receiver_x_m=reference_geometry["receiver_x_m"].astype(np.float32),
        receiver_z_m=reference_geometry["receiver_z_m"].astype(np.float32),
        reference_receiver_index=reference_receiver_index.astype(np.int16),
        model_name=np.asarray(model_name),
        model_mat_path=np.asarray(reference_metadata["model_path"]),
        target_sample_rate_hz=np.asarray(args.target_sample_rate_hz, dtype=np.float32),
        minimum_velocity_mps=np.asarray(args.minimum_velocity_mps, dtype=np.float32),
        maximum_velocity_mps=np.asarray(args.maximum_velocity_mps, dtype=np.float32),
        minimum_snr=np.asarray(args.minimum_snr, dtype=np.float32),
        phase_definition=np.asarray("windowed receiver coefficient relative to same-source nearest-offset coefficient"),
        propagation_time_definition=np.asarray("group-envelope peak delay relative to same-source nearest-offset peak"),
    )
    return {
        "model_name": model_name,
        "output_path": str(output_path),
        "feature_shape": "x".join(str(value) for value in features.shape),
        "valid_fraction": float(valid.mean()),
        "minimum_time_s": float(np.nanmin(propagation_time)),
        "maximum_time_s": float(np.nanmax(propagation_time)),
    }


def discover_model_groups(active_root, expected_frequencies):
    groups = []
    for model_dir in sorted((path for path in active_root.iterdir() if path.is_dir()), key=lambda path: natural_sort_key(path.name)):
        paths = []
        found_frequencies = []
        for frequency_dir in sorted((path for path in model_dir.iterdir() if path.is_dir()), key=lambda path: natural_sort_key(path.name)):
            record_path = frequency_dir / "active_source_records.npz"
            if not record_path.exists():
                continue
            with np.load(record_path, allow_pickle=True) as data:
                frequency_hz = float(scalar(data.get("source_frequency_hz"), np.nan))
            if any(math.isclose(frequency_hz, expected, abs_tol=1e-5) for expected in expected_frequencies):
                paths.append(record_path)
                found_frequencies.append(frequency_hz)
        missing = [
            expected for expected in expected_frequencies
            if not any(math.isclose(expected, found, abs_tol=1e-5) for found in found_frequencies)
        ]
        if missing:
            continue
        groups.append((model_dir.name, paths))
    return groups


def parse_frequencies(text):
    values = tuple(float(item.strip()) for item in text.split(",") if item.strip())
    if not values:
        raise argparse.ArgumentTypeError("At least one frequency is required")
    return values


def main():
    parser = argparse.ArgumentParser(
        description="Extract 1000-Hz propagation-time, phase, quality, and geometry inputs."
    )
    parser.add_argument("--active-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frequencies-hz", type=parse_frequencies, default=(4.0, 6.0, 8.0, 10.0, 12.0, 15.0))
    parser.add_argument("--target-sample-rate-hz", type=float, default=1000.0)
    parser.add_argument("--band-half-width-hz", type=float, default=1.0)
    parser.add_argument("--filter-order", type=int, default=4)
    parser.add_argument("--minimum-velocity-mps", type=float, default=80.0)
    parser.add_argument("--maximum-velocity-mps", type=float, default=1200.0)
    parser.add_argument("--minimum-snr", type=float, default=3.0)
    parser.add_argument("--reference-search-half-width-s", type=float, default=0.35)
    parser.add_argument("--arrival-guard-s", type=float, default=0.02)
    parser.add_argument("--phase-window-cycles", type=float, default=3.0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    if args.target_sample_rate_hz <= 2.0 * (max(args.frequencies_hz) + args.band_half_width_hz):
        parser.error("Target sample rate is too low for the requested bands")
    if not 0.0 < args.minimum_velocity_mps < args.maximum_velocity_mps:
        parser.error("Velocity limits must satisfy 0 < minimum < maximum")
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    active_root = args.active_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    groups = discover_model_groups(active_root, args.frequencies_hz)
    if args.limit > 0:
        groups = groups[: args.limit]
    if not groups:
        raise RuntimeError(f"No complete model groups found under {active_root}")

    tasks = [(model_name, paths, output_dir, args) for model_name, paths in groups]
    rows = []
    if args.workers == 1:
        for index, task in enumerate(tasks, start=1):
            row = extract_one_model(*task)
            rows.append(row)
            print(f"[{index}/{len(tasks)}] {row['model_name']}: valid={row['valid_fraction']:.3f}")
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(extract_one_model, *task) for task in tasks]
            for index, future in enumerate(concurrent.futures.as_completed(futures), start=1):
                row = future.result()
                rows.append(row)
                print(f"[{index}/{len(tasks)}] {row['model_name']}: valid={row['valid_fraction']:.3f}")

    rows.sort(key=lambda row: natural_sort_key(row["model_name"]))
    manifest_path = output_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} feature files and {manifest_path}")


if __name__ == "__main__":
    main()
