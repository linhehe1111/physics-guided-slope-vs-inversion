"""Inspect six-band virtual-source gathers and make constrained travel-time picks."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt


BANDS_HZ = np.asarray(
    [(3.0, 5.0), (5.0, 7.0), (7.0, 9.0), (9.0, 11.0), (11.0, 13.0), (14.0, 16.0)],
    dtype=np.float64,
)
FREQUENCIES_HZ = BANDS_HZ.mean(axis=1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create 42 six-band QC gathers and distance-constrained envelope picks."
    )
    parser.add_argument(
        "--input-npz",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )
    parser.add_argument("--minimum-velocity-mps", type=float, default=80.0)
    parser.add_argument("--maximum-velocity-mps", type=float, default=1200.0)
    parser.add_argument("--minimum-snr", type=float, default=3.0)
    parser.add_argument("--arrival-guard-s", type=float, default=0.02)
    parser.add_argument("--zero-lag-exclusion-s", type=float, default=0.03)
    parser.add_argument("--filter-order", type=int, default=4)
    parser.add_argument("--plot-maximum-time-s", type=float, default=2.5)
    parser.add_argument("--cross-frequency-velocity-factor", type=float, default=2.5)
    parser.add_argument("--continuity-cycle-tolerance", type=float, default=0.5)
    parser.add_argument("--minimum-valid-frequencies", type=int, default=2)
    parser.add_argument("--guided-repick-min-frequency-hz", type=float, default=10.0)
    parser.add_argument("--guided-window-cycles", type=float, default=1.5)
    parser.add_argument("--skip-plots", action="store_true", help="Skip the 42 diagnostic gather plots.")
    return parser.parse_args()


def as_strings(values: np.ndarray) -> list[str]:
    return [str(value) for value in np.asarray(values).tolist()]


def parabolic_peak_time(values: np.ndarray, index: int, dt: float) -> float:
    if index <= 0 or index >= values.size - 1:
        return index * dt
    left, center, right = values[index - 1 : index + 2]
    denominator = left - 2.0 * center + right
    if abs(denominator) < 1e-20:
        offset = 0.0
    else:
        offset = float(np.clip(0.5 * (left - right) / denominator, -1.0, 1.0))
    return (index + offset) * dt


def robust_noise_level(envelope: np.ndarray, usable_noise: np.ndarray) -> float:
    noise_values = envelope[usable_noise]
    if noise_values.size < 32:
        noise_values = envelope
    median = float(np.median(noise_values))
    mad = float(np.median(np.abs(noise_values - median)))
    return median + 1.4826 * mad + 1e-12


def positive_symmetric_records(records: np.ndarray, lag_times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    zero_index = int(np.argmin(np.abs(lag_times)))
    positive = records[..., zero_index:]
    negative_reversed = records[..., : zero_index + 1][..., ::-1]
    sample_count = min(positive.shape[-1], negative_reversed.shape[-1])
    positive = positive[..., :sample_count]
    negative_reversed = negative_reversed[..., :sample_count]
    symmetric = 0.5 * (positive + negative_reversed)
    time_s = np.arange(sample_count, dtype=np.float64) * float(np.median(np.diff(lag_times)))
    return symmetric, time_s


def normalize_rows(values: np.ndarray) -> np.ndarray:
    scale = np.percentile(np.abs(values), 99.0, axis=-1, keepdims=True)
    return values / np.maximum(scale, 1e-12)


def refine_validity(
    propagation_time_s: np.ndarray,
    apparent_velocity_mps: np.ndarray,
    initial_valid_mask: np.ndarray,
    receiver_positions_m: np.ndarray,
    frequencies_hz: np.ndarray,
    velocity_factor: float,
    continuity_cycle_tolerance: float,
    minimum_valid_frequencies: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    source_count, receiver_count, frequency_count = initial_valid_mask.shape
    cross_frequency_ok = np.ones_like(initial_valid_mask, dtype=bool)
    spatial_continuity_ok = np.ones_like(initial_valid_mask, dtype=bool)

    for source_index in range(source_count):
        for receiver_index in range(receiver_count):
            if source_index == receiver_index:
                continue
            usable = initial_valid_mask[source_index, receiver_index]
            usable_velocities = apparent_velocity_mps[source_index, receiver_index, usable]
            if usable_velocities.size < minimum_valid_frequencies:
                cross_frequency_ok[source_index, receiver_index, :] = False
                continue
            median_log_velocity = float(np.median(np.log(np.maximum(usable_velocities, 1e-6))))
            log_difference = np.abs(
                np.log(np.maximum(apparent_velocity_mps[source_index, receiver_index], 1e-6))
                - median_log_velocity
            )
            cross_frequency_ok[source_index, receiver_index] = log_difference <= np.log(velocity_factor)

    candidate_mask = initial_valid_mask & cross_frequency_ok
    for source_index in range(source_count):
        offsets_m = np.abs(receiver_positions_m - receiver_positions_m[source_index])
        ordered_receivers = np.argsort(offsets_m)
        for frequency_index, frequency_hz in enumerate(frequencies_hz):
            previous_time = None
            tolerance_s = continuity_cycle_tolerance / float(frequency_hz)
            for receiver_index in ordered_receivers:
                if receiver_index == source_index or not candidate_mask[source_index, receiver_index, frequency_index]:
                    continue
                current_time = float(propagation_time_s[source_index, receiver_index, frequency_index])
                if previous_time is not None and current_time + tolerance_s < previous_time:
                    spatial_continuity_ok[source_index, receiver_index, frequency_index] = False
                else:
                    previous_time = current_time if previous_time is None else max(previous_time, current_time)

    refined = candidate_mask & spatial_continuity_ok
    for frequency_index in range(frequency_count):
        reciprocal = refined[:, :, frequency_index] & refined[:, :, frequency_index].T
        refined[:, :, frequency_index] = reciprocal
    diagonal = np.arange(source_count)
    refined[diagonal, diagonal, :] = True
    return refined, cross_frequency_ok, spatial_continuity_ok


def guided_high_frequency_repick(
    propagation_time_s: np.ndarray,
    arrival_absolute_s: np.ndarray,
    envelope_snr: np.ndarray,
    apparent_velocity_mps: np.ndarray,
    valid_mask: np.ndarray,
    envelope_by_frequency: list[np.ndarray],
    positive_time_s: np.ndarray,
    receiver_positions_m: np.ndarray,
    frequencies_hz: np.ndarray,
    dt: float,
    minimum_velocity_mps: float,
    maximum_velocity_mps: float,
    minimum_snr: float,
    arrival_guard_s: float,
    zero_lag_exclusion_s: float,
    guided_repick_min_frequency_hz: float,
    guided_window_cycles: float,
) -> np.ndarray:
    source_count = propagation_time_s.shape[0]
    guided_repick_mask = np.zeros_like(valid_mask, dtype=bool)
    low_frequency_indices = np.flatnonzero(frequencies_hz < guided_repick_min_frequency_hz)
    high_frequency_indices = np.flatnonzero(frequencies_hz >= guided_repick_min_frequency_hz)

    for source_index in range(source_count):
        for receiver_index in range(source_index + 1, source_count):
            distance_m = abs(float(receiver_positions_m[receiver_index] - receiver_positions_m[source_index]))
            low_valid = valid_mask[source_index, receiver_index, low_frequency_indices]
            reference_velocities = apparent_velocity_mps[
                source_index, receiver_index, low_frequency_indices[low_valid]
            ]
            if reference_velocities.size < 2:
                continue
            reference_velocity = float(np.median(reference_velocities))
            predicted_time = distance_m / reference_velocity

            for frequency_index in high_frequency_indices:
                frequency_hz = float(frequencies_hz[frequency_index])
                half_width_s = max(guided_window_cycles / frequency_hz, 0.04)
                physical_start = max(
                    zero_lag_exclusion_s,
                    distance_m / maximum_velocity_mps - arrival_guard_s,
                )
                physical_end = min(
                    positive_time_s[-1],
                    distance_m / minimum_velocity_mps + arrival_guard_s,
                )
                search_start = max(physical_start, predicted_time - half_width_s)
                search_end = min(physical_end, predicted_time + half_width_s)
                candidates = np.flatnonzero(
                    (positive_time_s >= search_start) & (positive_time_s <= search_end)
                )
                if candidates.size < 3:
                    continue

                trace_envelope = envelope_by_frequency[frequency_index][source_index, receiver_index]
                peak_index = int(candidates[np.argmax(trace_envelope[candidates])])
                picked_time = parabolic_peak_time(trace_envelope, peak_index, dt)
                noise_mask = (positive_time_s >= zero_lag_exclusion_s) & (
                    (positive_time_s < physical_start - arrival_guard_s)
                    | (positive_time_s > physical_end + arrival_guard_s)
                )
                noise = robust_noise_level(trace_envelope, noise_mask)
                snr = float(trace_envelope[peak_index] / noise)
                apparent_velocity = distance_m / max(picked_time, dt)
                is_valid = bool(
                    np.isfinite(snr)
                    and snr >= minimum_snr
                    and minimum_velocity_mps <= apparent_velocity <= maximum_velocity_mps
                    and peak_index not in (int(candidates[0]), int(candidates[-1]))
                )

                original_valid = bool(valid_mask[source_index, receiver_index, frequency_index])
                original_velocity = float(
                    apparent_velocity_mps[source_index, receiver_index, frequency_index]
                )
                original_mismatch = abs(
                    np.log(max(original_velocity, 1e-6) / max(reference_velocity, 1e-6))
                )
                guided_mismatch = abs(
                    np.log(max(apparent_velocity, 1e-6) / max(reference_velocity, 1e-6))
                )
                should_replace = is_valid and (
                    not original_valid or guided_mismatch + 0.05 < original_mismatch
                )
                if not should_replace:
                    continue

                for first, second in ((source_index, receiver_index), (receiver_index, source_index)):
                    propagation_time_s[first, second, frequency_index] = picked_time
                    arrival_absolute_s[first, second, frequency_index] = picked_time
                    envelope_snr[first, second, frequency_index] = np.nan_to_num(snr, nan=0.0)
                    apparent_velocity_mps[first, second, frequency_index] = apparent_velocity
                    valid_mask[first, second, frequency_index] = is_valid
                    guided_repick_mask[first, second, frequency_index] = True

    return guided_repick_mask


def plot_qc(
    output_path: Path,
    source_name: str,
    source_index: int,
    frequency_hz: float,
    band_hz: tuple[float, float],
    time_s: np.ndarray,
    filtered: np.ndarray,
    envelope: np.ndarray,
    offsets_m: np.ndarray,
    picked_time_s: np.ndarray,
    valid: np.ndarray,
    snr: np.ndarray,
    minimum_velocity_mps: float,
    maximum_velocity_mps: float,
    plot_maximum_time_s: float,
) -> None:
    keep = time_s <= plot_maximum_time_s
    plot_time = time_s[keep]
    wave = normalize_rows(filtered[:, keep])
    env = normalize_rows(envelope[:, keep])
    receiver_axis = np.arange(filtered.shape[0])

    figure, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=160, constrained_layout=True)
    for axis, image, title, cmap in (
        (axes[0], wave, "Symmetric band-passed waveforms", "seismic"),
        (axes[1], env, "Normalized Hilbert envelopes", "magma"),
    ):
        handle = axis.imshow(
            image,
            origin="lower",
            aspect="auto",
            extent=[plot_time[0], plot_time[-1], -0.5, filtered.shape[0] - 0.5],
            cmap=cmap,
            vmin=-1.0 if cmap == "seismic" else 0.0,
            vmax=1.0,
        )
        axis.set_yticks(receiver_axis)
        axis.set_yticklabels([f"R{i + 1}: {offsets_m[i]:.1f} m" for i in receiver_axis])
        axis.set_xlabel("Positive lag (s)")
        axis.set_ylabel("Receiver and source-receiver offset")
        axis.set_title(title)
        figure.colorbar(handle, ax=axis, fraction=0.035, pad=0.02)

        nonzero = offsets_m > 0.0
        fast = offsets_m[nonzero] / maximum_velocity_mps
        slow = offsets_m[nonzero] / minimum_velocity_mps
        axis.scatter(fast, receiver_axis[nonzero], s=20, marker="|", color="cyan", label=f"{maximum_velocity_mps:g} m/s")
        axis.scatter(slow, receiver_axis[nonzero], s=20, marker="|", color="lime", label=f"{minimum_velocity_mps:g} m/s")
        axis.scatter(picked_time_s[valid], receiver_axis[valid], s=34, facecolors="none", edgecolors="yellow", linewidths=1.4, label="valid pick")
        axis.scatter(picked_time_s[~valid], receiver_axis[~valid], s=26, marker="x", color="white", linewidths=1.0, label="invalid pick")
        axis.legend(loc="upper right", fontsize=7)

    snr_text = ", ".join(f"R{i + 1}:{snr[i]:.1f}" for i in receiver_axis)
    figure.suptitle(
        f"Source {source_index + 1}: {source_name} | {frequency_hz:g} Hz "
        f"({band_hz[0]:g}-{band_hz[1]:g} Hz)\nSNR {snr_text}",
        fontsize=11,
    )
    figure.savefig(output_path, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    if not args.input_npz.exists():
        raise FileNotFoundError(args.input_npz)
    if not 0.0 < args.minimum_velocity_mps < args.maximum_velocity_mps:
        raise ValueError("Velocity bounds must satisfy 0 < minimum < maximum")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot_dir = args.output_dir / "plots"
    if not args.skip_plots:
        plot_dir.mkdir(parents=True, exist_ok=True)

    with np.load(args.input_npz, allow_pickle=True) as data:
        records = np.asarray(data["virtual_records"], dtype=np.float64)
        lag_times = np.asarray(data["lag_times"], dtype=np.float64)
        receiver_positions_m = np.asarray(data["receiver_distance_m"], dtype=np.float64)
        virtual_stations = as_strings(data["virtual_stations"])
        receiver_stations = as_strings(data["receiver_stations"])
        station_ids = np.asarray(data["receiver_station_id"], dtype=np.int32)
        elevations_m = np.asarray(data["receiver_elevation_m"], dtype=np.float64)

    if records.shape[:2] != (7, 7):
        raise ValueError(f"Expected virtual_records shape (7, 7, nt), got {records.shape}")
    dt = float(np.median(np.diff(lag_times)))
    sample_rate_hz = 1.0 / dt
    if not np.isclose(sample_rate_hz, 1000.0, rtol=0.0, atol=0.1):
        raise ValueError(f"Expected 1000 Hz input, got {sample_rate_hz:.6f} Hz")

    symmetric_records, positive_time_s = positive_symmetric_records(records, lag_times)
    source_count, receiver_count, _ = symmetric_records.shape
    shape = (source_count, receiver_count, FREQUENCIES_HZ.size)
    propagation_time_s = np.zeros(shape, dtype=np.float32)
    arrival_absolute_s = np.zeros(shape, dtype=np.float32)
    envelope_snr = np.zeros(shape, dtype=np.float32)
    apparent_velocity_mps = np.zeros(shape, dtype=np.float32)
    valid_mask = np.zeros(shape, dtype=bool)
    rows: list[dict[str, object]] = []
    filtered_by_frequency: list[np.ndarray] = []
    envelope_by_frequency: list[np.ndarray] = []

    for frequency_index, ((low_hz, high_hz), frequency_hz) in enumerate(zip(BANDS_HZ, FREQUENCIES_HZ)):
        sos = butter(args.filter_order, [low_hz, high_hz], btype="bandpass", fs=sample_rate_hz, output="sos")
        filtered_cube = sosfiltfilt(sos, symmetric_records, axis=-1)
        envelope_cube = np.abs(hilbert(filtered_cube, axis=-1))
        filtered_by_frequency.append(filtered_cube)
        envelope_by_frequency.append(envelope_cube)

        for source_index in range(source_count):
            offsets_m = np.abs(receiver_positions_m - receiver_positions_m[source_index])
            picked = np.zeros(receiver_count, dtype=np.float64)
            snr_values = np.zeros(receiver_count, dtype=np.float64)
            valid_values = np.zeros(receiver_count, dtype=bool)

            for receiver_index in range(receiver_count):
                distance_m = float(offsets_m[receiver_index])
                if receiver_index == source_index:
                    picked_time = 0.0
                    snr = float("nan")
                    apparent_velocity = 0.0
                    is_valid = True
                else:
                    search_start = max(
                        args.zero_lag_exclusion_s,
                        distance_m / args.maximum_velocity_mps - args.arrival_guard_s,
                    )
                    search_end = min(
                        positive_time_s[-1],
                        distance_m / args.minimum_velocity_mps + args.arrival_guard_s,
                    )
                    candidates = np.flatnonzero(
                        (positive_time_s >= search_start) & (positive_time_s <= search_end)
                    )
                    if candidates.size < 3:
                        picked_time = 0.0
                        snr = 0.0
                        apparent_velocity = 0.0
                        is_valid = False
                    else:
                        trace_envelope = envelope_cube[source_index, receiver_index]
                        peak_index = int(candidates[np.argmax(trace_envelope[candidates])])
                        picked_time = parabolic_peak_time(trace_envelope, peak_index, dt)
                        noise_mask = (positive_time_s >= args.zero_lag_exclusion_s) & (
                            (positive_time_s < search_start - args.arrival_guard_s)
                            | (positive_time_s > search_end + args.arrival_guard_s)
                        )
                        noise = robust_noise_level(trace_envelope, noise_mask)
                        snr = float(trace_envelope[peak_index] / noise)
                        apparent_velocity = distance_m / max(picked_time, dt)
                        is_valid = bool(
                            np.isfinite(snr)
                            and snr >= args.minimum_snr
                            and args.minimum_velocity_mps <= apparent_velocity <= args.maximum_velocity_mps
                            and peak_index not in (int(candidates[0]), int(candidates[-1]))
                        )

                picked[receiver_index] = picked_time
                snr_values[receiver_index] = snr
                valid_values[receiver_index] = is_valid
                propagation_time_s[source_index, receiver_index, frequency_index] = picked_time
                arrival_absolute_s[source_index, receiver_index, frequency_index] = picked_time
                envelope_snr[source_index, receiver_index, frequency_index] = np.nan_to_num(snr, nan=0.0)
                apparent_velocity_mps[source_index, receiver_index, frequency_index] = apparent_velocity
                valid_mask[source_index, receiver_index, frequency_index] = is_valid
                rows.append(
                    {
                        "source_index": source_index + 1,
                        "source_station": virtual_stations[source_index],
                        "receiver_index": receiver_index + 1,
                        "receiver_station": receiver_stations[receiver_index],
                        "source_station_id": int(station_ids[source_index]),
                        "receiver_station_id": int(station_ids[receiver_index]),
                        "frequency_hz": float(frequency_hz),
                        "band_low_hz": float(low_hz),
                        "band_high_hz": float(high_hz),
                        "offset_m": distance_m,
                        "picked_time_s": picked_time,
                        "apparent_velocity_mps": apparent_velocity,
                        "envelope_snr": snr,
                        "valid": int(is_valid),
                    }
                )

    raw_valid_mask = valid_mask.copy()
    guided_repick_mask = guided_high_frequency_repick(
        propagation_time_s,
        arrival_absolute_s,
        envelope_snr,
        apparent_velocity_mps,
        valid_mask,
        envelope_by_frequency,
        positive_time_s,
        receiver_positions_m,
        FREQUENCIES_HZ,
        dt,
        args.minimum_velocity_mps,
        args.maximum_velocity_mps,
        args.minimum_snr,
        args.arrival_guard_s,
        args.zero_lag_exclusion_s,
        args.guided_repick_min_frequency_hz,
        args.guided_window_cycles,
    )
    initial_valid_mask = valid_mask.copy()
    valid_mask, cross_frequency_ok, spatial_continuity_ok = refine_validity(
        propagation_time_s,
        apparent_velocity_mps,
        initial_valid_mask,
        receiver_positions_m,
        FREQUENCIES_HZ,
        args.cross_frequency_velocity_factor,
        args.continuity_cycle_tolerance,
        args.minimum_valid_frequencies,
    )

    if not args.skip_plots:
        for frequency_index, ((low_hz, high_hz), frequency_hz) in enumerate(zip(BANDS_HZ, FREQUENCIES_HZ)):
            for source_index in range(source_count):
                offsets_m = np.abs(receiver_positions_m - receiver_positions_m[source_index])
                output_path = plot_dir / f"source_{source_index + 1:02d}_band_{frequency_hz:g}Hz.png"
                plot_qc(
                    output_path,
                    virtual_stations[source_index],
                    source_index,
                    float(frequency_hz),
                    (float(low_hz), float(high_hz)),
                    positive_time_s,
                    filtered_by_frequency[frequency_index][source_index],
                    envelope_by_frequency[frequency_index][source_index],
                    offsets_m,
                    propagation_time_s[source_index, :, frequency_index],
                    valid_mask[source_index, :, frequency_index],
                    envelope_snr[source_index, :, frequency_index],
                    args.minimum_velocity_mps,
                    args.maximum_velocity_mps,
                    args.plot_maximum_time_s,
                )

    for row in rows:
        source_index = int(row["source_index"]) - 1
        receiver_index = int(row["receiver_index"]) - 1
        frequency_index = int(np.argmin(np.abs(FREQUENCIES_HZ - float(row["frequency_hz"]))))
        row["initial_valid"] = int(initial_valid_mask[source_index, receiver_index, frequency_index])
        row["raw_valid"] = int(raw_valid_mask[source_index, receiver_index, frequency_index])
        row["guided_repick"] = int(guided_repick_mask[source_index, receiver_index, frequency_index])
        row["cross_frequency_consistent"] = int(cross_frequency_ok[source_index, receiver_index, frequency_index])
        row["spatially_continuous"] = int(spatial_continuity_ok[source_index, receiver_index, frequency_index])
        row["valid"] = int(valid_mask[source_index, receiver_index, frequency_index])
        row["picked_time_s"] = float(propagation_time_s[source_index, receiver_index, frequency_index])
        row["apparent_velocity_mps"] = float(apparent_velocity_mps[source_index, receiver_index, frequency_index])
        row["envelope_snr"] = float(envelope_snr[source_index, receiver_index, frequency_index])

    csv_path = args.output_dir / "six_band_pick_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    npz_path = args.output_dir / "six_band_qc_picks.npz"
    np.savez_compressed(
        npz_path,
        propagation_time_s=propagation_time_s,
        arrival_absolute_s=arrival_absolute_s,
        envelope_snr=envelope_snr,
        apparent_velocity_mps=apparent_velocity_mps,
        raw_valid_mask=raw_valid_mask,
        guided_repick_mask=guided_repick_mask,
        initial_valid_mask=initial_valid_mask,
        valid_mask=valid_mask,
        cross_frequency_consistent=cross_frequency_ok,
        spatially_continuous=spatial_continuity_ok,
        frequency_hz=FREQUENCIES_HZ.astype(np.float32),
        band_edges_hz=BANDS_HZ.astype(np.float32),
        receiver_distance_m=receiver_positions_m.astype(np.float32),
        receiver_elevation_m=elevations_m.astype(np.float32),
        receiver_station_id=station_ids,
        virtual_stations=np.asarray(virtual_stations),
        receiver_stations=np.asarray(receiver_stations),
        input_sample_rate_hz=np.asarray(sample_rate_hz, dtype=np.float32),
        minimum_velocity_mps=np.asarray(args.minimum_velocity_mps, dtype=np.float32),
        maximum_velocity_mps=np.asarray(args.maximum_velocity_mps, dtype=np.float32),
        minimum_snr=np.asarray(args.minimum_snr, dtype=np.float32),
        zero_lag_exclusion_s=np.asarray(args.zero_lag_exclusion_s, dtype=np.float32),
        cross_frequency_velocity_factor=np.asarray(args.cross_frequency_velocity_factor, dtype=np.float32),
        continuity_cycle_tolerance=np.asarray(args.continuity_cycle_tolerance, dtype=np.float32),
        minimum_valid_frequencies=np.asarray(args.minimum_valid_frequencies, dtype=np.int16),
        guided_repick_min_frequency_hz=np.asarray(args.guided_repick_min_frequency_hz, dtype=np.float32),
        guided_window_cycles=np.asarray(args.guided_window_cycles, dtype=np.float32),
    )

    off_diagonal = ~np.eye(source_count, dtype=bool)[..., None]
    expanded_off_diagonal = off_diagonal.repeat(FREQUENCIES_HZ.size, axis=2)
    raw_valid_fraction = float(raw_valid_mask[expanded_off_diagonal].mean())
    initial_valid_fraction = float(initial_valid_mask[expanded_off_diagonal].mean())
    valid_fraction = float(valid_mask[expanded_off_diagonal].mean())
    if not args.skip_plots:
        print(f"Saved 42 QC plots under: {plot_dir}")
    print(f"Saved pick table: {csv_path}")
    print(f"Saved QC arrays: {npz_path}")
    print(f"Raw off-diagonal valid fraction: {raw_valid_fraction:.3f}")
    print(f"Post-repick off-diagonal valid fraction: {initial_valid_fraction:.3f}")
    print(f"Refined off-diagonal valid fraction: {valid_fraction:.3f}")


if __name__ == "__main__":
    main()
