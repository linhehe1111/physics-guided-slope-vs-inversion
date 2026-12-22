"""Fit frequency-wise physical observation confidence weights on training features."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


PERCENTILES = np.asarray([1, 5, 25, 50, 75, 95, 99], dtype=np.float32)


def sigmoid(values):
    values = np.clip(values, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-values))


def collect_training_observations(feature_paths):
    collected = None
    expected_frequencies = None
    for path in feature_paths:
        with np.load(path, allow_pickle=False) as data:
            required = (
                "propagation_time_s",
                "envelope_snr",
                "valid_mask",
                "geometry",
                "frequency_hz",
            )
            missing = [key for key in required if key not in data]
            if missing:
                raise KeyError(f"{path}: missing fields {missing}")
            travel_time = np.asarray(data["propagation_time_s"], dtype=np.float32)
            snr = np.asarray(data["envelope_snr"], dtype=np.float32)
            valid = np.asarray(data["valid_mask"], dtype=bool)
            geometry = np.asarray(data["geometry"], dtype=np.float32)
            frequencies = np.asarray(data["frequency_hz"], dtype=np.float32)
        if travel_time.ndim != 3 or snr.shape != travel_time.shape or valid.shape != travel_time.shape:
            raise ValueError(f"{path}: inconsistent observation shapes")
        if geometry.shape[:2] != travel_time.shape[:2] or geometry.shape[-1] < 7:
            raise ValueError(f"{path}: incompatible geometry shape {geometry.shape}")
        if expected_frequencies is None:
            expected_frequencies = frequencies
            collected = {index: {name: [] for name in ("snr", "velocity", "reciprocity", "distance", "time")} for index in range(frequencies.size)}
        elif not np.allclose(frequencies, expected_frequencies):
            raise ValueError(f"{path}: inconsistent frequency vector")

        distance = geometry[..., 6]
        reciprocal_valid = valid.transpose(1, 0, 2)
        reciprocal_error = np.abs(travel_time - travel_time.transpose(1, 0, 2))
        for frequency_index in range(frequencies.size):
            time_f = travel_time[..., frequency_index]
            snr_f = snr[..., frequency_index]
            base_mask = (
                valid[..., frequency_index]
                & reciprocal_valid[..., frequency_index]
                & np.isfinite(time_f)
                & np.isfinite(snr_f)
                & (distance > 0.0)
                & (time_f > 0.0)
                & (snr_f > 0.0)
            )
            velocity = np.divide(distance, time_f, out=np.zeros_like(distance), where=time_f > 0.0)
            bucket = collected[frequency_index]
            bucket["snr"].append(snr_f[base_mask])
            bucket["velocity"].append(velocity[base_mask])
            bucket["reciprocity"].append(reciprocal_error[..., frequency_index][base_mask])
            bucket["distance"].append(distance[base_mask])
            bucket["time"].append(time_f[base_mask])

    for bucket in collected.values():
        for name, parts in bucket.items():
            bucket[name] = np.concatenate(parts).astype(np.float32)
    return expected_frequencies, collected


def fit_statistics(frequencies, collected):
    output = {
        "frequency_hz": frequencies.astype(np.float32),
        "percentile_levels": PERCENTILES,
    }
    percentile_tables = {name: [] for name in ("snr", "velocity", "reciprocity")}
    fitted = {name: [] for name in (
        "snr_log_center",
        "snr_log_scale",
        "velocity_lower_mps",
        "velocity_upper_mps",
        "velocity_edge_scale_mps",
        "reciprocity_scale_s",
    )}
    for frequency_index in range(frequencies.size):
        bucket = collected[frequency_index]
        for name in percentile_tables:
            percentile_tables[name].append(np.percentile(bucket[name], PERCENTILES))

        log_snr = np.log1p(bucket["snr"])
        snr_q25, snr_q75 = np.percentile(log_snr, [25, 75])
        velocity_q1, velocity_q5, velocity_q95, velocity_q99 = np.percentile(
            bucket["velocity"], [1, 5, 95, 99]
        )
        reciprocity_q90 = np.percentile(bucket["reciprocity"], 90)
        fitted["snr_log_center"].append(snr_q25)
        fitted["snr_log_scale"].append(max((snr_q75 - snr_q25) / 2.0, 0.1))
        fitted["velocity_lower_mps"].append(velocity_q1)
        fitted["velocity_upper_mps"].append(velocity_q99)
        fitted["velocity_edge_scale_mps"].append(max(velocity_q5 - velocity_q1, velocity_q99 - velocity_q95, 5.0))
        fitted["reciprocity_scale_s"].append(max(reciprocity_q90, 0.005))

    for name, values in percentile_tables.items():
        output[f"{name}_percentiles"] = np.asarray(values, dtype=np.float32)
    for name, values in fitted.items():
        output[name] = np.asarray(values, dtype=np.float32)
    return output


def calculate_numpy_weights(bucket, statistics, frequency_index):
    log_snr = np.log1p(np.maximum(bucket["snr"], 0.0))
    snr_weight = sigmoid(
        (log_snr - statistics["snr_log_center"][frequency_index])
        / statistics["snr_log_scale"][frequency_index]
    )
    velocity = bucket["velocity"]
    scale = statistics["velocity_edge_scale_mps"][frequency_index]
    velocity_weight = sigmoid(
        (velocity - statistics["velocity_lower_mps"][frequency_index]) / scale
    ) * sigmoid(
        (statistics["velocity_upper_mps"][frequency_index] - velocity) / scale
    )
    reciprocity_weight = np.exp(
        -bucket["reciprocity"] / statistics["reciprocity_scale_s"][frequency_index]
    )
    return (snr_weight * velocity_weight * reciprocity_weight).astype(np.float32)


def save_summary(output_dir, frequencies, collected, statistics, weights):
    rows = []
    for index, frequency in enumerate(frequencies):
        rows.append({
            "frequency_hz": float(frequency),
            "observation_count": int(weights[index].size),
            "snr_q25": float(statistics["snr_percentiles"][index, 2]),
            "snr_median": float(statistics["snr_percentiles"][index, 3]),
            "velocity_q01_mps": float(statistics["velocity_lower_mps"][index]),
            "velocity_median_mps": float(statistics["velocity_percentiles"][index, 3]),
            "velocity_q99_mps": float(statistics["velocity_upper_mps"][index]),
            "reciprocity_q90_s": float(statistics["reciprocity_scale_s"][index]),
            "mean_weight": float(weights[index].mean()),
            "weight_above_0_1_fraction": float(np.mean(weights[index] >= 0.1)),
            "weight_above_0_5_fraction": float(np.mean(weights[index] >= 0.5)),
        })
    with (output_dir / "physics_observation_summary.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with (output_dir / "physics_observation_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, ensure_ascii=False, indent=2)


def save_diagnostic_plot(output_dir, frequencies, collected, weights):
    from PIL import Image, ImageDraw, ImageFont

    width, height = 1800, 1200
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    colors = ((31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189), (140, 86, 75))
    panels = (
        ("Envelope SNR (clipped at 50)", "SNR", 0.0, 50.0, lambda index: collected[index]["snr"]),
        ("Apparent velocity (clipped at 1000 m/s)", "Apparent velocity (m/s)", 0.0, 1000.0, lambda index: collected[index]["velocity"]),
        ("Reciprocity error (clipped at 0.1 s)", "|t_sr - t_rs| (s)", 0.0, 0.1, lambda index: collected[index]["reciprocity"]),
        ("Combined physical confidence weight", "Weight", 0.0, 1.0, lambda index: weights[index]),
    )
    margins = (85, 65, 35, 65)
    panel_width, panel_height = 850, 500
    origins = ((35, 45), (915, 45), (35, 625), (915, 625))
    for panel_index, (title, xlabel, minimum, maximum, getter) in enumerate(panels):
        origin_x, origin_y = origins[panel_index]
        left = origin_x + margins[0]
        top = origin_y + margins[1]
        right = origin_x + panel_width - margins[2]
        bottom = origin_y + panel_height - margins[3]
        draw.text((origin_x + 10, origin_y + 10), title, fill="black", font=font)
        draw.line((left, top, left, bottom), fill="black", width=2)
        draw.line((left, bottom, right, bottom), fill="black", width=2)
        histograms = []
        maximum_density = 0.0
        edges = np.linspace(minimum, maximum, 81)
        for frequency_index in range(frequencies.size):
            values = np.clip(getter(frequency_index), minimum, maximum)
            histogram, _ = np.histogram(values, bins=edges, density=True)
            histograms.append(histogram)
            maximum_density = max(maximum_density, float(histogram.max()))
        maximum_density = max(maximum_density, 1e-12)
        for frequency_index, histogram in enumerate(histograms):
            points = []
            for bin_index, density in enumerate(histogram):
                x = left + (bin_index + 0.5) / histogram.size * (right - left)
                y = bottom - float(density) / maximum_density * (bottom - top)
                points.append((x, y))
            draw.line(points, fill=colors[frequency_index % len(colors)], width=3)
        for fraction in np.linspace(0.0, 1.0, 6):
            x = left + fraction * (right - left)
            value = minimum + fraction * (maximum - minimum)
            draw.line((x, bottom, x, bottom + 6), fill="black")
            draw.text((x - 15, bottom + 10), f"{value:g}", fill="black", font=font)
        draw.text(((left + right) / 2 - 50, bottom + 35), xlabel, fill="black", font=font)
        draw.text((left - 55, top - 5), "relative", fill="black", font=font)
        if panel_index == 0:
            for frequency_index, frequency in enumerate(frequencies):
                legend_x = right - 125
                legend_y = top + 10 + frequency_index * 22
                draw.line((legend_x, legend_y + 6, legend_x + 25, legend_y + 6), fill=colors[frequency_index], width=3)
                draw.text((legend_x + 32, legend_y), f"{frequency:g} Hz", fill="black", font=font)
    image.save(output_dir / "physics_observation_diagnostics.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    feature_paths = sorted(args.feature_dir.glob("features_*.npz"))
    if not feature_paths:
        raise FileNotFoundError(f"No features_*.npz files found in {args.feature_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frequencies, collected = collect_training_observations(feature_paths)
    statistics = fit_statistics(frequencies, collected)
    weights = [calculate_numpy_weights(collected[index], statistics, index) for index in range(frequencies.size)]
    np.savez_compressed(args.output_dir / "physics_observation_statistics.npz", **statistics)
    save_summary(args.output_dir, frequencies, collected, statistics, weights)
    save_diagnostic_plot(args.output_dir, frequencies, collected, weights)
    print(f"Processed {len(feature_paths)} training feature files")
    print(f"Saved physics observation statistics to: {args.output_dir}")


if __name__ == "__main__":
    main()
