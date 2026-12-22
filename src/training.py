"""Dataset, physics-loss, supervised-loss, and training utilities.

Expected data layout:

    DATA_ROOT/train/features/features_vs_model1.npz
    DATA_ROOT/train/labels/vs_model1.mat
    DATA_ROOT/validation/features/features_vs_model2.npz
    DATA_ROOT/validation/labels/vs_model2.mat

V2 feature NPZ files contain ``features`` with shape (7, 7, 40). Labels may
be .mat, .npy or .npz. MAT labels may use the key vs_model, vs or vmodel.
"""

from __future__ import annotations

import csv
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from physics_guidance import SurfaceWaveTravelTime, weighted_physics_loss


def natural_sort_key(value):
    text = str(value)
    parts = []
    token = ""
    is_digit = None
    for char in text:
        char_is_digit = char.isdigit()
        if is_digit is None or char_is_digit == is_digit:
            token += char
        else:
            parts.append(int(token) if is_digit else token.lower())
            token = char
        is_digit = char_is_digit
    if token:
        parts.append(int(token) if is_digit else token.lower())
    return parts


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_feature(path):
    with np.load(path, allow_pickle=True) as data:
        if "features" not in data:
            raise KeyError(f"{path} does not contain 'features'")
        features = np.asarray(data["features"], dtype=np.float32)
    if features.ndim != 3:
        raise ValueError(f"{path}: expected 3D features, got {features.shape}")
    if not np.isfinite(features).all():
        raise ValueError(f"{path}: features contain NaN or Inf")
    return features


def load_physics_observations(path):
    """Load unnormalized propagation observations used by the physics loss."""
    with np.load(path, allow_pickle=True) as data:
        required = ("propagation_time_s", "envelope_snr", "valid_mask", "geometry", "frequency_hz")
        missing = [key for key in required if key not in data]
        if missing:
            return None
        result = {
            "propagation_time": np.asarray(data["propagation_time_s"], dtype=np.float32),
            "snr": np.asarray(data["envelope_snr"], dtype=np.float32),
            "observation_mask": np.asarray(data["valid_mask"], dtype=bool),
            "geometry": np.asarray(data["geometry"], dtype=np.float32),
            "frequencies": np.asarray(data["frequency_hz"], dtype=np.float32),
            "phase_cos": np.asarray(data["phase_cos"], dtype=np.float32)
            if "phase_cos" in data else None,
            "phase_sin": np.asarray(data["phase_sin"], dtype=np.float32)
            if "phase_sin" in data else None,
            "phase_amplitude": np.asarray(data["phase_amplitude"], dtype=np.float32)
            if "phase_amplitude" in data else None,
            "reference_receiver_index": np.asarray(data["reference_receiver_index"], dtype=np.int64)
            if "reference_receiver_index" in data else None,
        }
    expected = result["propagation_time"].shape
    if result["snr"].shape != expected or result["observation_mask"].shape != expected:
        raise ValueError(f"{path}: inconsistent physical observation shapes")
    if result["geometry"].shape[:2] != expected[:2] or result["geometry"].shape[-1] < 7:
        raise ValueError(f"{path}: geometry is incompatible with propagation observations")
    for key in ("phase_cos", "phase_sin", "phase_amplitude"):
        if result[key] is not None and result[key].shape != expected:
            raise ValueError(f"{path}: {key} is incompatible with propagation observations")
    if result["reference_receiver_index"] is not None and result["reference_receiver_index"].shape != (
        expected[0], expected[2]
    ):
        raise ValueError(f"{path}: reference_receiver_index has an incompatible shape")
    return result


def load_physics_weight_statistics(path):
    """Load frequency-wise observation-quality statistics fitted on training data."""
    with np.load(path, allow_pickle=False) as data:
        required = (
            "frequency_hz",
            "snr_log_center",
            "snr_log_scale",
            "velocity_lower_mps",
            "velocity_upper_mps",
            "velocity_edge_scale_mps",
            "reciprocity_scale_s",
        )
        missing = [key for key in required if key not in data]
        if missing:
            raise KeyError(f"{path}: missing physics-weight statistics: {missing}")
        return {key: np.asarray(data[key], dtype=np.float32) for key in required}


def calculate_physics_observation_weights(
    propagation_time,
    snr,
    observation_mask,
    geometry,
    frequencies,
    statistics,
):
    """Return soft confidence weights for batched source-receiver-frequency observations."""
    if propagation_time.ndim != 4:
        raise ValueError("propagation_time must have shape (batch, source, receiver, frequency)")
    if snr.shape != propagation_time.shape or observation_mask.shape != propagation_time.shape:
        raise ValueError("snr and observation_mask must match propagation_time")
    if geometry.ndim != 4 or geometry.shape[:3] != propagation_time.shape[:3]:
        raise ValueError("geometry must have shape (batch, source, receiver, channels)")

    device = propagation_time.device
    dtype = propagation_time.dtype
    statistic_frequencies = torch.as_tensor(statistics["frequency_hz"], device=device, dtype=dtype)
    if frequencies.ndim == 1:
        frequencies = frequencies.unsqueeze(0).expand(propagation_time.shape[0], -1)
    if frequencies.shape != (propagation_time.shape[0], propagation_time.shape[-1]):
        raise ValueError("frequencies must have shape (batch, frequency) or (frequency,)")
    if not torch.allclose(frequencies, statistic_frequencies.unsqueeze(0).expand_as(frequencies), atol=1e-4):
        raise ValueError("observation frequencies do not match the fitted physics statistics")

    def parameter(name):
        values = torch.as_tensor(statistics[name], device=device, dtype=dtype)
        return values.view(1, 1, 1, -1)

    distance = geometry[..., 6].unsqueeze(-1)
    safe_time = propagation_time.clamp_min(torch.finfo(dtype).eps)
    apparent_velocity = distance / safe_time
    reciprocal_time = propagation_time.transpose(1, 2)
    reciprocal_mask = observation_mask.transpose(1, 2)
    reciprocity_error = torch.abs(propagation_time - reciprocal_time)

    hard_mask = (
        observation_mask.bool()
        & reciprocal_mask.bool()
        & torch.isfinite(propagation_time)
        & torch.isfinite(snr)
        & (distance > 0.0)
        & (propagation_time > 0.0)
        & (snr > 0.0)
    )
    log_snr = torch.log1p(snr.clamp_min(0.0))
    snr_weight = torch.sigmoid(
        (log_snr - parameter("snr_log_center")) / parameter("snr_log_scale").clamp_min(1e-4)
    )
    velocity_scale = parameter("velocity_edge_scale_mps").clamp_min(1.0)
    velocity_weight = torch.sigmoid(
        (apparent_velocity - parameter("velocity_lower_mps")) / velocity_scale
    ) * torch.sigmoid(
        (parameter("velocity_upper_mps") - apparent_velocity) / velocity_scale
    )
    reciprocity_weight = torch.exp(
        -reciprocity_error / parameter("reciprocity_scale_s").clamp_min(1e-4)
    )
    return hard_mask.to(dtype) * snr_weight * velocity_weight * reciprocity_weight


def gather_travel_time_at_stations(travel_time_fields, x_m, z_m, grid_dx_m, grid_dz_m):
    """Nearest-grid sampling for fields shaped (batch, source, frequency, z, x)."""
    batch_size, source_count, frequency_count, nz, nx = travel_time_fields.shape
    x_index = torch.round(x_m / float(grid_dx_m)).long().clamp(0, nx - 1)
    z_index = torch.round(z_m / float(grid_dz_m)).long().clamp(0, nz - 1)
    linear_index = z_index * nx + x_index
    receiver_count = linear_index.shape[-1]
    flattened = travel_time_fields.reshape(batch_size, source_count, frequency_count, nz * nx)
    gather_index = linear_index.unsqueeze(2).expand(-1, -1, frequency_count, -1)
    sampled = torch.gather(flattened, 3, gather_index)
    return sampled.permute(0, 1, 3, 2).contiguous().reshape(
        batch_size, source_count, receiver_count, frequency_count
    )


def phase_group_delay_loss(output, batch, args, statistics):
    """Couple adjacent-frequency circular phase differences to predicted group travel time."""
    travel_time_fields = output["travel_time_fields"]
    device = travel_time_fields.device
    observed_time = batch["propagation_time"].to(device, non_blocking=True)
    observation_snr = batch["observation_snr"].to(device, non_blocking=True)
    observation_mask = batch["observation_mask"].to(device, non_blocking=True)
    geometry = batch["geometry"].to(device, non_blocking=True)
    frequencies = batch["frequencies"].to(device, non_blocking=True)
    phase_cos = batch["phase_cos"].to(device, non_blocking=True)
    phase_sin = batch["phase_sin"].to(device, non_blocking=True)
    phase_amplitude = batch["phase_amplitude"].to(device, non_blocking=True)
    reference_index = batch["reference_receiver_index"].to(device, non_blocking=True)
    if travel_time_fields.shape[2] < 2:
        zero = travel_time_fields.sum() * 0.0
        return zero, zero.detach()

    confidence = calculate_physics_observation_weights(
        observed_time, observation_snr, observation_mask, geometry, frequencies, statistics
    )
    receiver_time = gather_travel_time_at_stations(
        travel_time_fields, geometry[..., 2], geometry[..., 3], args.grid_dx, args.grid_dz
    )
    receiver_time_bsfr = receiver_time.permute(0, 1, 3, 2)
    reference_index = reference_index.clamp(0, receiver_time.shape[2] - 1)
    reference_time = torch.gather(receiver_time_bsfr, 3, reference_index.unsqueeze(-1))
    relative_time = receiver_time - reference_time.permute(0, 1, 3, 2)

    phase_norm = torch.sqrt(phase_cos.square() + phase_sin.square()).clamp_min(1e-6)
    unit_cos = phase_cos / phase_norm
    unit_sin = phase_sin / phase_norm
    observed_delta_cos = unit_cos[..., 1:] * unit_cos[..., :-1] + unit_sin[..., 1:] * unit_sin[..., :-1]
    observed_delta_sin = unit_sin[..., 1:] * unit_cos[..., :-1] - unit_cos[..., 1:] * unit_sin[..., :-1]

    delta_omega = 2.0 * math.pi * (frequencies[:, 1:] - frequencies[:, :-1])
    group_time = 0.5 * (relative_time[..., 1:] + relative_time[..., :-1])
    predicted_delta_phase = args.phase_sign * delta_omega[:, None, None, :] * group_time
    similarity = (
        observed_delta_cos * torch.cos(predicted_delta_phase)
        + observed_delta_sin * torch.sin(predicted_delta_phase)
    )

    pair_confidence = torch.sqrt(confidence[..., 1:] * confidence[..., :-1])
    if args.phase_pair_weights:
        configured_pair_weights = [
            float(value.strip()) for value in args.phase_pair_weights.split(",") if value.strip()
        ]
        if len(configured_pair_weights) != travel_time_fields.shape[2] - 1:
            raise ValueError(
                f"Expected {travel_time_fields.shape[2] - 1} phase-pair weights, "
                f"got {len(configured_pair_weights)}"
            )
        frequency_pair_weight = travel_time_fields.new_tensor(configured_pair_weights).view(
            1, 1, 1, -1
        )
        pair_confidence = pair_confidence * frequency_pair_weight
    pair_amplitude = torch.sqrt(
        phase_amplitude[..., 1:].clamp_min(0.0) * phase_amplitude[..., :-1].clamp_min(0.0)
    )
    amplitude_scale = pair_amplitude.amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6)
    amplitude_weight = torch.sqrt((pair_amplitude / amplitude_scale).clamp(0.0, 1.0))
    finite = (
        torch.isfinite(observed_delta_cos)
        & torch.isfinite(observed_delta_sin)
        & torch.isfinite(pair_amplitude)
    )
    weight = pair_confidence * amplitude_weight * finite.to(pair_confidence.dtype)
    loss = ((1.0 - similarity) * weight).sum() / weight.sum().clamp_min(1.0)
    return loss, weight.mean().detach()


def eikonal_auxiliary_loss(output, batch, surface_context, args, statistics):
    """Directly couple predicted travel-time fields and Vs through the eikonal equation."""
    if not isinstance(output, dict) or "travel_time_fields" not in output:
        raise ValueError("Eikonal guidance requires model output['travel_time_fields']")
    travel_time_fields = output["travel_time_fields"]
    predicted_vs = output.get("velocity_vs")
    if predicted_vs is None:
        raise ValueError("Eikonal guidance requires model output['velocity_vs'] in m/s")
    observed_time = batch["propagation_time"].to(travel_time_fields.device, non_blocking=True)
    observation_snr = batch["observation_snr"].to(travel_time_fields.device, non_blocking=True)
    observation_mask = batch["observation_mask"].to(travel_time_fields.device, non_blocking=True)
    geometry = batch["geometry"].to(travel_time_fields.device, non_blocking=True)
    frequencies = batch["frequencies"].to(travel_time_fields.device, non_blocking=True)
    confidence = calculate_physics_observation_weights(
        observed_time, observation_snr, observation_mask, geometry, frequencies, statistics
    )

    receiver_time = gather_travel_time_at_stations(
        travel_time_fields, geometry[..., 2], geometry[..., 3], args.grid_dx, args.grid_dz
    )
    normalized_error = F.smooth_l1_loss(
        receiver_time / args.travel_time_scale_s,
        observed_time / args.travel_time_scale_s,
        beta=0.05,
        reduction="none",
    )
    receiver_loss = (normalized_error * confidence).sum() / confidence.sum().clamp_min(1.0)

    source_time = gather_travel_time_at_stations(
        travel_time_fields,
        geometry[:, :, :1, 0],
        geometry[:, :, :1, 1],
        args.grid_dx,
        args.grid_dz,
    )
    source_loss = F.smooth_l1_loss(
        source_time / args.travel_time_scale_s,
        torch.zeros_like(source_time),
        beta=0.02,
    )

    dt_dx = (travel_time_fields[..., 2:] - travel_time_fields[..., :-2]) / (2.0 * args.grid_dx)
    dt_dz = (travel_time_fields[..., 2:, :] - travel_time_fields[..., :-2, :]) / (2.0 * args.grid_dz)
    dt_dx = dt_dx[..., 1:-1, :]
    dt_dz = dt_dz[..., :, 1:-1]
    gradient_magnitude = torch.sqrt(dt_dx.square() + dt_dz.square() + 1e-12)
    interior_vs = predicted_vs[..., 1:-1, 1:-1].clamp_min(args.physics_minimum_vs)
    rayleigh_factors = output.get("rayleigh_factors")
    if rayleigh_factors is None:
        rayleigh_factors = travel_time_fields.new_full(
            (travel_time_fields.shape[2],), args.physics_rayleigh_factor
        )
    if args.eikonal_use_depth_kernel:
        depth_m = torch.clamp(surface_context[:, :1], min=0.0) * (
            predicted_vs.shape[-2] - 1
        ) * args.grid_dz
        solid_full = surface_context[:, 1:2] > 0.5
        penetration_depth = (
            args.eikonal_reference_velocity_mps
            / frequencies[:, None, :, None, None].clamp_min(1.0)
            * args.eikonal_depth_fraction
        )
        depth_weights = torch.exp(-depth_m.unsqueeze(2) / penetration_depth.clamp_min(args.grid_dz))
        depth_weights = depth_weights * solid_full.unsqueeze(2).to(depth_weights.dtype)
        weighted_slowness = (
            depth_weights / predicted_vs.unsqueeze(2).clamp_min(args.physics_minimum_vs)
        ).sum(dim=3)
        weight_sum = depth_weights.sum(dim=3).clamp_min(1e-6)
        effective_vs = (weight_sum / weighted_slowness.clamp_min(1e-8)).unsqueeze(3)
        effective_vs = effective_vs.expand(-1, -1, -1, interior_vs.shape[-2], -1)
        propagation_velocity = (
            effective_vs[..., 1:-1] * rayleigh_factors.view(1, 1, -1, 1, 1)
        ).clamp_min(args.physics_minimum_vs)
    else:
        propagation_velocity = (
            interior_vs.unsqueeze(2) * rayleigh_factors.view(1, 1, -1, 1, 1)
        ).clamp_min(args.physics_minimum_vs)
    eikonal_residual = args.eikonal_reference_velocity_mps * (
        gradient_magnitude - propagation_velocity.reciprocal()
    )
    solid = surface_context[:, 1:2, 1:-1, 1:-1] > 0.5
    eikonal_mask = solid.unsqueeze(2).expand_as(eikonal_residual)
    if args.physics_edge_exclusion_threshold_mps > 0.0 and "teacher_velocity_vs" in output:
        teacher_vs = output["teacher_velocity_vs"].detach()
        teacher_dx = F.pad(torch.abs(teacher_vs[..., 1:] - teacher_vs[..., :-1]), (0, 1, 0, 0))
        teacher_dz = F.pad(torch.abs(teacher_vs[:, :, 1:, :] - teacher_vs[:, :, :-1, :]), (0, 0, 0, 1))
        teacher_edge = torch.sqrt(teacher_dx.square() + teacher_dz.square() + 1e-8)
        teacher_edge = teacher_edge >= args.physics_edge_exclusion_threshold_mps
        if args.physics_edge_exclusion_radius > 0:
            kernel_size = 2 * args.physics_edge_exclusion_radius + 1
            teacher_edge = F.max_pool2d(
                teacher_edge.float(), kernel_size=kernel_size, stride=1, padding=args.physics_edge_exclusion_radius
            ) > 0.5
        edge_interior = teacher_edge[..., 1:-1, 1:-1].unsqueeze(2).expand_as(eikonal_residual)
        eikonal_mask = eikonal_mask & ~edge_interior
    eikonal_loss = F.smooth_l1_loss(
        eikonal_residual[eikonal_mask],
        torch.zeros_like(eikonal_residual[eikonal_mask]),
        beta=0.05,
    )
    total = (
        args.receiver_time_weight * receiver_loss
        + args.source_time_weight * source_loss
        + args.eikonal_residual_weight * eikonal_loss
    )
    return total, {
        "receiver_time": receiver_loss.detach(),
        "source_time": source_loss.detach(),
        "eikonal": eikonal_loss.detach(),
        "mean_confidence": confidence.mean().detach(),
    }


def load_label(path):
    path = Path(path)
    if path.suffix.lower() == ".mat":
        try:
            from scipy.io import loadmat
        except ImportError as exc:
            raise ImportError("Loading .mat labels requires scipy") from exc
        data = loadmat(path)
        label = None
        for key in ("vs_model", "vs", "vmodel"):
            if key in data:
                label = data[key]
                break
        if label is None:
            candidates = [
                value
                for key, value in data.items()
                if not key.startswith("__") and isinstance(value, np.ndarray) and value.ndim == 2
            ]
            if len(candidates) == 1:
                label = candidates[0]
        if label is None:
            raise KeyError(f"{path}: no 2D Vs array found")
    elif path.suffix.lower() == ".npy":
        label = np.load(path)
    elif path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=True) as data:
            label = None
            for key in ("vs_model", "vs", "vmodel", "label", "Y"):
                if key in data:
                    label = data[key]
                    break
            if label is None:
                raise KeyError(f"{path}: no Vs array found in NPZ")
    else:
        raise ValueError(f"Unsupported label format: {path}")

    label = np.asarray(label, dtype=np.float32).squeeze()
    if label.ndim != 2:
        raise ValueError(f"{path}: label must be 2D, got {label.shape}")
    if not np.isfinite(label).all() or np.any(label < 0):
        raise ValueError(f"{path}: label must be finite and non-negative")
    return label


def load_surface_z(path, label, output_shape):
    """Load a full surface curve and encode it on the requested output grid."""
    path = Path(path)
    surface_z = None
    if path.suffix.lower() == ".mat":
        try:
            from scipy.io import loadmat
        except ImportError as exc:
            raise ImportError("Loading surface_z from MAT requires scipy") from exc
        data = loadmat(path)
        if "surface_z" in data:
            surface_z = np.asarray(data["surface_z"], dtype=np.float32).reshape(-1)
    if surface_z is None:
        valid = np.asarray(label) > 0
        surface_z = np.full(label.shape[1], label.shape[0], dtype=np.float32)
        for column in range(label.shape[1]):
            rows = np.flatnonzero(valid[:, column])
            if rows.size:
                surface_z[column] = float(rows[0])

    output_nz, output_nx = (int(output_shape[0]), int(output_shape[1]))
    old_x = np.linspace(0.0, 1.0, surface_z.size, dtype=np.float32)
    new_x = np.linspace(0.0, 1.0, output_nx, dtype=np.float32)
    surface_z = np.interp(new_x, old_x, surface_z).astype(np.float32)
    surface_z *= output_nz / max(float(label.shape[0]), 1.0)
    surface_z = np.clip(surface_z, 0.0, float(output_nz))
    depth_grid = np.arange(output_nz, dtype=np.float32)[:, None]
    signed_depth = (depth_grid - surface_z[None, :]) / max(float(output_nz - 1), 1.0)
    solid_mask = depth_grid >= surface_z[None, :]
    context = np.stack((np.clip(signed_depth, -1.0, 1.0), solid_mask.astype(np.float32)), axis=0)
    return surface_z, context.astype(np.float32), solid_mask


def find_label_path(feature_path, label_dir):
    feature_path = Path(feature_path)
    label_dir = Path(label_dir)
    model_name = feature_path.stem
    if model_name.startswith("features_"):
        model_name = model_name[len("features_") :]
    candidates = []
    for suffix in (".mat", ".npy", ".npz"):
        candidates.extend(
            [
                label_dir / f"{model_name}{suffix}",
                label_dir / f"{feature_path.stem}{suffix}",
            ]
        )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    for candidate in label_dir.rglob("*"):
        if candidate.is_file() and candidate.stem in {model_name, feature_path.stem}:
            return candidate
    raise FileNotFoundError(f"No label found for {feature_path.name} under {label_dir}")


def collect_pairs(feature_dir, label_dir, strict=True):
    feature_paths = sorted(Path(feature_dir).glob("features_*.npz"), key=lambda p: natural_sort_key(p.name))
    if not feature_paths:
        raise FileNotFoundError(f"No features_*.npz found under {feature_dir}")
    pairs = []
    for feature_path in feature_paths:
        try:
            label_path = find_label_path(feature_path, label_dir)
        except FileNotFoundError:
            if strict:
                raise
            continue
        pairs.append((feature_path, label_path))
    if not pairs:
        raise FileNotFoundError(f"No feature-label pairs found in {feature_dir} and {label_dir}")
    return pairs


def resize_label(label, output_shape):
    if tuple(label.shape) == tuple(output_shape):
        return label.astype(np.float32, copy=False)
    tensor = torch.from_numpy(label.astype(np.float32))[None, None]
    resized = F.interpolate(tensor, size=tuple(output_shape), mode="bilinear", align_corners=False)
    return resized[0, 0].numpy().astype(np.float32)


def fill_invalid_label(label):
    """Fill air cells for logarithmic targets while keeping a separate mask."""
    label = np.asarray(label, dtype=np.float32)
    valid = label > 0
    if valid.all():
        return label.copy()

    filled = label.copy()
    fallback = float(np.median(label[valid])) if np.any(valid) else 1.0
    row_indices = np.arange(label.shape[0], dtype=np.float32)
    for column in range(label.shape[1]):
        valid_rows = np.flatnonzero(valid[:, column])
        if valid_rows.size == 0:
            filled[:, column] = fallback
        else:
            filled[:, column] = np.interp(
                row_indices,
                valid_rows.astype(np.float32),
                label[valid_rows, column],
            )
    return filled


def resize_valid_mask(mask, output_shape):
    """Resize a subsurface mask with nearest-neighbor interpolation."""
    tensor = torch.from_numpy(mask.astype(np.float32))[None, None]
    resized = F.interpolate(tensor, size=tuple(output_shape), mode="nearest")
    return resized[0, 0].numpy() > 0.5


def prepare_statistics(train_pairs, output_shape, target_mode, stats_path):
    """Compute input normalization and the training-only reference Vs model."""
    first = load_feature(train_pairs[0][0])
    n_channels = first.shape[-1]
    sum_x = np.zeros(n_channels, dtype=np.float64)
    sum_x2 = np.zeros(n_channels, dtype=np.float64)
    count = 0
    labels = []

    for feature_path, label_path in train_pairs:
        features = load_feature(feature_path)
        if features.shape[-1] != n_channels:
            raise ValueError("All feature files must have the same channel count")
        flattened = features.reshape(-1, n_channels).astype(np.float64)
        sum_x += flattened.sum(axis=0)
        sum_x2 += np.square(flattened).sum(axis=0)
        count += flattened.shape[0]
        labels.append(resize_label(fill_invalid_label(load_label(label_path)), output_shape))

    mean = sum_x / max(count, 1)
    variance = np.maximum(sum_x2 / max(count, 1) - np.square(mean), 1e-8)
    std = np.sqrt(variance)
    reference_vs = np.mean(np.stack(labels, axis=0), axis=0).astype(np.float32)
    stats = {
        "input_mean": mean.astype(np.float32),
        "input_std": std.astype(np.float32),
        "reference_vs": reference_vs,
        "target_mode": target_mode,
        "output_shape": tuple(int(x) for x in output_shape),
    }
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        stats_path,
        input_mean=stats["input_mean"],
        input_std=stats["input_std"],
        reference_vs=stats["reference_vs"],
        target_mode=np.asarray(target_mode),
        output_shape=np.asarray(output_shape, dtype=np.int32),
    )
    return stats


def load_statistics(stats_path):
    with np.load(stats_path, allow_pickle=True) as data:
        return {
            "input_mean": np.asarray(data["input_mean"], dtype=np.float32),
            "input_std": np.asarray(data["input_std"], dtype=np.float32),
            "reference_vs": np.asarray(data["reference_vs"], dtype=np.float32),
            "target_mode": str(np.asarray(data["target_mode"]).item()),
            "output_shape": tuple(int(x) for x in np.asarray(data["output_shape"]).reshape(-1)),
        }


class FeatureVsDataset(Dataset):
    def __init__(self, pairs, stats):
        self.pairs = list(pairs)
        self.stats = stats

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        feature_path, label_path = self.pairs[index]
        x = load_feature(feature_path)
        x = (x - self.stats["input_mean"][None, None, :]) / self.stats["input_std"][None, None, :]
        x = np.transpose(x, (2, 0, 1)).copy()

        raw_label = load_label(label_path)
        surface_z, surface_context, surface_mask = load_surface_z(
            label_path, raw_label, self.stats["output_shape"]
        )
        valid_mask = resize_valid_mask(raw_label > 0, self.stats["output_shape"])
        label = resize_label(fill_invalid_label(raw_label), self.stats["output_shape"])
        if self.stats["target_mode"] == "delta_log":
            y = np.log(np.maximum(label, 1e-6) / np.maximum(self.stats["reference_vs"], 1e-6))
        elif self.stats["target_mode"] == "vs":
            y = label
        else:
            raise ValueError(f"Unknown target_mode: {self.stats['target_mode']}")

        physics = load_physics_observations(feature_path)
        if physics is None:
            physics = {
                "propagation_time": np.zeros((x.shape[1], x.shape[2], 1), dtype=np.float32),
                "snr": np.zeros((x.shape[1], x.shape[2], 1), dtype=np.float32),
                "observation_mask": np.zeros((x.shape[1], x.shape[2], 1), dtype=bool),
                "geometry": np.zeros((x.shape[1], x.shape[2], 10), dtype=np.float32),
                "frequencies": np.ones(1, dtype=np.float32),
                "phase_cos": np.ones((x.shape[1], x.shape[2], 1), dtype=np.float32),
                "phase_sin": np.zeros((x.shape[1], x.shape[2], 1), dtype=np.float32),
                "phase_amplitude": np.zeros((x.shape[1], x.shape[2], 1), dtype=np.float32),
                "reference_receiver_index": np.zeros((x.shape[1], 1), dtype=np.int64),
            }

        phase_shape = physics["propagation_time"].shape
        if physics.get("phase_cos") is None:
            physics["phase_cos"] = np.ones(phase_shape, dtype=np.float32)
            physics["phase_sin"] = np.zeros(phase_shape, dtype=np.float32)
            physics["phase_amplitude"] = np.zeros(phase_shape, dtype=np.float32)
        if physics.get("reference_receiver_index") is None:
            physics["reference_receiver_index"] = np.zeros(
                (phase_shape[0], phase_shape[2]), dtype=np.int64
            )

        return {
            "x": torch.from_numpy(x).float(),
            "y": torch.from_numpy(y[None].astype(np.float32)).float(),
            "valid_mask": torch.from_numpy(valid_mask[None]).bool(),
            "surface_z": torch.from_numpy(surface_z).float(),
            "surface_context": torch.from_numpy(surface_context).float(),
            "surface_mask": torch.from_numpy(surface_mask[None]).bool(),
            "propagation_time": torch.from_numpy(physics["propagation_time"]).float(),
            "observation_snr": torch.from_numpy(physics["snr"]).float(),
            "observation_mask": torch.from_numpy(physics["observation_mask"]).bool(),
            "geometry": torch.from_numpy(physics["geometry"]).float(),
            "frequencies": torch.from_numpy(physics["frequencies"]).float(),
            "phase_cos": torch.from_numpy(physics["phase_cos"]).float(),
            "phase_sin": torch.from_numpy(physics["phase_sin"]).float(),
            "phase_amplitude": torch.from_numpy(physics["phase_amplitude"]).float(),
            "reference_receiver_index": torch.from_numpy(physics["reference_receiver_index"]).long(),
            "name": feature_path.stem.replace("features_", ""),
        }


def split_train_validation(pairs, validation_fraction, seed):
    pairs = list(pairs)
    if validation_fraction <= 0 or len(pairs) < 5:
        return pairs, []
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(pairs))
    n_val = max(1, int(round(len(pairs) * validation_fraction)))
    val_indices = set(order[:n_val].tolist())
    train = [pair for i, pair in enumerate(pairs) if i not in val_indices]
    val = [pair for i, pair in enumerate(pairs) if i in val_indices]
    return train, val


def smooth_l1(a, b):
    return F.smooth_l1_loss(a, b, beta=1.0)


def masked_smooth_l1(a, b, mask):
    """Smooth-L1 loss evaluated only where mask is true."""
    if mask is None:
        return smooth_l1(a, b)
    if not torch.any(mask):
        return a.sum() * 0.0
    return smooth_l1(a[mask], b[mask])


def combined_loss(pred, target, mask=None, gradient_weight=0.1):
    value_loss = masked_smooth_l1(pred, target, mask)
    dx_pred = pred[..., 1:] - pred[..., :-1]
    dx_true = target[..., 1:] - target[..., :-1]
    dz_pred = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    dz_true = target[:, :, 1:, :] - target[:, :, :-1, :]
    if mask is None:
        dx_mask = dz_mask = None
    else:
        dx_mask = mask[..., 1:] & mask[..., :-1]
        dz_mask = mask[:, :, 1:, :] & mask[:, :, :-1, :]
    gradient_loss = masked_smooth_l1(dx_pred, dx_true, dx_mask) + masked_smooth_l1(dz_pred, dz_true, dz_mask)
    return value_loss + float(gradient_weight) * gradient_loss, value_loss.detach(), gradient_loss.detach()


def laplacian_map(values):
    kernel = values.new_tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])
    kernel = kernel.view(1, 1, 3, 3)
    return F.conv2d(values, kernel, padding=1)


def build_subsurface_edge_target(true_vs, solid_mask, threshold_mps, surface_exclusion_rows):
    gradient_x = F.pad(torch.abs(true_vs[..., 1:] - true_vs[..., :-1]), (0, 1, 0, 0))
    gradient_z = F.pad(torch.abs(true_vs[:, :, 1:, :] - true_vs[:, :, :-1, :]), (0, 0, 0, 1))
    gradient_magnitude = torch.sqrt(gradient_x.square() + gradient_z.square() + 1e-8)
    edge_target = (gradient_magnitude / max(float(threshold_mps), 1e-6)).clamp(0.0, 1.0)
    eroded_solid = solid_mask.float()
    for _ in range(max(int(surface_exclusion_rows), 0)):
        eroded_solid = -F.max_pool2d(-eroded_solid, kernel_size=3, stride=1, padding=1)
    edge_valid = eroded_solid > 0.5
    return edge_target * edge_valid.to(edge_target.dtype), edge_valid


def model_prediction(output):
    return output["velocity"] if isinstance(output, dict) else output


def enhanced_unet_loss(output, target, mask, args, stats):
    pred = model_prediction(output)
    true_vs = target_to_vs(target, stats)
    pred_vs = target_to_vs(pred, stats)
    background_true_vs = F.avg_pool2d(true_vs, kernel_size=11, stride=1, padding=5)
    interior = F.avg_pool2d(mask.float(), kernel_size=11, stride=1, padding=5) > 0.99
    low_velocity_deficit = F.relu(background_true_vs - true_vs - args.low_velocity_threshold_mps)
    low_velocity_region = mask & interior & (low_velocity_deficit > 0.0)
    deficit_scale = low_velocity_deficit[low_velocity_region].mean().detach().clamp_min(1.0) if torch.any(low_velocity_region) else true_vs.new_tensor(1.0)
    anomaly_weight = 1.0 + args.anomaly_weight * (
        low_velocity_deficit / deficit_scale
    ).clamp(max=5.0)
    pixel_error = F.smooth_l1_loss(pred, target, beta=1.0, reduction="none")
    valid_weight = anomaly_weight * mask.to(pred.dtype)
    value_loss = (pixel_error * valid_weight).sum() / valid_weight.sum().clamp_min(1.0)

    _, _, gradient_loss = combined_loss(pred, target, mask, gradient_weight=1.0)
    lap_pred = laplacian_map(pred)
    lap_true = laplacian_map(target)
    lap_mask = mask.clone()
    lap_mask[..., 0, :] = False
    lap_mask[..., -1, :] = False
    lap_mask[..., :, 0] = False
    lap_mask[..., :, -1] = False
    laplacian_loss = masked_smooth_l1(lap_pred, lap_true, lap_mask)

    multiscale_loss = pred.sum() * 0.0
    for scale, weight in ((2, 0.5), (4, 0.25)):
        pred_scale = F.avg_pool2d(pred, scale, scale)
        target_scale = F.avg_pool2d(target, scale, scale)
        mask_scale = F.avg_pool2d(mask.float(), scale, scale) > 0.99
        multiscale_loss = multiscale_loss + weight * masked_smooth_l1(
            pred_scale, target_scale, mask_scale
        )

    background_loss = pred.sum() * 0.0
    anomaly_loss = pred.sum() * 0.0
    edge_loss = pred.sum() * 0.0
    distillation_loss = pred.sum() * 0.0
    boundary_distillation_loss = pred.sum() * 0.0
    anomaly_distillation_loss = pred.sum() * 0.0
    teacher_supervision_loss = pred.sum() * 0.0
    correction_magnitude_loss = pred.sum() * 0.0
    correction_gradient_loss = pred.sum() * 0.0
    correction_laplacian_loss = pred.sum() * 0.0
    correction_edge_contrast_loss = pred.sum() * 0.0
    if isinstance(output, dict):
        predicted_background_vs = target_to_vs(output["background"], stats)
        predicted_low_velocity_residual = pred_vs - predicted_background_vs
        true_low_velocity_residual = torch.minimum(
            true_vs - background_true_vs,
            torch.zeros_like(true_vs),
        )
        background_loss = masked_smooth_l1(
            predicted_background_vs / args.velocity_loss_scale_mps,
            background_true_vs / args.velocity_loss_scale_mps,
            mask & interior,
        )
        anomaly_supervision_mask = mask & interior
        anomaly_loss = masked_smooth_l1(
            predicted_low_velocity_residual / args.velocity_loss_scale_mps,
            true_low_velocity_residual / args.velocity_loss_scale_mps,
            anomaly_supervision_mask,
        )
        if "edge_logits" in output:
            edge_target, edge_valid = build_subsurface_edge_target(
                true_vs,
                mask,
                args.edge_threshold_mps,
                args.edge_surface_exclusion_rows,
            )
            logits = output["edge_logits"]
            positive_fraction = edge_target[edge_valid].mean().detach().clamp(0.01, 0.5)
            positive_weight = ((1.0 - positive_fraction) / positive_fraction).clamp(max=20.0)
            bce = F.binary_cross_entropy_with_logits(
                logits[edge_valid],
                edge_target[edge_valid],
                pos_weight=positive_weight,
            ) if torch.any(edge_valid) else logits.sum() * 0.0
            probability = torch.sigmoid(logits)
            intersection = (probability * edge_target * edge_valid).sum()
            denominator = ((probability + edge_target) * edge_valid).sum().clamp_min(1.0)
            dice = 1.0 - (2.0 * intersection + 1.0) / (denominator + 1.0)
            edge_loss = bce + args.edge_dice_weight * dice
        if "teacher_velocity" in output:
            teacher_velocity = output["teacher_velocity"].detach()
            distillation_loss = masked_smooth_l1(
                pred,
                teacher_velocity,
                mask,
            )
            teacher_vs = target_to_vs(teacher_velocity, stats)
            teacher_dx = teacher_vs[..., 1:] - teacher_vs[..., :-1]
            teacher_dz = teacher_vs[:, :, 1:, :] - teacher_vs[:, :, :-1, :]
            prediction_dx = pred_vs[..., 1:] - pred_vs[..., :-1]
            prediction_dz = pred_vs[:, :, 1:, :] - pred_vs[:, :, :-1, :]
            edge_dx = (
                torch.abs(teacher_dx) >= args.distillation_edge_threshold_mps
            ) & mask[..., 1:] & mask[..., :-1]
            edge_dz = (
                torch.abs(teacher_dz) >= args.distillation_edge_threshold_mps
            ) & mask[:, :, 1:, :] & mask[:, :, :-1, :]
            boundary_distillation_loss = masked_smooth_l1(
                prediction_dx / args.velocity_loss_scale_mps,
                teacher_dx / args.velocity_loss_scale_mps,
                edge_dx,
            ) + masked_smooth_l1(
                prediction_dz / args.velocity_loss_scale_mps,
                teacher_dz / args.velocity_loss_scale_mps,
                edge_dz,
            )
            teacher_background = F.avg_pool2d(teacher_vs, kernel_size=11, stride=1, padding=5)
            teacher_low_velocity = (
                teacher_vs < teacher_background - args.low_velocity_threshold_mps
            ) & mask & interior
            anomaly_distillation_loss = masked_smooth_l1(
                pred_vs / args.velocity_loss_scale_mps,
                teacher_vs / args.velocity_loss_scale_mps,
                teacher_low_velocity,
            )
        if "teacher_output" in output:
            teacher_supervision_loss, _ = enhanced_unet_loss(
                output["teacher_output"], target, mask, args, stats
            )
        if "background_correction" in output:
            correction = output["background_correction"] / max(
                float(args.correction_regularization_scale), 1e-6
            )
            correction_magnitude_loss = masked_smooth_l1(
                correction, torch.zeros_like(correction), mask
            )
            correction_dx = correction[..., 1:] - correction[..., :-1]
            correction_dz = correction[:, :, 1:, :] - correction[:, :, :-1, :]
            correction_gradient_loss = masked_smooth_l1(
                correction_dx,
                torch.zeros_like(correction_dx),
                mask[..., 1:] & mask[..., :-1],
            ) + masked_smooth_l1(
                correction_dz,
                torch.zeros_like(correction_dz),
                mask[:, :, 1:, :] & mask[:, :, :-1, :],
            )
            correction_laplacian_loss = masked_smooth_l1(
                laplacian_map(correction), torch.zeros_like(correction), lap_mask
            )
            if "correction_edge_mask" in output:
                correction_edge_mask = output["correction_edge_mask"].detach() > 0.5
                correction_edge_dx = (
                    correction_edge_mask[..., 1:] | correction_edge_mask[..., :-1]
                ) & mask[..., 1:] & mask[..., :-1]
                correction_edge_dz = (
                    correction_edge_mask[:, :, 1:, :] | correction_edge_mask[:, :, :-1, :]
                ) & mask[:, :, 1:, :] & mask[:, :, :-1, :]
                if args.correction_edge_contrast_l1:
                    edge_dx_loss = (
                        correction_dx[correction_edge_dx].abs().mean()
                        if torch.any(correction_edge_dx)
                        else correction_dx.sum() * 0.0
                    )
                    edge_dz_loss = (
                        correction_dz[correction_edge_dz].abs().mean()
                        if torch.any(correction_edge_dz)
                        else correction_dz.sum() * 0.0
                    )
                    correction_edge_contrast_loss = edge_dx_loss + edge_dz_loss
                else:
                    correction_edge_contrast_loss = masked_smooth_l1(
                        correction_dx,
                        torch.zeros_like(correction_dx),
                        correction_edge_dx,
                    ) + masked_smooth_l1(
                        correction_dz,
                        torch.zeros_like(correction_dz),
                        correction_edge_dz,
                    )

    total = (
        value_loss
        + args.gradient_weight * gradient_loss
        + args.laplacian_weight * laplacian_loss
        + args.multiscale_weight * multiscale_loss
        + args.background_weight * background_loss
        + getattr(args, "current_anomaly_supervision_scale", 1.0) * args.anomaly_branch_weight * anomaly_loss
        + args.edge_weight * edge_loss
        + getattr(args, "current_distillation_scale", 1.0) * args.distillation_weight * distillation_loss
        + getattr(args, "current_distillation_scale", 1.0)
        * getattr(args, "current_boundary_distillation_scale", 1.0)
        * args.boundary_distillation_weight
        * boundary_distillation_loss
        + getattr(args, "current_distillation_scale", 1.0)
        * getattr(args, "current_anomaly_distillation_scale", 1.0)
        * args.anomaly_distillation_weight
        * anomaly_distillation_loss
        + getattr(args, "current_teacher_supervision_scale", 1.0) * args.teacher_supervision_weight * teacher_supervision_loss
        + args.correction_magnitude_weight * correction_magnitude_loss
        + args.correction_gradient_weight * correction_gradient_loss
        + args.correction_laplacian_weight * correction_laplacian_loss
        + args.correction_edge_contrast_weight * correction_edge_contrast_loss
    )
    components = {
        "value": value_loss.detach(),
        "gradient": gradient_loss.detach(),
        "laplacian": laplacian_loss.detach(),
        "multiscale": multiscale_loss.detach(),
        "background": background_loss.detach(),
        "anomaly": anomaly_loss.detach(),
        "edge": edge_loss.detach(),
        "distillation": distillation_loss.detach(),
        "boundary_distillation": boundary_distillation_loss.detach(),
        "anomaly_distillation": anomaly_distillation_loss.detach(),
        "teacher_supervision": teacher_supervision_loss.detach(),
        "correction_magnitude": correction_magnitude_loss.detach(),
        "correction_gradient": correction_gradient_loss.detach(),
        "correction_laplacian": correction_laplacian_loss.detach(),
        "correction_edge_contrast": correction_edge_contrast_loss.detach(),
    }
    return total, components


def calculate_training_loss(output, target, mask, args, stats):
    if getattr(args, "enhanced_loss", False):
        return enhanced_unet_loss(output, target, mask, args, stats)
    pred = model_prediction(output)
    total, value, gradient = combined_loss(pred, target, mask, args.gradient_weight)
    zero = total.detach() * 0.0
    return total, {
        "value": value,
        "gradient": gradient,
        "laplacian": zero,
        "multiscale": zero,
        "background": zero,
        "anomaly": zero,
        "edge": zero,
        "distillation": zero,
        "boundary_distillation": zero,
        "anomaly_distillation": zero,
        "teacher_supervision": zero,
        "correction_magnitude": zero,
        "correction_gradient": zero,
        "correction_laplacian": zero,
        "correction_edge_contrast": zero,
    }


def target_to_vs(prediction, stats):
    if stats["target_mode"] == "delta_log":
        reference = torch.as_tensor(
            stats["reference_vs"], device=prediction.device, dtype=prediction.dtype
        )[None, None]
        return reference * torch.exp(torch.clamp(prediction, -5.0, 5.0))
    return F.softplus(prediction)


@torch.no_grad()
def evaluate(model, loader, device, stats, args=None):
    model.eval()
    total_loss = 0.0
    total_count = 0
    abs_target = []
    abs_pred = []
    abs_masks = []
    surface_masks = []
    edge_probabilities = []
    names = []
    for batch in loader:
        x = batch["x"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)
        valid_mask = batch["valid_mask"].to(device, non_blocking=True)
        surface_context = batch["surface_context"].to(device, non_blocking=True)
        output = model(x, surface_context)
        pred = model_prediction(output)
        if isinstance(output, dict) and "edge_logits" in output:
            edge_probabilities.append(torch.sigmoid(output["edge_logits"]).detach().cpu().numpy())
        if args is None:
            loss, _, _ = combined_loss(pred, y, valid_mask)
        else:
            loss, _ = calculate_training_loss(output, y, valid_mask, args, stats)
        batch_size = x.shape[0]
        total_loss += float(loss) * batch_size
        total_count += batch_size
        abs_target.append(y.detach().cpu().numpy())
        abs_pred.append(pred.detach().cpu().numpy())
        abs_masks.append(valid_mask.detach().cpu().numpy().astype(bool))
        surface_masks.append(batch["surface_mask"].detach().cpu().numpy().astype(bool))
        names.extend(batch["name"])

    if total_count == 0:
        return {"loss": float("nan")}
    pred_target = np.concatenate(abs_pred, axis=0)
    true_target = np.concatenate(abs_target, axis=0)
    valid_mask = np.concatenate(abs_masks, axis=0)
    surface_mask = np.concatenate(surface_masks, axis=0)
    valid_values = valid_mask.astype(bool)
    target_difference = pred_target[valid_values] - true_target[valid_values]
    result = {
        "loss": total_loss / total_count,
        "target_rmse": float(np.sqrt(np.mean(np.square(target_difference)))) if target_difference.size else float("nan"),
        "target_mae": float(np.mean(np.abs(target_difference))) if target_difference.size else float("nan"),
        "names": names,
        "pred_target": pred_target,
        "true_target": true_target,
        "valid_mask": valid_mask,
        "surface_mask": surface_mask,
    }
    if stats["target_mode"] == "delta_log":
        reference = stats["reference_vs"][None, None]
        pred_vs = reference * np.exp(np.clip(pred_target, -5.0, 5.0))
        true_vs = reference * np.exp(np.clip(true_target, -5.0, 5.0))
        pred_vs = np.where(surface_mask, pred_vs, 0.0)
        true_vs = np.where(valid_mask, true_vs, 0.0)
        vs_difference = pred_vs[valid_values] - true_vs[valid_values]
        result["vs_rmse_mps"] = float(np.sqrt(np.mean(np.square(vs_difference)))) if vs_difference.size else float("nan")
        result["vs_mae_mps"] = float(np.mean(np.abs(vs_difference))) if vs_difference.size else float("nan")
    else:
        pred_vs = np.where(surface_mask, pred_target, 0.0)
        true_vs = np.where(valid_mask, true_target, 0.0)
        result["vs_rmse_mps"] = result["target_rmse"]
        result["vs_mae_mps"] = result["target_mae"]
    result["pred_vs"] = pred_vs
    result["true_vs"] = true_vs
    if edge_probabilities:
        result["pred_edge_probability"] = np.concatenate(edge_probabilities, axis=0)
    true_vs_tensor = torch.from_numpy(true_vs.astype(np.float32))
    valid_tensor = torch.from_numpy(valid_mask.astype(np.float32))
    local_background = F.avg_pool2d(true_vs_tensor, 11, 1, 5).numpy()
    interior = (F.avg_pool2d(valid_tensor, 11, 1, 5).numpy() > 0.99)
    anomaly_region = valid_mask & interior & (true_vs < local_background - 50.0)
    anomaly_difference = pred_vs[anomaly_region] - true_vs[anomaly_region]
    result["low_velocity_anomaly_mae_mps"] = (
        float(np.mean(np.abs(anomaly_difference))) if anomaly_difference.size else float("nan")
    )
    result["low_velocity_anomaly_count"] = int(anomaly_difference.size)
    edge_target, edge_valid = build_subsurface_edge_target(
        true_vs_tensor,
        valid_tensor,
        args.edge_threshold_mps if args is not None else 75.0,
        args.edge_surface_exclusion_rows if args is not None else 3,
    )
    edge_region = (edge_target.numpy() >= 1.0) & edge_valid.numpy()
    edge_difference = pred_vs[edge_region] - true_vs[edge_region]
    result["edge_mae_mps"] = (
        float(np.mean(np.abs(edge_difference))) if edge_difference.size else float("nan")
    )
    result["edge_count"] = int(edge_difference.size)
    return result


def validation_monitor_value(result, args):
    if args.validation_monitor == "vs_mae":
        return float(result["vs_mae_mps"])
    if args.validation_monitor == "vs_rmse":
        return float(result["vs_rmse_mps"])
    if args.validation_monitor == "vs_mae_rmse":
        return float(result["vs_mae_mps"]) + args.validation_rmse_weight * float(
            result["vs_rmse_mps"]
        )
    if args.validation_monitor == "vs_multiobjective":
        return (
            float(result["vs_mae_mps"])
            + args.validation_rmse_weight * float(result["vs_rmse_mps"])
            + args.validation_anomaly_weight * float(result["low_velocity_anomaly_mae_mps"])
            + args.validation_edge_weight * float(result["edge_mae_mps"])
        )
    return float(result["loss"])


def save_predictions(path, result):
    np.savez_compressed(
        path,
        pred_target=result["pred_target"].astype(np.float32),
        true_target=result["true_target"].astype(np.float32),
        pred_vs=result["pred_vs"].astype(np.float32),
        true_vs=result["true_vs"].astype(np.float32),
        valid_mask=result["valid_mask"],
        surface_mask=result["surface_mask"],
        **(
            {"pred_edge_probability": result["pred_edge_probability"].astype(np.float32)}
            if "pred_edge_probability" in result
            else {}
        ),
        model_names=np.asarray(result["names"], dtype="U128"),
    )


def save_training_curves(output_dir, history):
    """Save loss and regression-error curves; skip gracefully if matplotlib is absent."""
    if not history:
        return
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Warning: matplotlib is not installed; training curve image was not saved.")
        return

    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=150)

    axes[0, 0].plot(epochs, [row["train_loss"] for row in history], label="train loss")
    axes[0, 0].plot(epochs, [row["val_loss"] for row in history], label="validation loss")
    axes[0, 0].set_title("Total loss")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    axes[0, 1].plot(epochs, [row["train_value_loss"] for row in history], label="value loss")
    axes[0, 1].plot(epochs, [row["train_gradient_loss"] for row in history], label="gradient loss")
    if "train_physics_loss" in history[0]:
        axes[0, 1].plot(epochs, [row["train_physics_loss"] for row in history], label="physics loss")
    if "train_eikonal_residual_loss" in history[0] and any(
        row["train_eikonal_residual_loss"] > 0.0 for row in history
    ):
        axes[0, 1].plot(
            epochs,
            [row["train_receiver_time_loss"] for row in history],
            label="receiver time",
            linestyle="--",
        )
    if "train_phase_loss" in history[0] and any(row["train_phase_loss"] > 0.0 for row in history):
        axes[0, 1].plot(
            epochs,
            [row["train_phase_loss"] for row in history],
            label="phase group-delay",
            linestyle=":",
        )
        axes[0, 1].plot(
            epochs,
            [row["train_source_time_loss"] for row in history],
            label="source time",
            linestyle="--",
        )
        axes[0, 1].plot(
            epochs,
            [row["train_eikonal_residual_loss"] for row in history],
            label="eikonal residual",
            linestyle="--",
        )
    if "train_laplacian_loss" in history[0]:
        axes[0, 1].plot(epochs, [row["train_laplacian_loss"] for row in history], label="Laplacian")
        axes[0, 1].plot(epochs, [row["train_anomaly_loss"] for row in history], label="anomaly branch")
        axes[0, 1].plot(epochs, [row["train_edge_loss"] for row in history], label="edge auxiliary")
    if "train_distillation_loss" in history[0] and any(
        row["train_distillation_loss"] > 0.0 for row in history
    ):
        axes[0, 1].plot(
            epochs,
            [row["train_distillation_loss"] for row in history],
            label="v3 distillation",
        )
    if "train_boundary_distillation_loss" in history[0] and any(
        row["train_boundary_distillation_loss"] > 0.0 for row in history
    ):
        axes[0, 1].plot(
            epochs,
            [row["train_boundary_distillation_loss"] for row in history],
            label="boundary distillation",
        )
        axes[0, 1].plot(
            epochs,
            [row["train_anomaly_distillation_loss"] for row in history],
            label="anomaly distillation",
        )
    if "train_teacher_supervision_loss" in history[0] and any(
        row["train_teacher_supervision_loss"] > 0.0 for row in history
    ):
        axes[0, 1].plot(
            epochs,
            [row["train_teacher_supervision_loss"] for row in history],
            label="teacher supervision",
        )
    axes[0, 1].set_title("Training loss components")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Loss")
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)

    axes[1, 0].plot(epochs, [row["val_target_rmse"] for row in history], label="target RMSE")
    axes[1, 0].plot(epochs, [row["val_target_mae"] for row in history], label="target MAE")
    axes[1, 0].set_title("Validation target errors")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Error")
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)

    axes[1, 1].plot(epochs, [row["val_vs_rmse_mps"] for row in history], label="Vs RMSE (m/s)")
    axes[1, 1].plot(epochs, [row["val_vs_mae_mps"] for row in history], label="Vs MAE (m/s)")
    axes[1, 1].set_title("Validation Vs errors")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("Error (m/s)")
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(Path(output_dir) / "training_curves.png", bbox_inches="tight")
    plt.close(fig)


def save_mat_predictions(output_dir, result):
    """Save one MATLAB Vs file per predicted test model."""
    try:
        from scipy.io import savemat
    except ImportError as exc:
        raise ImportError("Saving .mat predictions requires scipy") from exc

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for index, model_name in enumerate(result["names"]):
        safe_name = str(model_name).replace("/", "_").replace("\\", "_")
        savemat(
            output_dir / f"{safe_name}.mat",
            {
                "vs_model": result["pred_vs"][index, 0].astype(np.float32),
                "model_name": np.asarray([safe_name], dtype=object),
            },
        )


def run_training(
    model,
    model_name,
    args,
    train_pairs,
    test_pairs,
    output_dir,
    validation_pairs=None,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    start_time = time.perf_counter()

    seed_everything(args.seed)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        device = torch.device("cpu")

    train_pairs_for_stats, _ = split_train_validation(train_pairs, 0.0, args.seed)
    stats_path = output_dir / "normalization.npz"
    stats = prepare_statistics(
        train_pairs_for_stats,
        (args.output_nz, args.output_nx),
        args.target_mode,
        stats_path,
    )
    if validation_pairs is None:
        train_pairs, val_pairs = split_train_validation(train_pairs, args.validation_fraction, args.seed)
    else:
        val_pairs = list(validation_pairs)
        if not val_pairs:
            raise ValueError("Explicit validation set is empty")
    train_dataset = FeatureVsDataset(train_pairs, stats)
    val_dataset = FeatureVsDataset(val_pairs, stats) if val_pairs else None
    test_dataset = FeatureVsDataset(test_pairs, stats)

    loader_kwargs = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs) if val_dataset else None
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)

    model = model.to(device)
    if args.initial_checkpoint is not None:
        if not args.initial_checkpoint.exists():
            raise FileNotFoundError(f"Initial checkpoint not found: {args.initial_checkpoint}")
        with args.initial_checkpoint.open("rb") as handle:
            initial_checkpoint = torch.load(handle, map_location=device)
        if args.allow_new_checkpoint_parameters:
            incompatible = model.load_state_dict(initial_checkpoint["model_state"], strict=False)
            if incompatible.unexpected_keys:
                raise RuntimeError(
                    f"Initial checkpoint contains unexpected parameters: {incompatible.unexpected_keys}"
                )
            print(f"New parameters initialized outside the checkpoint: {incompatible.missing_keys}")
        else:
            model.load_state_dict(initial_checkpoint["model_state"], strict=True)
        print(
            f"Loaded initial checkpoint from {args.initial_checkpoint} "
            f"(source epoch {initial_checkpoint.get('epoch', 'unknown')})."
        )
    eikonal_statistics = None
    if args.eikonal_weight > 0.0 or args.phase_weight > 0.0:
        eikonal_statistics = load_physics_weight_statistics(args.physics_statistics)
    physics_operator = SurfaceWaveTravelTime(
        path_samples=args.physics_path_samples,
        depth_samples=args.physics_depth_samples,
        reference_velocity_mps=args.physics_reference_velocity,
        depth_fraction=args.physics_depth_fraction,
        rayleigh_factor=args.physics_rayleigh_factor,
        minimum_vs_mps=args.physics_minimum_vs,
        grid_dx_m=args.grid_dx,
        grid_dz_m=args.grid_dz,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=max(2, args.lr_patience), min_lr=1e-7
    )
    best_metric = float("inf")
    epochs_without_improvement = 0
    history = []
    selection_reference_anomaly = None
    selection_reference_edge = None
    if args.select_initial_checkpoint:
        if val_loader is None:
            raise ValueError("--select-initial-checkpoint requires a validation split")
        initial_result = evaluate(model, val_loader, device, stats, args)
        best_metric = validation_monitor_value(initial_result, args)
        selection_reference_anomaly = float(initial_result["low_velocity_anomaly_mae_mps"])
        selection_reference_edge = float(initial_result["edge_mae_mps"])
        initial_best = {
            "model_name": model_name,
            "model_state": model.state_dict(),
            "stats_path": str(stats_path),
            "epoch": 0,
            "source_checkpoint": str(args.initial_checkpoint),
        }
        with (output_dir / "best_model.pt").open("wb") as handle:
            torch.save(initial_best, handle)
        print(f"Initial checkpoint validation monitor: {best_metric:.6g}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        supervised_pretraining = epoch <= args.supervised_pretrain_epochs
        local_refinement = (
            args.local_refinement_start_epoch > 0
            and epoch >= args.local_refinement_start_epoch
        )
        args.current_distillation_scale = 0.0 if supervised_pretraining else 1.0
        args.current_anomaly_supervision_scale = (
            args.local_refinement_anomaly_scale if local_refinement else 1.0
        )
        args.current_boundary_distillation_scale = (
            args.local_refinement_boundary_distillation_scale if local_refinement else 1.0
        )
        args.current_anomaly_distillation_scale = (
            args.local_refinement_anomaly_distillation_scale if local_refinement else 1.0
        )
        current_physics_scale = args.local_refinement_physics_scale if local_refinement else 1.0
        args.current_teacher_supervision_scale = (
            0.0
            if args.freeze_teacher_after_pretrain and not supervised_pretraining
            else 1.0
        )
        if epoch == args.supervised_pretrain_epochs + 1 and args.post_pretrain_learning_rate > 0.0:
            for parameter_group in optimizer.param_groups:
                parameter_group["lr"] = args.post_pretrain_learning_rate
            if args.reset_scheduler_after_pretrain:
                scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer,
                    mode="min",
                    factor=0.5,
                    patience=max(2, args.lr_patience),
                    min_lr=1e-7,
                )
        if local_refinement and epoch == args.local_refinement_start_epoch:
            if args.local_refinement_learning_rate > 0.0:
                for parameter_group in optimizer.param_groups:
                    parameter_group["lr"] = args.local_refinement_learning_rate
            if args.reset_scheduler_at_local_refinement:
                scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer,
                    mode="min",
                    factor=0.5,
                    patience=max(2, args.lr_patience),
                    min_lr=1e-7,
                )
        running = {
            "loss": 0.0,
            "value": 0.0,
            "gradient": 0.0,
            "laplacian": 0.0,
            "multiscale": 0.0,
            "background": 0.0,
            "anomaly": 0.0,
            "edge": 0.0,
            "distillation": 0.0,
            "boundary_distillation": 0.0,
            "anomaly_distillation": 0.0,
            "teacher_supervision": 0.0,
            "correction_magnitude": 0.0,
            "correction_gradient": 0.0,
            "correction_laplacian": 0.0,
            "correction_edge_contrast": 0.0,
            "physics": 0.0,
            "receiver_time": 0.0,
            "source_time": 0.0,
            "eikonal": 0.0,
            "confidence": 0.0,
            "phase": 0.0,
            "phase_confidence": 0.0,
            "count": 0,
        }
        physics_epoch = max(epoch - args.supervised_pretrain_epochs, 0)
        head_only = (
            not supervised_pretraining
            and args.eikonal_weight > 0.0
            and physics_epoch <= args.physics_head_only_epochs
        )
        if args.eikonal_weight > 0.0:
            for parameter_name, parameter in model.named_parameters():
                if parameter_name.startswith("teacher."):
                    teacher_trainable = args.train_teacher_from_scratch and not (
                        args.freeze_teacher_after_pretrain and not supervised_pretraining
                    )
                    parameter.requires_grad_(teacher_trainable)
                    continue
                if args.freeze_anomaly_head and parameter_name.startswith("student.anomaly_head"):
                    parameter.requires_grad_(False)
                    continue
                if args.freeze_velocity_backbone:
                    permitted = (
                        "travel_time_head" in parameter_name
                        or parameter_name.startswith("background_correction_head")
                    )
                    parameter.requires_grad_(permitted)
                    continue
                is_physics_head = "travel_time_head" in parameter_name or parameter_name.endswith("rayleigh_factor_logits")
                if args.freeze_rayleigh_factors and parameter_name.endswith("rayleigh_factor_logits"):
                    is_physics_head = False
                parameter.requires_grad_(is_physics_head if head_only else True)
                if args.freeze_rayleigh_factors and parameter_name.endswith("rayleigh_factor_logits"):
                    parameter.requires_grad_(False)
        if (
            args.freeze_teacher_after_pretrain
            and not supervised_pretraining
            and hasattr(model, "teacher")
        ):
            model.teacher.requires_grad_(False)
            model.teacher.eval()
            if physics_epoch == 1 and head_only:
                for parameter_group in optimizer.param_groups:
                    parameter_group["lr"] = args.physics_head_learning_rate
            elif (
                args.physics_head_only_epochs > 0
                and physics_epoch == args.physics_head_only_epochs + 1
                and not supervised_pretraining
            ):
                for parameter_group in optimizer.param_groups:
                    parameter_group["lr"] = args.learning_rate
        for batch in train_loader:
            x = batch["x"].to(device, non_blocking=True)
            y = batch["y"].to(device, non_blocking=True)
            valid_mask = batch["valid_mask"].to(device, non_blocking=True)
            surface_context = batch["surface_context"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            output = model(x, surface_context)
            pred = model_prediction(output)
            loss, loss_components = calculate_training_loss(output, y, valid_mask, args, stats)
            physics_loss = pred.sum() * 0.0
            phase_loss = pred.sum() * 0.0
            phase_confidence = pred.detach().sum() * 0.0
            if args.physics_weight > 0.0:
                observed_time = batch["propagation_time"].to(device, non_blocking=True)
                observation_snr = batch["observation_snr"].to(device, non_blocking=True)
                observation_mask = batch["observation_mask"].to(device, non_blocking=True)
                geometry = batch["geometry"].to(device, non_blocking=True)
                frequencies = batch["frequencies"].to(device, non_blocking=True)
                if not torch.any(observation_mask):
                    raise ValueError(
                        "Physics guidance requires v2 feature files containing propagation_time_s, "
                        "envelope_snr, valid_mask, geometry, and frequency_hz"
                    )
                predicted_vs = target_to_vs(pred, stats)
                predicted_vs = torch.where(
                    surface_context[:, 1:2] > 0.5,
                    predicted_vs,
                    torch.full_like(predicted_vs, args.physics_minimum_vs),
                )
                predicted_time = physics_operator(predicted_vs, geometry, frequencies)
                physics_loss = weighted_physics_loss(
                    predicted_time,
                    observed_time,
                    observation_mask,
                    observation_snr,
                )
                warmup = min(1.0, epoch / max(args.physics_warmup_epochs, 1))
                loss = loss + current_physics_scale * args.physics_weight * warmup * physics_loss
            if args.eikonal_weight > 0.0 and not supervised_pretraining:
                if not isinstance(output, dict):
                    raise ValueError("Eikonal guidance requires a dictionary model output")
                physics_prediction = pred
                if args.physics_background_strict and "background" in output:
                    background_vs = target_to_vs(output["background"], stats)
                    smoothing_kernel = max(int(args.physics_background_smoothing_kernel), 1)
                    if smoothing_kernel > 1:
                        if smoothing_kernel % 2 == 0:
                            raise ValueError("--physics-background-smoothing-kernel must be odd")
                        padding = smoothing_kernel // 2
                        background_vs = F.avg_pool2d(
                            F.pad(background_vs, (padding, padding, padding, padding), mode="replicate"),
                            kernel_size=smoothing_kernel,
                            stride=1,
                        )
                    output["velocity_vs"] = background_vs
                elif args.physics_background_only and "background" in output and "anomaly" in output:
                    physics_prediction = output["background"] + output["anomaly"].detach()
                    output["velocity_vs"] = target_to_vs(physics_prediction, stats)
                else:
                    output["velocity_vs"] = target_to_vs(physics_prediction, stats)
                if "teacher_velocity" in output:
                    output["teacher_velocity_vs"] = target_to_vs(output["teacher_velocity"].detach(), stats)
                elif args.physics_edge_from_target:
                    output["teacher_velocity_vs"] = target_to_vs(y.detach(), stats)
                physics_loss, physics_components = eikonal_auxiliary_loss(
                    output, batch, surface_context, args, eikonal_statistics
                )
                warmup = min(1.0, physics_epoch / max(args.physics_warmup_epochs, 1))
                loss = loss + current_physics_scale * args.eikonal_weight * warmup * physics_loss
            phase_active = (
                args.phase_weight > 0.0
                and not supervised_pretraining
                and epoch >= args.phase_start_epoch
            )
            if phase_active:
                if not isinstance(output, dict) or "travel_time_fields" not in output:
                    raise ValueError("Phase guidance requires model output['travel_time_fields']")
                phase_loss, phase_confidence = phase_group_delay_loss(
                    output, batch, args, eikonal_statistics
                )
                phase_epoch = epoch - args.phase_start_epoch + 1
                phase_warmup = min(1.0, phase_epoch / max(args.phase_warmup_epochs, 1))
                phase_scale = args.local_refinement_phase_scale if local_refinement else 1.0
                loss = loss + phase_scale * args.phase_weight * phase_warmup * phase_loss
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            batch_size = x.shape[0]
            running["loss"] += float(loss.detach()) * batch_size
            for component_name in (
                "value", "gradient", "laplacian", "multiscale", "background", "anomaly", "edge",
                "distillation", "boundary_distillation", "anomaly_distillation"
                , "teacher_supervision", "correction_magnitude", "correction_gradient",
                "correction_laplacian"
                , "correction_edge_contrast"
            ):
                running[component_name] += float(loss_components[component_name]) * batch_size
            running["physics"] += float(physics_loss.detach()) * batch_size
            if args.eikonal_weight > 0.0 and not supervised_pretraining:
                running["receiver_time"] += float(physics_components["receiver_time"]) * batch_size
                running["source_time"] += float(physics_components["source_time"]) * batch_size
                running["eikonal"] += float(physics_components["eikonal"]) * batch_size
                running["confidence"] += float(physics_components["mean_confidence"]) * batch_size
            if phase_active:
                running["phase"] += float(phase_loss.detach()) * batch_size
                running["phase_confidence"] += float(phase_confidence) * batch_size
            running["count"] += batch_size

        train_loss = running["loss"] / max(running["count"], 1)
        val_result = evaluate(model, val_loader, device, stats, args) if val_loader else {"loss": train_loss}
        validation_loss = float(val_result["loss"])
        monitor = validation_monitor_value(val_result, args)
        scheduler.step(monitor)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_value_loss": running["value"] / max(running["count"], 1),
            "train_gradient_loss": running["gradient"] / max(running["count"], 1),
            "train_laplacian_loss": running["laplacian"] / max(running["count"], 1),
            "train_multiscale_loss": running["multiscale"] / max(running["count"], 1),
            "train_background_loss": running["background"] / max(running["count"], 1),
            "train_anomaly_loss": running["anomaly"] / max(running["count"], 1),
            "train_edge_loss": running["edge"] / max(running["count"], 1),
            "train_distillation_loss": running["distillation"] / max(running["count"], 1),
            "train_boundary_distillation_loss": running["boundary_distillation"] / max(running["count"], 1),
            "train_anomaly_distillation_loss": running["anomaly_distillation"] / max(running["count"], 1),
            "train_teacher_supervision_loss": running["teacher_supervision"] / max(running["count"], 1),
            "train_correction_magnitude_loss": running["correction_magnitude"] / max(running["count"], 1),
            "train_correction_gradient_loss": running["correction_gradient"] / max(running["count"], 1),
            "train_correction_laplacian_loss": running["correction_laplacian"] / max(running["count"], 1),
            "train_correction_edge_contrast_loss": running["correction_edge_contrast"] / max(running["count"], 1),
            "train_physics_loss": running["physics"] / max(running["count"], 1),
            "train_receiver_time_loss": running["receiver_time"] / max(running["count"], 1),
            "train_source_time_loss": running["source_time"] / max(running["count"], 1),
            "train_eikonal_residual_loss": running["eikonal"] / max(running["count"], 1),
            "train_physics_confidence": running["confidence"] / max(running["count"], 1),
            "train_phase_loss": running["phase"] / max(running["count"], 1),
            "train_phase_confidence": running["phase_confidence"] / max(running["count"], 1),
            "val_loss": validation_loss,
            "val_monitor": monitor,
            "val_target_rmse": val_result.get("target_rmse", float("nan")),
            "val_target_mae": val_result.get("target_mae", float("nan")),
            "val_vs_rmse_mps": val_result.get("vs_rmse_mps", float("nan")),
            "val_vs_mae_mps": val_result.get("vs_mae_mps", float("nan")),
            "val_anomaly_mae_mps": val_result.get("low_velocity_anomaly_mae_mps", float("nan")),
            "val_edge_mae_mps": val_result.get("edge_mae_mps", float("nan")),
            "lr": optimizer.param_groups[0]["lr"],
            "local_refinement": int(local_refinement),
            "physics_scale": current_physics_scale,
            "anomaly_supervision_scale": args.current_anomaly_supervision_scale,
        }
        history.append(row)
        print(
            f"[{model_name}] epoch {epoch:04d} "
            f"train={train_loss:.6g} physics={row['train_physics_loss']:.6g} "
            f"phase={row['train_phase_loss']:.6g} "
            f"val={validation_loss:.6g} monitor={monitor:.6g} lr={row['lr']:.3g}"
        )
        if args.save_pretrain_checkpoint and epoch == args.supervised_pretrain_epochs:
            pretrain_checkpoint = {
                "model_name": model_name,
                "model_state": model.state_dict(),
                "stats_path": str(stats_path),
                "epoch": epoch,
            }
            with (output_dir / "pretrained_stage_model.pt").open("wb") as handle:
                torch.save(pretrain_checkpoint, handle)
        selection_constraints_satisfied = True
        if selection_reference_anomaly is not None and args.selection_anomaly_tolerance_mps >= 0.0:
            selection_constraints_satisfied &= float(val_result["low_velocity_anomaly_mae_mps"]) <= (
                selection_reference_anomaly + args.selection_anomaly_tolerance_mps
            )
        if selection_reference_edge is not None and args.selection_edge_tolerance_mps >= 0.0:
            selection_constraints_satisfied &= float(val_result["edge_mae_mps"]) <= (
                selection_reference_edge + args.selection_edge_tolerance_mps
            )
        minimum_checkpoint_epoch_reached = epoch >= args.checkpoint_min_epoch
        checkpoint_eligible = minimum_checkpoint_epoch_reached and selection_constraints_satisfied
        if checkpoint_eligible and monitor < best_metric:
            best_metric = monitor
            epochs_without_improvement = 0
            checkpoint = {
                "model_name": model_name,
                "model_state": model.state_dict(),
                "stats_path": str(stats_path),
                "epoch": epoch,
            }
            # Opening the file in Python avoids a Windows/PyTorch issue with
            # non-ASCII parent directories such as the Chinese project path.
            with (output_dir / "best_model.pt").open("wb") as handle:
                torch.save(checkpoint, handle)
        elif minimum_checkpoint_epoch_reached:
            epochs_without_improvement += 1
        if minimum_checkpoint_epoch_reached and args.early_stopping_patience > 0 and epochs_without_improvement >= args.early_stopping_patience:
            print(
                f"[{model_name}] early stopping at epoch {epoch}; "
                f"no validation improvement for {args.early_stopping_patience} epochs"
            )
            break

    with (output_dir / "history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0].keys()) if history else ["epoch"])
        writer.writeheader()
        writer.writerows(history)
    save_training_curves(output_dir, history)

    with (output_dir / "best_model.pt").open("rb") as handle:
        best_checkpoint = torch.load(handle, map_location=device)
    model.load_state_dict(best_checkpoint["model_state"])
    test_result = None
    if not args.skip_final_test:
        test_result = evaluate(model, test_loader, device, stats, args)
        save_predictions(output_dir / "test_predictions.npz", test_result)
        save_mat_predictions(output_dir / "predicted_mat", test_result)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    total_time_seconds = time.perf_counter() - start_time
    metrics = {
        "model_name": model_name,
        "device": str(device),
        "train_count": len(train_pairs),
        "validation_count": len(val_pairs),
        "test_count": len(test_pairs),
        "best_epoch": int(best_checkpoint["epoch"]),
        "test_evaluated": test_result is not None,
        "test_loss": test_result["loss"] if test_result is not None else None,
        "test_target_rmse": test_result["target_rmse"] if test_result is not None else None,
        "test_target_mae": test_result["target_mae"] if test_result is not None else None,
        "test_vs_rmse_mps": test_result["vs_rmse_mps"] if test_result is not None else None,
        "test_vs_mae_mps": test_result["vs_mae_mps"] if test_result is not None else None,
        "test_low_velocity_anomaly_mae_mps": test_result["low_velocity_anomaly_mae_mps"] if test_result is not None else None,
        "test_low_velocity_anomaly_count": test_result["low_velocity_anomaly_count"] if test_result is not None else None,
        "test_edge_mae_mps": test_result["edge_mae_mps"] if test_result is not None else None,
        "test_edge_count": test_result["edge_count"] if test_result is not None else None,
        "total_time_seconds": total_time_seconds,
        "total_time_minutes": total_time_seconds / 60.0,
        "physics_weight": args.physics_weight,
        "eikonal_weight": args.eikonal_weight,
        "distillation_weight": args.distillation_weight,
        "physics_background_only": args.physics_background_only,
        "physics_background_strict": args.physics_background_strict,
        "physics_background_smoothing_kernel": args.physics_background_smoothing_kernel,
        "freeze_rayleigh_factors": args.freeze_rayleigh_factors,
        "receiver_time_weight": args.receiver_time_weight,
        "eikonal_residual_weight": args.eikonal_residual_weight,
        "boundary_distillation_weight": args.boundary_distillation_weight,
        "anomaly_distillation_weight": args.anomaly_distillation_weight,
        "physics_edge_exclusion_threshold_mps": args.physics_edge_exclusion_threshold_mps,
        "train_teacher_from_scratch": args.train_teacher_from_scratch,
        "teacher_supervision_weight": args.teacher_supervision_weight,
        "supervised_pretrain_epochs": args.supervised_pretrain_epochs,
        "post_pretrain_learning_rate": args.post_pretrain_learning_rate,
        "freeze_teacher_after_pretrain": args.freeze_teacher_after_pretrain,
        "validation_monitor": args.validation_monitor,
        "validation_rmse_weight": args.validation_rmse_weight,
        "validation_anomaly_weight": args.validation_anomaly_weight,
        "validation_edge_weight": args.validation_edge_weight,
        "checkpoint_min_epoch": args.checkpoint_min_epoch,
        "local_refinement_start_epoch": args.local_refinement_start_epoch,
        "local_refinement_physics_scale": args.local_refinement_physics_scale,
        "local_refinement_anomaly_scale": args.local_refinement_anomaly_scale,
        "phase_weight": args.phase_weight,
        "phase_start_epoch": args.phase_start_epoch,
        "phase_warmup_epochs": args.phase_warmup_epochs,
        "phase_sign": args.phase_sign,
        "local_refinement_phase_scale": args.local_refinement_phase_scale,
        "phase_pair_weights": args.phase_pair_weights,
        "freeze_anomaly_head": args.freeze_anomaly_head,
        "initial_checkpoint": str(args.initial_checkpoint) if args.initial_checkpoint is not None else None,
        "select_initial_checkpoint": args.select_initial_checkpoint,
        "allow_new_checkpoint_parameters": args.allow_new_checkpoint_parameters,
        "freeze_velocity_backbone": args.freeze_velocity_backbone,
        "maximum_log_correction": getattr(args, "maximum_log_correction", None),
        "correction_magnitude_weight": args.correction_magnitude_weight,
        "correction_gradient_weight": args.correction_gradient_weight,
        "correction_laplacian_weight": args.correction_laplacian_weight,
        "correction_edge_contrast_weight": args.correction_edge_contrast_weight,
        "correction_edge_contrast_l1": args.correction_edge_contrast_l1,
        "selection_anomaly_tolerance_mps": args.selection_anomaly_tolerance_mps,
        "selection_edge_tolerance_mps": args.selection_edge_tolerance_mps,
        "physics_enabled": bool(
            args.physics_weight > 0.0 or args.eikonal_weight > 0.0 or args.phase_weight > 0.0
        ),
        "physics_surrogate": (
            "adjacent-frequency circular phase plus auxiliary travel-time fields and eikonal residual"
            if args.phase_weight > 0.0
            else
            "frequency-dependent Rayleigh depth-kernel travel time"
            if args.physics_weight > 0.0
            else "auxiliary travel-time fields with direct eikonal residual"
            if args.eikonal_weight > 0.0
            else None
        ),
    }
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, ensure_ascii=False)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"[{model_name}] total time: {total_time_seconds:.2f} s ({total_time_seconds / 60.0:.2f} min)")
    return metrics


def add_common_arguments(parser):
    parser.add_argument(
        "--all-feature-dir",
        type=Path,
        default=None,
        help="Optional flat v2 feature directory; enables deterministic train/test splitting",
    )
    parser.add_argument(
        "--all-label-dir",
        type=Path,
        default=None,
        help="Label directory paired with --all-feature-dir",
    )
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--train-feature-dir", type=Path, default=None)
    parser.add_argument("--train-label-dir", type=Path, default=None)
    parser.add_argument("--test-feature-dir", type=Path, default=None)
    parser.add_argument("--test-label-dir", type=Path, default=None)
    parser.add_argument("--validation-feature-dir", type=Path, default=None)
    parser.add_argument("--validation-label-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--output-nz", type=int, default=140)
    parser.add_argument("--output-nx", type=int, default=280)
    parser.add_argument("--target-mode", choices=["delta_log", "vs"], default="delta_log")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--gradient-weight", type=float, default=0.1)
    parser.add_argument("--enhanced-loss", action="store_true")
    parser.add_argument("--anomaly-weight", type=float, default=2.0)
    parser.add_argument("--low-velocity-threshold-mps", type=float, default=50.0)
    parser.add_argument("--velocity-loss-scale-mps", type=float, default=300.0)
    parser.add_argument("--laplacian-weight", type=float, default=0.1)
    parser.add_argument("--multiscale-weight", type=float, default=0.5)
    parser.add_argument("--background-weight", type=float, default=0.5)
    parser.add_argument("--anomaly-branch-weight", type=float, default=2.0)
    parser.add_argument("--edge-weight", type=float, default=0.1)
    parser.add_argument("--edge-threshold-mps", type=float, default=75.0)
    parser.add_argument("--edge-surface-exclusion-rows", type=int, default=3)
    parser.add_argument("--edge-dice-weight", type=float, default=0.5)
    parser.add_argument(
        "--physics-weight",
        type=float,
        default=0.0,
        help="Physics loss weight; default 0 disables physics guidance for baseline training",
    )
    parser.add_argument("--physics-warmup-epochs", type=int, default=20)
    parser.add_argument("--eikonal-weight", type=float, default=0.0)
    parser.add_argument("--receiver-time-weight", type=float, default=1.0)
    parser.add_argument("--source-time-weight", type=float, default=0.2)
    parser.add_argument("--eikonal-residual-weight", type=float, default=1.0)
    parser.add_argument("--travel-time-scale-s", type=float, default=2.5)
    parser.add_argument("--eikonal-reference-velocity-mps", type=float, default=300.0)
    parser.add_argument("--eikonal-depth-fraction", type=float, default=0.5)
    parser.add_argument("--eikonal-use-depth-kernel", action="store_true")
    parser.add_argument("--physics-head-only-epochs", type=int, default=0)
    parser.add_argument("--physics-head-learning-rate", type=float, default=3e-4)
    parser.add_argument("--checkpoint-min-epoch", type=int, default=1)
    parser.add_argument("--freeze-rayleigh-factors", action="store_true")
    parser.add_argument("--physics-background-only", action="store_true")
    parser.add_argument("--physics-background-strict", action="store_true")
    parser.add_argument("--physics-background-smoothing-kernel", type=int, default=1)
    parser.add_argument("--distillation-weight", type=float, default=0.0)
    parser.add_argument("--boundary-distillation-weight", type=float, default=0.0)
    parser.add_argument("--anomaly-distillation-weight", type=float, default=0.0)
    parser.add_argument("--distillation-edge-threshold-mps", type=float, default=75.0)
    parser.add_argument("--physics-edge-exclusion-threshold-mps", type=float, default=0.0)
    parser.add_argument("--physics-edge-exclusion-radius", type=int, default=1)
    parser.add_argument("--physics-edge-from-target", action="store_true")
    parser.add_argument("--train-teacher-from-scratch", action="store_true")
    parser.add_argument("--teacher-supervision-weight", type=float, default=0.0)
    parser.add_argument("--supervised-pretrain-epochs", type=int, default=0)
    parser.add_argument("--post-pretrain-learning-rate", type=float, default=0.0)
    parser.add_argument("--freeze-teacher-after-pretrain", action="store_true")
    parser.add_argument("--reset-scheduler-after-pretrain", action="store_true")
    parser.add_argument("--save-pretrain-checkpoint", action="store_true")
    parser.add_argument(
        "--validation-monitor",
        choices=["loss", "vs_mae", "vs_rmse", "vs_mae_rmse", "vs_multiobjective"],
        default="loss",
    )
    parser.add_argument("--validation-rmse-weight", type=float, default=0.25)
    parser.add_argument("--validation-anomaly-weight", type=float, default=0.0)
    parser.add_argument("--validation-edge-weight", type=float, default=0.0)
    parser.add_argument("--local-refinement-start-epoch", type=int, default=0)
    parser.add_argument("--local-refinement-learning-rate", type=float, default=0.0)
    parser.add_argument("--local-refinement-physics-scale", type=float, default=1.0)
    parser.add_argument("--local-refinement-anomaly-scale", type=float, default=1.0)
    parser.add_argument("--local-refinement-boundary-distillation-scale", type=float, default=1.0)
    parser.add_argument("--local-refinement-anomaly-distillation-scale", type=float, default=1.0)
    parser.add_argument("--reset-scheduler-at-local-refinement", action="store_true")
    parser.add_argument("--phase-weight", type=float, default=0.0)
    parser.add_argument("--phase-start-epoch", type=int, default=1)
    parser.add_argument("--phase-warmup-epochs", type=int, default=20)
    parser.add_argument("--phase-sign", type=float, default=-1.0)
    parser.add_argument("--local-refinement-phase-scale", type=float, default=1.0)
    parser.add_argument("--phase-pair-weights", type=str, default="")
    parser.add_argument("--freeze-anomaly-head", action="store_true")
    parser.add_argument("--initial-checkpoint", type=Path, default=None)
    parser.add_argument("--select-initial-checkpoint", action="store_true")
    parser.add_argument("--allow-new-checkpoint-parameters", action="store_true")
    parser.add_argument("--freeze-velocity-backbone", action="store_true")
    parser.add_argument("--correction-regularization-scale", type=float, default=0.02)
    parser.add_argument("--correction-magnitude-weight", type=float, default=0.0)
    parser.add_argument("--correction-gradient-weight", type=float, default=0.0)
    parser.add_argument("--correction-laplacian-weight", type=float, default=0.0)
    parser.add_argument("--correction-edge-contrast-weight", type=float, default=0.0)
    parser.add_argument("--correction-edge-contrast-l1", action="store_true")
    parser.add_argument("--selection-anomaly-tolerance-mps", type=float, default=-1.0)
    parser.add_argument("--selection-edge-tolerance-mps", type=float, default=-1.0)
    parser.add_argument(
        "--physics-statistics",
        type=Path,
        default=None,
    )
    parser.add_argument("--physics-path-samples", type=int, default=48)
    parser.add_argument("--physics-depth-samples", type=int, default=8)
    parser.add_argument("--physics-reference-velocity", type=float, default=300.0)
    parser.add_argument("--physics-depth-fraction", type=float, default=0.5)
    parser.add_argument("--physics-rayleigh-factor", type=float, default=0.92)
    parser.add_argument("--physics-minimum-vs", type=float, default=50.0)
    parser.add_argument("--grid-dx", type=float, default=1.0)
    parser.add_argument("--grid-dz", type=float, default=1.0)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--skip-final-test", action="store_true")
    parser.add_argument("--lr-patience", type=int, default=8)
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=0,
        help="Stop after this many unimproved validation epochs; 0 disables early stopping",
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default=None, help="cuda, cpu, or empty for auto")
    parser.add_argument("--seed", type=int, default=42)


def load_pairs_from_args(args):
    if args.all_feature_dir is not None or args.all_label_dir is not None:
        if args.all_feature_dir is None or args.all_label_dir is None:
            raise ValueError("--all-feature-dir and --all-label-dir must be provided together")
        pairs = collect_pairs(args.all_feature_dir, args.all_label_dir)
        if len(pairs) < 5:
            raise ValueError("Flat-directory splitting requires at least five feature-label pairs")
        if not 0.0 < args.test_fraction < 1.0:
            raise ValueError("--test-fraction must be between zero and one")
        rng = np.random.default_rng(args.seed)
        order = rng.permutation(len(pairs))
        test_count = max(1, int(round(len(pairs) * args.test_fraction)))
        test_indices = set(order[:test_count].tolist())
        train_pairs = [pair for index, pair in enumerate(pairs) if index not in test_indices]
        test_pairs = [pair for index, pair in enumerate(pairs) if index in test_indices]
        return train_pairs, test_pairs
    train_pairs = collect_pairs(args.train_feature_dir, args.train_label_dir, strict=False)
    test_pairs = collect_pairs(args.test_feature_dir, args.test_label_dir, strict=False)
    return train_pairs, test_pairs


def load_explicit_splits_from_args(args):
    """Load disjoint train/validation/test directories without internal splitting."""
    if args.all_feature_dir is not None or args.all_label_dir is not None:
        raise ValueError("Explicit three-way splitting cannot be combined with --all-feature-dir")
    train_pairs = collect_pairs(args.train_feature_dir, args.train_label_dir, strict=True)
    validation_pairs = collect_pairs(
        args.validation_feature_dir, args.validation_label_dir, strict=True
    )
    test_pairs = collect_pairs(args.test_feature_dir, args.test_label_dir, strict=True)
    train_names = {pair[0].stem for pair in train_pairs}
    validation_names = {pair[0].stem for pair in validation_pairs}
    test_names = {pair[0].stem for pair in test_pairs}
    if train_names & validation_names or train_names & test_names or validation_names & test_names:
        raise ValueError("Train, validation, and test model names must be disjoint")
    return train_pairs, validation_pairs, test_pairs
