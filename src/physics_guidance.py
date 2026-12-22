"""Differentiable surface-wave travel-time guidance for Vs inversion."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class SurfaceWaveTravelTime(nn.Module):
    """Approximate frequency-dependent Rayleigh group travel times.

    The operator samples Vs below the source-receiver surface segment, applies
    an exponential depth-sensitivity kernel, and integrates slowness along the
    path. It is a differentiable physics surrogate, not a full dispersion or
    elastic-wave solver.
    """

    def __init__(
        self,
        path_samples=48,
        depth_samples=8,
        reference_velocity_mps=300.0,
        depth_fraction=0.5,
        rayleigh_factor=0.92,
        minimum_vs_mps=50.0,
        grid_dx_m=1.0,
        grid_dz_m=1.0,
    ):
        super().__init__()
        self.path_samples = int(path_samples)
        self.depth_samples = int(depth_samples)
        self.reference_velocity_mps = float(reference_velocity_mps)
        self.depth_fraction = float(depth_fraction)
        self.rayleigh_factor = float(rayleigh_factor)
        self.minimum_vs_mps = float(minimum_vs_mps)
        self.grid_dx_m = float(grid_dx_m)
        self.grid_dz_m = float(grid_dz_m)

    def forward(self, vs, geometry, frequencies_hz):
        if vs.ndim != 4 or vs.shape[1] != 1:
            raise ValueError(f"vs must have shape [B,1,H,W], got {tuple(vs.shape)}")
        if geometry.ndim != 4 or geometry.shape[-1] < 7:
            raise ValueError("geometry must have shape [B,S,R,10]")
        if frequencies_hz.ndim == 1:
            frequencies_hz = frequencies_hz[None].expand(vs.shape[0], -1)

        batch_size, _, nz, nx = vs.shape
        source_x = geometry[..., 0]
        source_z = geometry[..., 1]
        receiver_x = geometry[..., 2]
        receiver_z = geometry[..., 3]
        distance = geometry[..., 6]
        path_fraction = torch.linspace(0.0, 1.0, self.path_samples, device=vs.device, dtype=vs.dtype)
        depth_fraction = torch.linspace(0.0, 4.0, self.depth_samples, device=vs.device, dtype=vs.dtype)
        predicted_times = []

        for frequency_index in range(frequencies_hz.shape[1]):
            frequency = frequencies_hz[:, frequency_index].clamp_min(1e-3)
            sensitivity_depth = (
                self.depth_fraction * self.reference_velocity_mps / frequency
            )
            path_x = source_x[..., None] + (receiver_x - source_x)[..., None] * path_fraction
            path_z = source_z[..., None] + (receiver_z - source_z)[..., None] * path_fraction
            depths = sensitivity_depth[:, None, None, None, None] * depth_fraction
            sample_x = path_x[..., None].expand(-1, -1, -1, -1, self.depth_samples)
            sample_z = path_z[..., None] + depths
            grid_x = 2.0 * sample_x / max((nx - 1) * self.grid_dx_m, 1e-6) - 1.0
            grid_z = 2.0 * sample_z / max((nz - 1) * self.grid_dz_m, 1e-6) - 1.0
            grid = torch.stack((grid_x, grid_z), dim=-1)
            grid = grid.reshape(batch_size, -1, 1, 2)
            sampled_vs = F.grid_sample(
                vs,
                grid,
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            )
            sampled_vs = sampled_vs[:, 0, :, 0].reshape(
                batch_size,
                source_x.shape[1],
                source_x.shape[2],
                self.path_samples,
                self.depth_samples,
            )
            depth_weights = torch.exp(-depth_fraction)[None, None, None, None, :]
            slowness = 1.0 / sampled_vs.clamp_min(self.minimum_vs_mps)
            depth_mean_slowness = (slowness * depth_weights).sum(dim=-1) / depth_weights.sum(dim=-1)
            path_mean_slowness = depth_mean_slowness.mean(dim=-1)
            predicted_times.append(distance * path_mean_slowness / self.rayleigh_factor)

        return torch.stack(predicted_times, dim=-1)


def weighted_physics_loss(predicted_time, observed_time, valid_mask, snr):
    usable = valid_mask.bool() & torch.isfinite(observed_time) & (observed_time > 0.0)
    if not torch.any(usable):
        return predicted_time.sum() * 0.0
    quality_weight = snr.clamp_min(0.0) / (snr.clamp_min(0.0) + 3.0)
    residual = F.smooth_l1_loss(predicted_time, observed_time, beta=0.02, reduction="none")
    weights = quality_weight * usable.to(quality_weight.dtype)
    return (residual * weights).sum() / weights.sum().clamp_min(1.0)
