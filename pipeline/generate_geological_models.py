import argparse
import csv
import os
import time
from typing import Optional

import numpy as np
import scipy.io
from PIL import Image, ImageDraw


REFERENCE_ELEVATION = 1308.67

SURFACE_POINTS = [
    (52.0, 1308.67),
    (102.0, 1305.51),
    (192.5, 1292.27),
]

# Layer order used for interpolation. Missing layers at a borehole are represented
# with zero thickness, so pinch-outs can be preserved at the borehole locations.
UNIT_NAMES = [
    "silty_clay_1",
    "gravel_1",
    "silty_clay_2",
    "gravel_2",
    "silty_clay_3",
    "strong_weathered_mudstone",
    "underlying_mudstone",
]

# Default base Vs values in m/s. Depth gradients are applied first, then
# constrained by the lithology-specific ranges below where available.
UNIT_VS = [220.0, 180.0, 260.0, 320.0, 360.0, 700.0, 850.0]
UNIT_VS_MIN = [106.0, np.nan, 106.0, np.nan, 106.0, 700.0, 700.0]
UNIT_VS_MAX = [382.0, np.nan, 382.0, np.nan, 382.0, 1170.0, 1800.0]
GRAVEL_VS_E = 190.67
GRAVEL_VS_F = 6.7324
GRAVEL_VS_G = -0.0261
DEFAULT_GRAVEL_COEFF_PERTURBATION = 0.10
DEFAULT_VS_DEPTH_GRADIENT_MIN = 1.0
DEFAULT_VS_DEPTH_GRADIENT_MAX = 3.0
DEFAULT_DEEP_FILL_BOTTOM_VS = 1800.0
DEFAULT_DEEP_FILL_RANDOM_AMP = 25.0
DEFAULT_DEEP_FILL_CORR_LEN = 35.0
DEFAULT_DEEP_FILL_X_CORR_LEN = 70.0
DEFAULT_RIGHT_TREND_SCALE_MIN = 0.2
DEFAULT_RIGHT_TREND_SCALE_MAX = 0.7
DEFAULT_RIGHT_TREND_RANDOM_SLOPE = 0.004
DEFAULT_RIGHT_TREND_AMP = 0.6
DEFAULT_RIGHT_TREND_CORR_LEN = 60.0
WEAK_LAYER_VS_LOWER_BOUND = 50.0
WEAK_LAYER_VS_UPPER_BOUND = 400.0
WEAK_LAYER_REDUCTION_MIN = 0.25
WEAK_LAYER_REDUCTION_MAX = 0.55
WEAK_LAYER_THIN_MIN = 1.0
WEAK_LAYER_THIN_MAX = 3.0
WEAK_LAYER_THICK_MIN = 3.0
WEAK_LAYER_THICK_MAX = 6.0
MODEL_ID_START = 1001
PREVIEW_VS_MIN = 106.0
PREVIEW_VS_MAX = 1800.0

BOREHOLES = [
    {
        "name": "BH1",
        "x": 52.0,
        "elevation": 1308.67,
        "thicknesses": [10.4, 2.3, 11.4, 0.0, 0.0, 5.0],
        "sliding_depth": 24.1,
    },
    {
        "name": "BH2",
        "x": 102.0,
        "elevation": 1305.51,
        "thicknesses": [6.0, 3.5, 4.6, 3.7, 6.3, 5.0],
        "sliding_depth": 6.0 + 3.5 + 4.6 + 3.7 + 6.3,
    },
    {
        "name": "BH3",
        "x": 192.5,
        "elevation": 1292.27,
        "thicknesses": [8.7, 4.6, 4.0, 3.1, 14.1, 5.5],
        "sliding_depth": 8.7 + 4.6 + 4.0 + 3.1 + 14.1,
    },
]


def smooth_random_curve(nx: int, amplitude: float, corr_len: float, rng: np.random.Generator) -> np.ndarray:
    if amplitude <= 0:
        return np.zeros(nx, dtype=np.float64)
    if corr_len <= 0:
        raise ValueError("corr_len must be > 0.")

    noise = rng.standard_normal(nx)
    radius = max(1, int(np.ceil(4.0 * corr_len)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (x / corr_len) ** 2)
    kernel /= np.sum(kernel)
    full = np.convolve(noise, kernel, mode="full")
    start = (kernel.size - 1) // 2
    smooth = full[start : start + nx]
    peak = np.max(np.abs(smooth))
    if peak <= 1e-12:
        return np.zeros(nx, dtype=np.float64)
    return smooth / peak * amplitude


def borehole_anchor_indices(x_coords: np.ndarray) -> np.ndarray:
    return np.asarray([int(np.argmin(np.abs(x_coords - bh["x"]))) for bh in BOREHOLES], dtype=np.int32)


def borehole_anchor_weights(x_coords: np.ndarray, taper_len: float) -> np.ndarray:
    borehole_x = np.asarray([bh["x"] for bh in BOREHOLES], dtype=np.float64)
    anchor_indices = borehole_anchor_indices(x_coords)
    if taper_len <= 0:
        weights = np.ones_like(x_coords, dtype=np.float64)
        weights[anchor_indices] = 0.0
        return weights

    dist = np.min(np.abs(x_coords[:, None] - borehole_x[None, :]), axis=1)
    weights = np.minimum(1.0, dist / taper_len)
    weights = 0.5 - 0.5 * np.cos(np.pi * weights)
    weights[anchor_indices] = 0.0
    return weights


def surface_depth_from_elevation_points(x_coords: np.ndarray, top_padding: float) -> np.ndarray:
    points = sorted((float(x), float(elev)) for x, elev in SURFACE_POINTS)
    xs = np.asarray([p[0] for p in points], dtype=np.float64)
    elevations = np.asarray([p[1] for p in points], dtype=np.float64)
    surface_elev = np.interp(x_coords, xs, elevations, left=elevations[0], right=elevations[-1])
    surface_z = top_padding + REFERENCE_ELEVATION - surface_elev
    for anchor_index, bh in zip(borehole_anchor_indices(x_coords), BOREHOLES):
        surface_z[anchor_index] = top_padding + REFERENCE_ELEVATION - float(bh["elevation"])
    return surface_z


def cumulative_horizons_from_boreholes(x_coords: np.ndarray) -> np.ndarray:
    borehole_x = np.asarray([bh["x"] for bh in BOREHOLES], dtype=np.float64)
    cumulative = np.asarray([np.cumsum(bh["thicknesses"]) for bh in BOREHOLES], dtype=np.float64)
    horizons = np.zeros((cumulative.shape[1], x_coords.size), dtype=np.float64)
    for ih in range(cumulative.shape[1]):
        horizons[ih, :] = np.interp(
            x_coords,
            borehole_x,
            cumulative[:, ih],
            left=cumulative[0, ih],
            right=cumulative[-1, ih],
        )
    for ibh, anchor_index in enumerate(borehole_anchor_indices(x_coords)):
        horizons[:, anchor_index] = cumulative[ibh, :]
    return horizons


def sliding_surface_from_boreholes(x_coords: np.ndarray) -> np.ndarray:
    borehole_x = np.asarray([bh["x"] for bh in BOREHOLES], dtype=np.float64)
    sliding_depth = np.asarray([bh["sliding_depth"] for bh in BOREHOLES], dtype=np.float64)
    sliding = np.interp(x_coords, borehole_x, sliding_depth, left=sliding_depth[0], right=sliding_depth[-1])
    for ibh, anchor_index in enumerate(borehole_anchor_indices(x_coords)):
        sliding[anchor_index] = sliding_depth[ibh]
    return sliding


def rightmost_borehole_anchor_pair(x_coords: np.ndarray) -> tuple[int, int]:
    borehole_x = np.asarray([bh["x"] for bh in BOREHOLES], dtype=np.float64)
    anchor_indices = borehole_anchor_indices(x_coords)
    order = np.argsort(borehole_x)
    return int(anchor_indices[order[-2]]), int(anchor_indices[order[-1]])


def add_right_side_random_trend(
    curves: np.ndarray,
    x_coords: np.ndarray,
    seed: int,
    slope_scale_min: float,
    slope_scale_max: float,
    random_slope_amp: float,
    curve_amp: float,
    corr_len: float,
    taper_len: float,
    min_gap: float = 0.0,
) -> np.ndarray:
    if slope_scale_max < slope_scale_min:
        raise ValueError("slope_scale_max must be >= slope_scale_min.")
    if random_slope_amp < 0:
        raise ValueError("random_slope_amp must be >= 0.")
    if curve_amp < 0:
        raise ValueError("curve_amp must be >= 0.")
    if corr_len <= 0:
        raise ValueError("corr_len must be > 0.")

    was_1d = curves.ndim == 1
    out = np.atleast_2d(curves).astype(np.float64, copy=True)
    prev_anchor, right_anchor = rightmost_borehole_anchor_pair(x_coords)
    anchor_x = x_coords[right_anchor]
    prev_x = x_coords[prev_anchor]
    if anchor_x <= prev_x or not np.any(x_coords > anchor_x):
        return out[0] if was_1d else out

    dist = np.maximum(x_coords - anchor_x, 0.0)
    if taper_len <= 0:
        weights = (dist > 0).astype(np.float64)
    else:
        transition = np.minimum(1.0, dist / taper_len)
        weights = 0.5 - 0.5 * np.cos(np.pi * transition)
        weights[dist <= 0.0] = 0.0

    rng = np.random.default_rng(seed)
    dx_anchor = anchor_x - prev_x
    for i in range(out.shape[0]):
        base_slope = (out[i, right_anchor] - out[i, prev_anchor]) / dx_anchor
        slope = base_slope * rng.uniform(slope_scale_min, slope_scale_max)
        slope += rng.uniform(-random_slope_amp, random_slope_amp)
        random_curve = smooth_random_curve(x_coords.size, curve_amp, corr_len, rng)
        random_curve = (random_curve - random_curve[right_anchor]) * weights
        out[i, :] += slope * dist * weights + random_curve

    for ix in range(out.shape[1]):
        prev = 0.0
        for ih in range(out.shape[0]):
            out[ih, ix] = max(out[ih, ix], prev + min_gap)
            prev = out[ih, ix]
    return out[0] if was_1d else out


def add_random_undulation(
    curves: np.ndarray,
    x_coords: np.ndarray,
    amplitude: float,
    corr_len: float,
    seed: int,
    taper_len: float,
    min_gap: float = 0.0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = curves.copy()
    weights = borehole_anchor_weights(x_coords, taper_len=taper_len)

    for i in range(out.shape[0]):
        out[i, :] += smooth_random_curve(out.shape[1], amplitude, corr_len, rng) * weights

    for ix in range(out.shape[1]):
        prev = 0.0
        for ih in range(out.shape[0]):
            out[ih, ix] = max(out[ih, ix], prev + min_gap)
            prev = out[ih, ix]
    return out


def sample_random_controls(rng: np.random.Generator) -> dict[str, object]:
    """Draw model controls from a caller-owned reproducible generator."""
    return {
        "und_amp": float(rng.uniform(1.0, 2.5)),
        "corr_len": float(rng.uniform(20.0, 50.0)),
        "seed": int(rng.integers(1, 1_000_000_000)),
        "taper_len": float(rng.uniform(8.0, 15.0)),
    }


def sample_velocity_controls(
    rng: np.random.Generator,
    vs_depth_gradient_min: float,
    vs_depth_gradient_max: float,
    gravel_coeff_perturbation: float,
) -> dict[str, object]:
    if vs_depth_gradient_max < vs_depth_gradient_min:
        raise ValueError("vs_depth_gradient_max must be >= vs_depth_gradient_min.")
    if gravel_coeff_perturbation < 0:
        raise ValueError("gravel_coeff_perturbation must be >= 0.")

    unit_vs = np.asarray(UNIT_VS, dtype=np.float64)
    clay_vs = np.sort(rng.uniform(106.0, 382.0, size=3))
    mudstone_vs = np.sort(rng.uniform(700.0, 1170.0, size=2))
    unit_vs[[0, 2, 4]] = clay_vs
    unit_vs[[5, 6]] = mudstone_vs

    lo = 1.0 - gravel_coeff_perturbation
    hi = 1.0 + gravel_coeff_perturbation
    return {
        "unit_vs": unit_vs,
        "vs_depth_gradient": float(rng.uniform(vs_depth_gradient_min, vs_depth_gradient_max)),
        "gravel_vs_e": float(GRAVEL_VS_E * rng.uniform(lo, hi)),
        "gravel_vs_f": float(GRAVEL_VS_F * rng.uniform(lo, hi)),
        "gravel_vs_g": float(GRAVEL_VS_G * rng.uniform(lo, hi)),
    }


def constrain_vs_by_unit(unit_index: int, raw_vs: np.ndarray) -> np.ndarray:
    min_vs = UNIT_VS_MIN[unit_index]
    max_vs = UNIT_VS_MAX[unit_index]
    constrained = raw_vs
    if not np.isnan(min_vs):
        constrained = np.maximum(constrained, min_vs)
    if not np.isnan(max_vs):
        constrained = np.minimum(constrained, max_vs)
    return constrained


def compute_vs_for_unit(
    unit_index: int,
    depth_below_surface: np.ndarray,
    unit_vs: np.ndarray,
    vs_depth_gradient: float,
    gravel_vs_e: float,
    gravel_vs_f: float,
    gravel_vs_g: float,
) -> np.ndarray:
    if UNIT_NAMES[unit_index].startswith("gravel"):
        raw_vs = gravel_vs_e + gravel_vs_f * depth_below_surface + gravel_vs_g * depth_below_surface**2
    else:
        raw_vs = unit_vs[unit_index] + vs_depth_gradient * depth_below_surface
    return constrain_vs_by_unit(unit_index, raw_vs)


def compute_deep_fill_vs(
    rows: np.ndarray,
    depth_below_surface: np.ndarray,
    top_vs: float,
    top_depth_below_surface: float,
    target_depth_below_surface: float,
    bottom_vs: float,
    dz: float,
    perturb_column: np.ndarray,
) -> np.ndarray:
    if rows.size == 0:
        return np.asarray([], dtype=np.float64)

    denom = max(target_depth_below_surface - top_depth_below_surface, dz)
    fraction = np.clip((depth_below_surface - top_depth_below_surface) / denom, 0.0, 1.0)
    trend = top_vs + (bottom_vs - top_vs) * fraction**1.35

    taper = np.sin(np.pi * fraction)
    raw_vs = trend + perturb_column[rows] * taper
    return np.clip(raw_vs, min(top_vs, bottom_vs), max(top_vs, bottom_vs))


def smooth_random_field(
    nz: int,
    nx: int,
    amplitude: float,
    z_corr_len: float,
    x_corr_len: float,
    dz: float,
    dx: float,
    rng: np.random.Generator,
) -> np.ndarray:
    if amplitude <= 0:
        return np.zeros((nz, nx), dtype=np.float64)

    field = rng.standard_normal((nz, nx))
    z_radius = max(1, int(np.ceil(4.0 * z_corr_len / dz)))
    x_radius = max(1, int(np.ceil(4.0 * x_corr_len / dx)))
    z_axis = np.arange(-z_radius, z_radius + 1, dtype=np.float64) * dz
    x_axis = np.arange(-x_radius, x_radius + 1, dtype=np.float64) * dx
    z_kernel = np.exp(-0.5 * (z_axis / z_corr_len) ** 2)
    x_kernel = np.exp(-0.5 * (x_axis / x_corr_len) ** 2)
    z_kernel /= np.sum(z_kernel)
    x_kernel /= np.sum(x_kernel)

    field = np.apply_along_axis(lambda col: np.convolve(col, z_kernel, mode="same"), 0, field)
    field = np.apply_along_axis(lambda row: np.convolve(row, x_kernel, mode="same"), 1, field)
    peak = np.max(np.abs(field))
    if peak <= 1e-12:
        return np.zeros((nz, nx), dtype=np.float64)
    return field / peak * amplitude


def add_weak_layer(
    vs_model: np.ndarray,
    sliding_surface_z: np.ndarray,
    dx: float,
    dz: float,
    air_vs: float,
    thickness: float,
    thickness_min: float,
    thickness_max: float,
    layer_style: str,
    anchor_indices: np.ndarray,
    vs_reduction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Insert a continuous or segmented low-Vs layer along the sliding surface."""
    if thickness <= 0:
        raise ValueError("weak-layer thickness must be > 0.")
    if thickness_min <= 0 or thickness_max < thickness_min:
        raise ValueError("invalid weak-layer thickness range.")
    if not WEAK_LAYER_REDUCTION_MIN <= vs_reduction <= WEAK_LAYER_REDUCTION_MAX:
        raise ValueError("weak-layer Vs reduction is outside the configured range.")

    if dx <= 0 or dz <= 0:
        raise ValueError("dx and dz must be > 0.")

    nz, nx = vs_model.shape
    rng = np.random.default_rng(seed)
    thickness_corr_len = float(rng.uniform(15.0, 40.0))
    thickness_amp = float(rng.uniform(0.5, 1.25))
    thickness_profile = thickness + smooth_random_curve(
        nx,
        thickness_amp,
        max(thickness_corr_len / dx, 1.0),
        rng,
    )
    thickness_profile = np.clip(
        thickness_profile,
        thickness_min,
        thickness_max,
    )

    active_columns = np.ones(nx, dtype=bool)
    if layer_style != "continuous":
        # Smooth noise creates geologically plausible segments instead of isolated cells.
        if layer_style == "mostly_continuous":
            segment_corr_len = float(rng.uniform(5.0, 15.0))
            target_coverage = float(rng.uniform(0.80, 0.95))
        elif layer_style == "segmented":
            segment_corr_len = float(rng.uniform(10.0, 30.0))
            target_coverage = float(rng.uniform(0.40, 0.70))
        else:
            raise ValueError(f"Unknown weak-layer style: {layer_style}")
        segment_control = smooth_random_curve(nx, 1.0, max(segment_corr_len / dx, 1.0), rng)
        cutoff = float(np.quantile(segment_control, 1.0 - target_coverage))
        active_columns = segment_control >= cutoff

    anchor_indices = np.asarray(anchor_indices, dtype=np.int64)
    if np.any(anchor_indices < 0) or np.any(anchor_indices >= nx):
        raise ValueError("weak-layer anchor index is outside the model.")
    active_columns[anchor_indices] = True

    z_coords = np.arange(nz, dtype=np.float64) * dz
    weak_layer_mask = (
        np.abs(z_coords[:, None] - sliding_surface_z[None, :]) <= thickness_profile[None, :] / 2.0
    )
    weak_layer_mask &= active_columns[None, :]
    weak_layer_mask &= vs_model != air_vs

    out = vs_model.copy()
    reduced_vs = vs_model[weak_layer_mask] * (1.0 - vs_reduction)
    out[weak_layer_mask] = np.clip(
        reduced_vs,
        WEAK_LAYER_VS_LOWER_BOUND,
        WEAK_LAYER_VS_UPPER_BOUND,
    )
    return out, weak_layer_mask, active_columns, thickness_profile


def build_vs_model(
    nx: int = 280,
    nz: int = 140,
    dx: float = 1.0,
    dz: float = 1.0,
    air_vs: float = 0.0,
    surface_top_padding_grids: int = 10,
    surface_und_amp: float = 0.8,
    surface_corr_len: float = 35.0,
    vs_depth_gradient: float = 2.0,
    unit_vs: Optional[np.ndarray] = None,
    gravel_vs_e: float = GRAVEL_VS_E,
    gravel_vs_f: float = GRAVEL_VS_F,
    gravel_vs_g: float = GRAVEL_VS_G,
    deep_fill_bottom_vs: float = DEFAULT_DEEP_FILL_BOTTOM_VS,
    deep_fill_random_amp: float = DEFAULT_DEEP_FILL_RANDOM_AMP,
    deep_fill_corr_len: float = DEFAULT_DEEP_FILL_CORR_LEN,
    deep_fill_x_corr_len: float = DEFAULT_DEEP_FILL_X_CORR_LEN,
    right_trend_scale_min: float = DEFAULT_RIGHT_TREND_SCALE_MIN,
    right_trend_scale_max: float = DEFAULT_RIGHT_TREND_SCALE_MAX,
    right_trend_random_slope: float = DEFAULT_RIGHT_TREND_RANDOM_SLOPE,
    right_trend_amp: float = DEFAULT_RIGHT_TREND_AMP,
    right_trend_corr_len: float = DEFAULT_RIGHT_TREND_CORR_LEN,
    undulate: bool = True,
    und_amp: float = 1.5,
    corr_len: float = 25.0,
    seed: int = 20260617,
    taper_len: float = 8.0,
    min_layer_gap: float = 0.0,
    sliding_half_thickness: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if nx <= 0 or nz <= 0:
        raise ValueError("nx and nz must be > 0.")
    if dx <= 0 or dz <= 0:
        raise ValueError("dx and dz must be > 0.")
    if surface_top_padding_grids < 0:
        raise ValueError("surface_top_padding_grids must be >= 0.")
    if vs_depth_gradient < 0:
        raise ValueError("vs_depth_gradient must be >= 0.")
    if deep_fill_random_amp < 0:
        raise ValueError("deep_fill_random_amp must be >= 0.")
    if deep_fill_corr_len <= 0:
        raise ValueError("deep_fill_corr_len must be > 0.")
    if deep_fill_x_corr_len <= 0:
        raise ValueError("deep_fill_x_corr_len must be > 0.")
    if right_trend_scale_max < right_trend_scale_min:
        raise ValueError("right_trend_scale_max must be >= right_trend_scale_min.")
    if right_trend_random_slope < 0:
        raise ValueError("right_trend_random_slope must be >= 0.")
    if right_trend_amp < 0:
        raise ValueError("right_trend_amp must be >= 0.")
    if right_trend_corr_len <= 0:
        raise ValueError("right_trend_corr_len must be > 0.")
    if unit_vs is None:
        unit_vs = np.asarray(UNIT_VS, dtype=np.float64)
    else:
        unit_vs = np.asarray(unit_vs, dtype=np.float64)
    if unit_vs.shape != (len(UNIT_NAMES),):
        raise ValueError("unit_vs must have one value per unit name.")

    x_coords = np.arange(nx, dtype=np.float64) * dx
    surface_top_padding = surface_top_padding_grids * dz
    surface_z = surface_depth_from_elevation_points(x_coords, top_padding=surface_top_padding)
    if undulate and surface_und_amp > 0:
        rng = np.random.default_rng(seed + 271)
        surface_weights = borehole_anchor_weights(x_coords, taper_len=taper_len)
        surface_z += smooth_random_curve(nx, surface_und_amp, surface_corr_len, rng) * surface_weights
        surface_z = np.maximum(surface_z, surface_top_padding)
    if undulate:
        surface_z = add_right_side_random_trend(
            curves=surface_z,
            x_coords=x_coords,
            seed=seed + 409,
            slope_scale_min=right_trend_scale_min,
            slope_scale_max=right_trend_scale_max,
            random_slope_amp=right_trend_random_slope,
            curve_amp=right_trend_amp * 0.5,
            corr_len=right_trend_corr_len,
            taper_len=taper_len,
            min_gap=0.0,
        )
        surface_z = np.maximum(surface_z, surface_top_padding)

    horizon_depths = cumulative_horizons_from_boreholes(x_coords)
    sliding_depth = sliding_surface_from_boreholes(x_coords)

    if undulate:
        horizon_depths = add_random_undulation(
            curves=horizon_depths,
            x_coords=x_coords,
            amplitude=und_amp,
            corr_len=corr_len,
            seed=seed,
            taper_len=taper_len,
            min_gap=min_layer_gap,
        )
        sliding_depth = add_random_undulation(
            curves=sliding_depth[None, :],
            x_coords=x_coords,
            amplitude=und_amp * 0.6,
            corr_len=corr_len,
            seed=seed + 137,
            taper_len=taper_len,
            min_gap=0.0,
        )[0]
        horizon_depths = add_right_side_random_trend(
            curves=horizon_depths,
            x_coords=x_coords,
            seed=seed + 521,
            slope_scale_min=right_trend_scale_min,
            slope_scale_max=right_trend_scale_max,
            random_slope_amp=right_trend_random_slope,
            curve_amp=right_trend_amp,
            corr_len=right_trend_corr_len,
            taper_len=taper_len,
            min_gap=min_layer_gap,
        )
        sliding_depth = add_right_side_random_trend(
            curves=sliding_depth,
            x_coords=x_coords,
            seed=seed + 647,
            slope_scale_min=right_trend_scale_min,
            slope_scale_max=right_trend_scale_max,
            random_slope_amp=right_trend_random_slope,
            curve_amp=right_trend_amp * 0.6,
            corr_len=right_trend_corr_len,
            taper_len=taper_len,
            min_gap=0.0,
        )

    horizon_z = surface_z[None, :] + horizon_depths
    sliding_surface_z = surface_z + sliding_depth

    vs_model = np.full((nz, nx), unit_vs[-1], dtype=np.float64)
    surface_rows = np.clip(np.rint(surface_z / dz).astype(np.int32), 0, nz)
    horizon_rows = np.clip(np.rint(horizon_z / dz).astype(np.int32), 0, nz)
    z_coords = np.arange(nz, dtype=np.float64) * dz
    bottom_z = z_coords[-1]
    deep_fill_target_depth = max(bottom_z - np.min(surface_z), dz)
    deep_fill_rng = np.random.default_rng(seed + 15485863)
    deep_fill_perturb = smooth_random_field(
        nz=nz,
        nx=nx,
        amplitude=deep_fill_random_amp,
        z_corr_len=deep_fill_corr_len,
        x_corr_len=deep_fill_x_corr_len,
        dz=dz,
        dx=dx,
        rng=deep_fill_rng,
    )

    for ix in range(nx):
        vs_model[: surface_rows[ix], ix] = air_vs
        top = int(surface_rows[ix])
        for iunit in range(len(unit_vs) - 1):
            bottom = int(horizon_rows[iunit, ix])
            if bottom > top:
                rows = np.arange(top, bottom)
                depth_below_surface = np.maximum(z_coords[rows] - surface_z[ix], 0.0)
                vs_model[rows, ix] = compute_vs_for_unit(
                    unit_index=iunit,
                    depth_below_surface=depth_below_surface,
                    unit_vs=unit_vs,
                    vs_depth_gradient=vs_depth_gradient,
                    gravel_vs_e=gravel_vs_e,
                    gravel_vs_f=gravel_vs_f,
                    gravel_vs_g=gravel_vs_g,
                )
            top = max(top, bottom)
        if top < nz:
            rows = np.arange(top, nz)
            depth_below_surface = np.maximum(z_coords[rows] - surface_z[ix], 0.0)
            top_depth_below_surface = max(z_coords[top] - surface_z[ix], 0.0)
            top_vs = float(
                compute_vs_for_unit(
                    unit_index=len(unit_vs) - 2,
                    depth_below_surface=np.asarray([top_depth_below_surface], dtype=np.float64),
                    unit_vs=unit_vs,
                    vs_depth_gradient=vs_depth_gradient,
                    gravel_vs_e=gravel_vs_e,
                    gravel_vs_f=gravel_vs_f,
                    gravel_vs_g=gravel_vs_g,
                )[0]
            )
            vs_model[rows, ix] = compute_deep_fill_vs(
                rows=rows,
                depth_below_surface=depth_below_surface,
                top_vs=top_vs,
                top_depth_below_surface=top_depth_below_surface,
                target_depth_below_surface=max(deep_fill_target_depth, top_depth_below_surface + dz),
                bottom_vs=deep_fill_bottom_vs,
                dz=dz,
                perturb_column=deep_fill_perturb[:, ix],
            )

    sliding_mask = np.zeros_like(vs_model, dtype=bool)
    for ix in range(nx):
        mask = np.abs(z_coords - sliding_surface_z[ix]) <= sliding_half_thickness
        mask &= vs_model[:, ix] != air_vs
        sliding_mask[:, ix] = mask

    return vs_model, surface_z, horizon_z, sliding_surface_z, sliding_mask


def save_preview(
    vs_model: np.ndarray,
    surface_z: np.ndarray,
    horizon_z: np.ndarray,
    sliding_surface_z: np.ndarray,
    sliding_mask: np.ndarray,
    dx: float,
    dz: float,
    out_png: str,
    stats_lines: Optional[list[str]] = None,
    show_sliding_surface: bool = False,
) -> None:
    nz, nx = vs_model.shape
    vmin = PREVIEW_VS_MIN
    vmax = PREVIEW_VS_MAX
    color_stops = np.asarray(
        [
            [145, 82, 230],
            [72, 52, 245],
            [18, 42, 235],
            [0, 145, 170],
            [0, 235, 35],
            [210, 255, 0],
            [255, 185, 0],
            [255, 85, 0],
            [255, 0, 0],
        ],
        dtype=np.float64,
    )

    normalized = np.clip((vs_model - vmin) / max(vmax - vmin, 1e-12), 0.0, 1.0)
    scaled = normalized * (color_stops.shape[0] - 1)
    low = np.floor(scaled).astype(np.int32)
    high = np.clip(low + 1, 0, color_stops.shape[0] - 1)
    frac = scaled - low
    rgb = color_stops[low] * (1.0 - frac[..., None]) + color_stops[high] * frac[..., None]
    rgb[vs_model == 0.0] = [255, 255, 255]

    scale = 2
    data_img = Image.fromarray(rgb.astype(np.uint8), mode="RGB").resize((nx * scale, nz * scale), Image.NEAREST)
    margin_left, margin_top, margin_right, margin_bottom = 96, 84, 260, 70
    canvas = Image.new(
        "RGB",
        (data_img.width + margin_left + margin_right, data_img.height + margin_top + margin_bottom),
        (255, 255, 255),
    )
    canvas.paste(data_img, (margin_left, margin_top))
    draw = ImageDraw.Draw(canvas)
    x0, y0 = margin_left, margin_top
    x1, y1 = x0 + data_img.width, y0 + data_img.height
    draw.rectangle([x0, y0, x1, y1], outline=(0, 0, 0), width=2)

    def draw_polyline(z_values: np.ndarray, color: tuple[int, int, int], width: int) -> None:
        pts = [
            (margin_left + int(round(ix * scale)), margin_top + int(round((z / dz) * scale)))
            for ix, z in enumerate(z_values)
        ]
        draw.line(pts, fill=color, width=width)

    draw_polyline(surface_z, (0, 0, 0), 2)
    for ih in range(horizon_z.shape[0]):
        draw_polyline(horizon_z[ih, :], (80, 80, 80), 1)
    if show_sliding_surface:
        draw_polyline(sliding_surface_z, (0, 0, 0), 3)

    anchor_indices = borehole_anchor_indices(np.arange(nx, dtype=np.float64) * dx)
    for bh, anchor_index in zip(BOREHOLES, anchor_indices):
        bx = int(anchor_index * scale) + margin_left
        draw.line([(bx, y0), (bx, y1)], fill=(0, 0, 0), width=1)
        draw.text((bx + 3, y0 + 4), bh["name"], fill=(0, 0, 0))

    draw.text((margin_left, 18), "2D borehole-constrained Vs model", fill=(0, 0, 0))
    draw.text((margin_left, 44), f"shape={vs_model.shape}, dx={dx:g} m, dz={dz:g} m", fill=(0, 0, 0))
    if stats_lines:
        for iline, line in enumerate(stats_lines[:3]):
            draw.text((margin_left + 410, 18 + iline * 18), line, fill=(0, 0, 0))
    x_len = nx * dx
    z_len = nz * dz
    for x_tick in np.linspace(0.0, x_len, 5):
        px = x0 + int(round((x_tick / max(x_len, 1e-12)) * data_img.width))
        draw.line([(px, y1), (px, y1 + 7)], fill=(0, 0, 0), width=1)
        draw.text((px - 10, y1 + 10), f"{x_tick:.0f}", fill=(0, 0, 0))
    for z_tick in np.linspace(0.0, z_len, 6):
        py = y0 + int(round((z_tick / max(z_len, 1e-12)) * data_img.height))
        draw.line([(x0 - 7, py), (x0, py)], fill=(0, 0, 0), width=1)
        draw.text((x0 - 42, py - 7), f"{z_tick:.0f}", fill=(0, 0, 0))
    draw.text((x0 + data_img.width // 2 - 20, y1 + 32), "X (m)", fill=(0, 0, 0))
    draw.text((18, y0 + data_img.height // 2 - 10), "Z (m)", fill=(0, 0, 0))

    cb_x0 = x1 + 34
    cb_x1 = cb_x0 + 24
    cb_h = data_img.height
    gradient = np.linspace(1.0, 0.0, cb_h)[:, None]
    cb_scaled = gradient * (color_stops.shape[0] - 1)
    cb_low = np.floor(cb_scaled).astype(np.int32)
    cb_high = np.clip(cb_low + 1, 0, color_stops.shape[0] - 1)
    cb_frac = cb_scaled - cb_low
    cb_rgb = color_stops[cb_low[:, 0]] * (1.0 - cb_frac) + color_stops[cb_high[:, 0]] * cb_frac
    cb_img = Image.fromarray(np.repeat(cb_rgb[:, None, :].astype(np.uint8), cb_x1 - cb_x0, axis=1), mode="RGB")
    canvas.paste(cb_img, (cb_x0, y0))
    draw.rectangle([cb_x0, y0, cb_x1, y1], outline=(0, 0, 0), width=1)
    draw.text((cb_x0 - 8, y0 - 24), "Vs (m/s)", fill=(0, 0, 0))
    for i in range(6):
        vs = vmax - (vmax - vmin) * i / 5
        py = y0 + int(round(cb_h * i / 5))
        draw.line([(cb_x1, py), (cb_x1 + 8, py)], fill=(0, 0, 0), width=2)
        draw.text((cb_x1 + 12, py - 8), f"{vs:.0f}", fill=(0, 0, 0))

    if show_sliding_surface and np.any(sliding_mask):
        draw.text((cb_x0 - 4, y1 + 20), "black: potential sliding surface", fill=(0, 0, 0))

    out_path = os.path.abspath(out_png)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    canvas.save(out_path)


def velocity_model_to_rgb(vs_model: np.ndarray) -> np.ndarray:
    vmin = PREVIEW_VS_MIN
    vmax = PREVIEW_VS_MAX
    color_stops = np.asarray(
        [
            [145, 82, 230],
            [72, 52, 245],
            [18, 42, 235],
            [0, 145, 170],
            [0, 235, 35],
            [210, 255, 0],
            [255, 185, 0],
            [255, 85, 0],
            [255, 0, 0],
        ],
        dtype=np.float64,
    )
    normalized = np.clip((vs_model - vmin) / max(vmax - vmin, 1e-12), 0.0, 1.0)
    scaled = normalized * (color_stops.shape[0] - 1)
    low = np.floor(scaled).astype(np.int32)
    high = np.clip(low + 1, 0, color_stops.shape[0] - 1)
    frac = scaled - low
    rgb = color_stops[low] * (1.0 - frac[..., None]) + color_stops[high] * frac[..., None]
    rgb[vs_model == 0.0] = [255, 255, 255]
    return rgb.astype(np.uint8)


def save_clean_preview(vs_model: np.ndarray, out_png: str, width: int = 1120, height: int = 520) -> None:
    rgb = velocity_model_to_rgb(vs_model)
    image = Image.fromarray(rgb, mode="RGB").resize((width, height), Image.NEAREST)
    out_path = os.path.abspath(out_png)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    image.save(out_path)


def write_params_text(out_path: str, row: dict[str, object]) -> None:
    with open(out_path, "w", encoding="utf-8") as f:
        for key, value in row.items():
            f.write(f"{key}: {value}\n")


def write_surface_csv(out_path: str, surface_z: np.ndarray, dx: float, z_len: float) -> None:
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["x", "z"])
        for ix, depth_from_top in enumerate(surface_z):
            x = ix * dx
            z_from_bottom = z_len - float(depth_from_top)
            writer.writerow([f"{x:.6f}", f"{z_from_bottom:.6f}"])


def generate_batch(
    out_root: str,
    num_models: int,
    nx: int,
    nz: int,
    dx: float,
    dz: float,
    air_vs: float,
    surface_top_padding_grids: int,
    surface_und_amp: float,
    surface_corr_len: float,
    vs_depth_gradient_min: float,
    vs_depth_gradient_max: float,
    gravel_coeff_perturbation: float,
    deep_fill_bottom_vs: float,
    deep_fill_random_amp: float,
    deep_fill_corr_len: float,
    deep_fill_x_corr_len: float,
    right_trend_scale_min: float,
    right_trend_scale_max: float,
    right_trend_random_slope: float,
    right_trend_amp: float,
    right_trend_corr_len: float,
    overwrite: bool,
    model_family: str,
    start_id: int,
    master_seed: int,
    replay_manifest: Optional[str],
) -> None:
    if num_models <= 0:
        raise ValueError("num_models must be > 0.")

    out_root = os.path.abspath(out_root)
    os.makedirs(out_root, exist_ok=True)
    mat_dir = os.path.join(out_root, "mat")
    png_dir = os.path.join(out_root, "png")
    clean_png_dir = os.path.join(out_root, "clean_png")
    weak_layer_png_dir = os.path.join(out_root, "weak_layer_png")
    params_dir = os.path.join(out_root, "random_params")
    surface_dir = os.path.join(out_root, "surface_csv")
    os.makedirs(mat_dir, exist_ok=True)
    os.makedirs(png_dir, exist_ok=True)
    os.makedirs(clean_png_dir, exist_ok=True)
    os.makedirs(weak_layer_png_dir, exist_ok=True)
    os.makedirs(params_dir, exist_ok=True)
    os.makedirs(surface_dir, exist_ok=True)

    if model_family not in {"no_anomaly", "weak_layer"}:
        raise ValueError("model_family must be 'no_anomaly' or 'weak_layer'.")

    replay_rows = None
    if replay_manifest:
        with open(replay_manifest, "r", newline="", encoding="utf-8-sig") as handle:
            replay_rows = list(csv.DictReader(handle))
        if not replay_rows:
            raise ValueError("The replay manifest contains no model rows.")
        num_models = len(replay_rows)

    allocation_rng = np.random.default_rng(master_seed)
    n_continuous = int(round(num_models * 0.30))
    n_mostly = int(round(num_models * 0.50))
    weak_layer_styles = np.asarray(
        ["continuous"] * n_continuous
        + ["mostly_continuous"] * n_mostly
        + ["segmented"] * (num_models - n_continuous - n_mostly),
        dtype=object,
    )
    allocation_rng.shuffle(weak_layer_styles)

    n_thin = int(round(num_models * 0.70))
    weak_layer_thickness_groups = np.asarray(
        ["thin_1_3m"] * n_thin + ["thick_3_6m"] * (num_models - n_thin),
        dtype=object,
    )
    allocation_rng.shuffle(weak_layer_thickness_groups)

    rows = []
    for model_offset in range(num_models):
        replay_row = replay_rows[model_offset] if replay_rows is not None else None
        model_id = int(replay_row["model_id"]) if replay_row is not None else start_id + model_offset
        controls = (
            {
                "und_amp": float(replay_row["und_amp"]),
                "corr_len": float(replay_row["corr_len"]),
                "seed": int(replay_row["seed"]),
                "taper_len": float(replay_row["taper_len"]),
            }
            if replay_row is not None
            else sample_random_controls(allocation_rng)
        )
        und_amp = float(controls["und_amp"])
        corr_len = float(controls["corr_len"])
        seed = int(controls["seed"])
        taper_len = float(controls["taper_len"])
        velocity_rng = np.random.default_rng(seed + 7919)
        # Velocity controls are regenerated from the stored per-model seed.
        # This preserves full floating-point precision; the human-readable
        # ``unit_vs`` column in the CSV is intentionally rounded to 3 decimals.
        velocity_controls = sample_velocity_controls(
            rng=velocity_rng,
            vs_depth_gradient_min=vs_depth_gradient_min,
            vs_depth_gradient_max=vs_depth_gradient_max,
            gravel_coeff_perturbation=gravel_coeff_perturbation,
        )
        unit_vs = np.asarray(velocity_controls["unit_vs"], dtype=np.float64)
        vs_depth_gradient = float(velocity_controls["vs_depth_gradient"])
        gravel_vs_e = float(velocity_controls["gravel_vs_e"])
        gravel_vs_f = float(velocity_controls["gravel_vs_f"])
        gravel_vs_g = float(velocity_controls["gravel_vs_g"])
        weak_layer_rng = np.random.default_rng(seed + 104729)
        weak_layer_type = (
            replay_row.get("weak_layer_type", "") if replay_row is not None else str(weak_layer_styles[model_offset])
        )
        weak_layer_thickness_group = (
            replay_row.get("weak_layer_thickness_group", "")
            if replay_row is not None
            else str(weak_layer_thickness_groups[model_offset])
        )
        has_weak_layer = model_family == "weak_layer" and bool(weak_layer_type)
        if weak_layer_thickness_group == "thin_1_3m":
            weak_layer_thickness_min = WEAK_LAYER_THIN_MIN
            weak_layer_thickness_max = WEAK_LAYER_THIN_MAX
        else:
            weak_layer_thickness_min = WEAK_LAYER_THICK_MIN
            weak_layer_thickness_max = WEAK_LAYER_THICK_MAX
        weak_layer_thickness = (
            float(replay_row["weak_layer_thickness"])
            if replay_row is not None and has_weak_layer
            else float(weak_layer_rng.uniform(weak_layer_thickness_min, weak_layer_thickness_max))
        )
        weak_layer_vs_reduction = (
            float(replay_row["weak_layer_vs_reduction"])
            if replay_row is not None and has_weak_layer
            else float(weak_layer_rng.uniform(WEAK_LAYER_REDUCTION_MIN, WEAK_LAYER_REDUCTION_MAX))
        )

        model_name = f"vs_model{model_id}"
        mat_path = os.path.join(mat_dir, f"{model_name}.mat")
        png_path = os.path.join(png_dir, f"{model_name}.png")
        clean_png_path = os.path.join(clean_png_dir, f"{model_name}_clean.png")
        weak_layer_png_path = os.path.join(weak_layer_png_dir, f"{model_name}_weak_layer.png")
        params_path = os.path.join(params_dir, f"{model_name}_random_params.txt")
        surface_csv_path = os.path.join(surface_dir, f"{model_name}_surface.csv")
        for out_path in (mat_path, png_path, clean_png_path, weak_layer_png_path, params_path, surface_csv_path):
            if os.path.exists(out_path) and not overwrite:
                raise FileExistsError(f"Output file already exists: {out_path}")

        vs_model, surface_z, horizon_z, sliding_surface_z, sliding_mask = build_vs_model(
            nx=nx,
            nz=nz,
            dx=dx,
            dz=dz,
            air_vs=air_vs,
            surface_top_padding_grids=surface_top_padding_grids,
            surface_und_amp=surface_und_amp,
            surface_corr_len=surface_corr_len,
            vs_depth_gradient=vs_depth_gradient,
            unit_vs=unit_vs,
            gravel_vs_e=gravel_vs_e,
            gravel_vs_f=gravel_vs_f,
            gravel_vs_g=gravel_vs_g,
            deep_fill_bottom_vs=deep_fill_bottom_vs,
            deep_fill_random_amp=deep_fill_random_amp,
            deep_fill_corr_len=deep_fill_corr_len,
            deep_fill_x_corr_len=deep_fill_x_corr_len,
            right_trend_scale_min=right_trend_scale_min,
            right_trend_scale_max=right_trend_scale_max,
            right_trend_random_slope=right_trend_random_slope,
            right_trend_amp=right_trend_amp,
            right_trend_corr_len=right_trend_corr_len,
            undulate=True,
            und_amp=und_amp,
            corr_len=corr_len,
            seed=seed,
            taper_len=taper_len,
        )
        if replay_row is not None and has_weak_layer:
            # The published weak-layer set used the earlier BH3 sliding depth
            # (25.7 m). Reconstruct that historical geometry while retaining
            # the documented random undulation and right-side trend.
            x_coords = np.arange(nx, dtype=np.float64) * dx
            borehole_x = np.asarray([bh["x"] for bh in BOREHOLES], dtype=np.float64)
            legacy_depths = np.asarray([24.1, 24.1, 25.7], dtype=np.float64)
            sliding_depth = np.interp(
                x_coords,
                borehole_x,
                legacy_depths,
                left=legacy_depths[0],
                right=legacy_depths[-1],
            )
            sliding_depth[borehole_anchor_indices(x_coords)] = legacy_depths
            sliding_depth = add_random_undulation(
                curves=sliding_depth[None, :],
                x_coords=x_coords,
                amplitude=und_amp * 0.6,
                corr_len=corr_len,
                seed=seed + 137,
                taper_len=taper_len,
                min_gap=0.0,
            )[0]
            sliding_depth = add_right_side_random_trend(
                curves=sliding_depth,
                x_coords=x_coords,
                seed=seed + 647,
                slope_scale_min=right_trend_scale_min,
                slope_scale_max=right_trend_scale_max,
                random_slope_amp=right_trend_random_slope,
                curve_amp=right_trend_amp * 0.6,
                corr_len=right_trend_corr_len,
                taper_len=taper_len,
                min_gap=0.0,
            )
            sliding_surface_z = surface_z + sliding_depth
            z_coords = np.arange(nz, dtype=np.float64) * dz
            sliding_mask = np.abs(z_coords[:, None] - sliding_surface_z[None, :]) <= 0.5
            sliding_mask &= vs_model != air_vs
        if has_weak_layer:
            vs_model, weak_layer_mask, weak_layer_active_columns, weak_layer_thickness_profile = add_weak_layer(
                vs_model=vs_model,
                sliding_surface_z=sliding_surface_z,
                dx=dx,
                dz=dz,
                air_vs=air_vs,
                thickness=weak_layer_thickness,
                thickness_min=weak_layer_thickness_min,
                thickness_max=weak_layer_thickness_max,
                layer_style=weak_layer_type,
                anchor_indices=borehole_anchor_indices(np.arange(nx, dtype=np.float64) * dx),
                vs_reduction=weak_layer_vs_reduction,
                seed=seed + 130363,
            )
        else:
            weak_layer_type = "none"
            weak_layer_thickness_group = "none"
            weak_layer_thickness = 0.0
            weak_layer_vs_reduction = 0.0
            weak_layer_mask = np.zeros_like(vs_model, dtype=bool)
            weak_layer_active_columns = np.zeros(nx, dtype=bool)
            weak_layer_thickness_profile = np.zeros(nx, dtype=np.float64)
        weak_layer_vs_values = vs_model[weak_layer_mask]
        weak_vs_min = float(np.min(weak_layer_vs_values)) if weak_layer_vs_values.size else np.nan
        weak_vs_max = float(np.max(weak_layer_vs_values)) if weak_layer_vs_values.size else np.nan
        weak_vs_mean = float(np.mean(weak_layer_vs_values)) if weak_layer_vs_values.size else np.nan
        deep_fill_target_depth = max((nz - 1) * dz - float(np.min(surface_z)), dz)

        row = {
            "model_id": model_id,
            "model_name": model_name,
            "mat_file": os.path.basename(mat_path),
            "mat_path": os.path.relpath(mat_path, out_root),
            "png_file": os.path.basename(png_path),
            "png_path": os.path.relpath(png_path, out_root),
            "clean_png_file": os.path.basename(clean_png_path),
            "clean_png_path": os.path.relpath(clean_png_path, out_root),
            "weak_layer_png_file": os.path.basename(weak_layer_png_path),
            "weak_layer_png_path": os.path.relpath(weak_layer_png_path, out_root),
            "params_file": os.path.basename(params_path),
            "params_path": os.path.relpath(params_path, out_root),
            "surface_csv_file": os.path.basename(surface_csv_path),
            "surface_csv_path": os.path.relpath(surface_csv_path, out_root),
            "nx": nx,
            "nz": nz,
            "dx": dx,
            "dz": dz,
            "x_len": nx * dx,
            "z_len": nz * dz,
            "reference_elevation": REFERENCE_ELEVATION,
            "surface_top_padding_grids": surface_top_padding_grids,
            "surface_top_padding": surface_top_padding_grids * dz,
            "surface_und_amp": surface_und_amp,
            "surface_corr_len": surface_corr_len,
            "vs_depth_gradient_min": vs_depth_gradient_min,
            "vs_depth_gradient_max": vs_depth_gradient_max,
            "vs_depth_gradient": vs_depth_gradient,
            "und_amp": und_amp,
            "corr_len": corr_len,
            "seed": seed,
            "taper_len": taper_len,
            "unit_vs": ";".join(f"{vs:.3f}" for vs in unit_vs),
            "unit_vs_min": ";".join("" if np.isnan(vs) else f"{vs:.3f}" for vs in UNIT_VS_MIN),
            "unit_vs_max": ";".join("" if np.isnan(vs) else f"{vs:.3f}" for vs in UNIT_VS_MAX),
            "gravel_vs_formula": "Vs=e+fH+gH^2",
            "gravel_coeff_perturbation": gravel_coeff_perturbation,
            "gravel_vs_e": gravel_vs_e,
            "gravel_vs_f": gravel_vs_f,
            "gravel_vs_g": gravel_vs_g,
            "deep_fill_bottom_vs": deep_fill_bottom_vs,
            "deep_fill_target_depth_below_surface": deep_fill_target_depth,
            "deep_fill_random_amp": deep_fill_random_amp,
            "deep_fill_corr_len": deep_fill_corr_len,
            "deep_fill_x_corr_len": deep_fill_x_corr_len,
            "right_trend_scale_min": right_trend_scale_min,
            "right_trend_scale_max": right_trend_scale_max,
            "right_trend_random_slope": right_trend_random_slope,
            "right_trend_amp": right_trend_amp,
            "right_trend_corr_len": right_trend_corr_len,
            "weak_layer_type": weak_layer_type,
            "weak_layer_thickness_group": weak_layer_thickness_group,
            "weak_layer_thickness": weak_layer_thickness,
            "weak_layer_thickness_min_actual": float(np.min(weak_layer_thickness_profile)),
            "weak_layer_thickness_max_actual": float(np.max(weak_layer_thickness_profile)),
            "weak_layer_thickness_mean_actual": float(np.mean(weak_layer_thickness_profile)),
            "weak_layer_vs_reduction": weak_layer_vs_reduction,
            "weak_layer_vs_lower_bound": WEAK_LAYER_VS_LOWER_BOUND,
            "weak_layer_vs_upper_bound": WEAK_LAYER_VS_UPPER_BOUND,
            "weak_layer_vs_min_actual": weak_vs_min,
            "weak_layer_vs_max_actual": weak_vs_max,
            "weak_layer_vs_mean_actual": weak_vs_mean,
            "weak_layer_coverage": float(np.mean(weak_layer_active_columns)),
            "weak_layer_cell_count": int(np.sum(weak_layer_mask)),
            "sliding_surface_cell_count": int(np.sum(sliding_mask)),
            "borehole_anchor_cols": ";".join(str(int(i)) for i in borehole_anchor_indices(np.arange(nx, dtype=np.float64) * dx)),
            "borehole_anchor_x": ";".join(
                f"{x:.3f}" for x in (borehole_anchor_indices(np.arange(nx, dtype=np.float64) * dx) * dx)
            ),
        }

        scipy.io.savemat(
            mat_path,
            {
                "vs_model": vs_model,
                "surface_z": surface_z,
                "horizon_z": horizon_z,
                "sliding_surface_z": sliding_surface_z,
                "sliding_surface_mask": sliding_mask.astype(np.uint8),
                "weak_layer_mask": weak_layer_mask.astype(np.uint8),
                "weak_layer_active_columns": weak_layer_active_columns.astype(np.uint8),
                "weak_layer_thickness_profile": weak_layer_thickness_profile,
                "weak_layer_type": weak_layer_type,
                "weak_layer_thickness_group": weak_layer_thickness_group,
                "weak_layer_thickness": float(weak_layer_thickness),
                "weak_layer_thickness_min_actual": float(np.min(weak_layer_thickness_profile)),
                "weak_layer_thickness_max_actual": float(np.max(weak_layer_thickness_profile)),
                "weak_layer_thickness_mean_actual": float(np.mean(weak_layer_thickness_profile)),
                "weak_layer_vs_reduction": float(weak_layer_vs_reduction),
                "weak_layer_vs_lower_bound": float(WEAK_LAYER_VS_LOWER_BOUND),
                "weak_layer_vs_upper_bound": float(WEAK_LAYER_VS_UPPER_BOUND),
                "weak_layer_vs_min_actual": weak_vs_min,
                "weak_layer_vs_max_actual": weak_vs_max,
                "weak_layer_vs_mean_actual": weak_vs_mean,
                "weak_layer_coverage": float(np.mean(weak_layer_active_columns)),
                "surface_points": np.asarray(SURFACE_POINTS, dtype=np.float64),
                "reference_elevation": float(REFERENCE_ELEVATION),
                "surface_top_padding_grids": int(surface_top_padding_grids),
                "surface_top_padding": float(surface_top_padding_grids * dz),
                "surface_und_amp": float(surface_und_amp),
                "surface_corr_len": float(surface_corr_len),
                "vs_depth_gradient_min": float(vs_depth_gradient_min),
                "vs_depth_gradient_max": float(vs_depth_gradient_max),
                "vs_depth_gradient": float(vs_depth_gradient),
                "borehole_x": np.asarray([bh["x"] for bh in BOREHOLES], dtype=np.float64),
                "borehole_anchor_cols": borehole_anchor_indices(np.arange(nx, dtype=np.float64) * dx),
                "borehole_anchor_x": borehole_anchor_indices(np.arange(nx, dtype=np.float64) * dx).astype(np.float64) * dx,
                "borehole_elevation": np.asarray([bh["elevation"] for bh in BOREHOLES], dtype=np.float64),
                "borehole_thicknesses": np.asarray([bh["thicknesses"] for bh in BOREHOLES], dtype=np.float64),
                "borehole_sliding_depth": np.asarray([bh["sliding_depth"] for bh in BOREHOLES], dtype=np.float64),
                "unit_vs": np.asarray(unit_vs, dtype=np.float64),
                "unit_vs_min": np.asarray(UNIT_VS_MIN, dtype=np.float64),
                "unit_vs_max": np.asarray(UNIT_VS_MAX, dtype=np.float64),
                "gravel_vs_formula": "Vs=e+fH+gH^2",
                "gravel_coeff_perturbation": float(gravel_coeff_perturbation),
                "gravel_vs_e": float(gravel_vs_e),
                "gravel_vs_f": float(gravel_vs_f),
                "gravel_vs_g": float(gravel_vs_g),
                "deep_fill_bottom_vs": float(deep_fill_bottom_vs),
                "deep_fill_target_depth_below_surface": float(deep_fill_target_depth),
                "deep_fill_random_amp": float(deep_fill_random_amp),
                "deep_fill_corr_len": float(deep_fill_corr_len),
                "deep_fill_x_corr_len": float(deep_fill_x_corr_len),
                "right_trend_scale_min": float(right_trend_scale_min),
                "right_trend_scale_max": float(right_trend_scale_max),
                "right_trend_random_slope": float(right_trend_random_slope),
                "right_trend_amp": float(right_trend_amp),
                "right_trend_corr_len": float(right_trend_corr_len),
                "unit_names": np.asarray(UNIT_NAMES, dtype=object),
                "nx": int(nx),
                "nz": int(nz),
                "dx": float(dx),
                "dz": float(dz),
                "air_vs": float(air_vs),
                "undulate": True,
                "und_amp": und_amp,
                "corr_len": corr_len,
                "seed": seed,
                "taper_len": taper_len,
            },
        )

        non_air_vs = vs_model[vs_model != air_vs]
        stats_lines = [
            f"seed={seed}, und_amp={und_amp:.3f} m",
            f"weak layer={weak_layer_type}, H={weak_layer_thickness:.2f} m, dVs={weak_layer_vs_reduction:.0%}",
            f"Vs={np.min(non_air_vs):.0f}-{np.max(non_air_vs):.0f} m/s, target={deep_fill_bottom_vs:.0f}",
        ]
        save_preview(
            vs_model=vs_model,
            surface_z=surface_z,
            horizon_z=horizon_z,
            sliding_surface_z=sliding_surface_z,
            sliding_mask=sliding_mask,
            dx=dx,
            dz=dz,
            out_png=png_path,
            stats_lines=stats_lines,
            show_sliding_surface=False,
        )
        save_preview(
            vs_model=vs_model,
            surface_z=surface_z,
            horizon_z=horizon_z,
            sliding_surface_z=sliding_surface_z,
            sliding_mask=sliding_mask,
            dx=dx,
            dz=dz,
            out_png=weak_layer_png_path,
            stats_lines=stats_lines,
            show_sliding_surface=True,
        )
        save_clean_preview(vs_model, clean_png_path)
        write_params_text(params_path, row)
        write_surface_csv(surface_csv_path, surface_z, dx, nz * dz)
        rows.append(row)

        print(
            f"{model_name}: seed={seed}, und_amp={und_amp:.3f}, "
            f"corr_len={corr_len:.3f}, taper_len={taper_len:.3f}, "
            f"weak_layer={weak_layer_type}, thickness={weak_layer_thickness:.3f}, "
            f"weak_layer_vs_reduction={weak_layer_vs_reduction:.3f}"
        )

    csv_path = os.path.join(out_root, "vs_model_parameters.csv")
    try:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    except PermissionError:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        csv_path = os.path.join(out_root, f"vs_model_parameters_{timestamp}.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    print(f"Saved MAT files: {mat_dir}")
    print(f"Saved PNG files: {png_dir}")
    print(f"Saved clean PNG files: {clean_png_dir}")
    print(f"Saved weak layer PNG files: {weak_layer_png_dir}")
    print(f"Saved per-model params: {params_dir}")
    print(f"Saved surface CSV files: {surface_dir}")
    print(f"Saved parameter table: {csv_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate borehole-constrained random 2D Vs models.")
    parser.add_argument("--out_root", type=str, required=True)
    parser.add_argument("--num_models", type=int, default=1000)
    parser.add_argument(
        "--model_family",
        choices=("no_anomaly", "weak_layer"),
        required=True,
        help="Generate background-only models or models containing a low-Vs layer.",
    )
    parser.add_argument("--start_id", type=int, default=1)
    parser.add_argument("--master_seed", type=int, default=42)
    parser.add_argument(
        "--replay_manifest",
        type=str,
        default=None,
        help="Optional parameter CSV used to reconstruct the published models.",
    )
    parser.add_argument("--nx", type=int, default=280)
    parser.add_argument("--nz", type=int, default=140)
    parser.add_argument("--dx", type=float, default=1.0)
    parser.add_argument("--dz", type=float, default=1.0)
    parser.add_argument("--air_vs", type=float, default=0.0)
    parser.add_argument("--surface_top_padding_grids", type=int, default=10)
    parser.add_argument("--surface_und_amp", type=float, default=0.8, help="Small random surface perturbation amplitude in meters.")
    parser.add_argument("--surface_corr_len", type=float, default=35.0, help="Surface perturbation horizontal correlation length in meters.")
    parser.add_argument("--vs_depth_gradient_min", type=float, default=DEFAULT_VS_DEPTH_GRADIENT_MIN)
    parser.add_argument("--vs_depth_gradient_max", type=float, default=DEFAULT_VS_DEPTH_GRADIENT_MAX)
    parser.add_argument("--gravel_coeff_perturbation", type=float, default=DEFAULT_GRAVEL_COEFF_PERTURBATION)
    parser.add_argument("--deep_fill_bottom_vs", type=float, default=DEFAULT_DEEP_FILL_BOTTOM_VS)
    parser.add_argument("--deep_fill_random_amp", type=float, default=DEFAULT_DEEP_FILL_RANDOM_AMP)
    parser.add_argument("--deep_fill_corr_len", type=float, default=DEFAULT_DEEP_FILL_CORR_LEN)
    parser.add_argument("--deep_fill_x_corr_len", type=float, default=DEFAULT_DEEP_FILL_X_CORR_LEN)
    parser.add_argument("--right_trend_scale_min", type=float, default=DEFAULT_RIGHT_TREND_SCALE_MIN)
    parser.add_argument("--right_trend_scale_max", type=float, default=DEFAULT_RIGHT_TREND_SCALE_MAX)
    parser.add_argument("--right_trend_random_slope", type=float, default=DEFAULT_RIGHT_TREND_RANDOM_SLOPE)
    parser.add_argument("--right_trend_amp", type=float, default=DEFAULT_RIGHT_TREND_AMP)
    parser.add_argument("--right_trend_corr_len", type=float, default=DEFAULT_RIGHT_TREND_CORR_LEN)
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting existing output files.")
    args = parser.parse_args()

    generate_batch(
        out_root=args.out_root,
        num_models=args.num_models,
        nx=args.nx,
        nz=args.nz,
        dx=args.dx,
        dz=args.dz,
        air_vs=args.air_vs,
        surface_top_padding_grids=args.surface_top_padding_grids,
        surface_und_amp=args.surface_und_amp,
        surface_corr_len=args.surface_corr_len,
        vs_depth_gradient_min=args.vs_depth_gradient_min,
        vs_depth_gradient_max=args.vs_depth_gradient_max,
        gravel_coeff_perturbation=args.gravel_coeff_perturbation,
        deep_fill_bottom_vs=args.deep_fill_bottom_vs,
        deep_fill_random_amp=args.deep_fill_random_amp,
        deep_fill_corr_len=args.deep_fill_corr_len,
        deep_fill_x_corr_len=args.deep_fill_x_corr_len,
        right_trend_scale_min=args.right_trend_scale_min,
        right_trend_scale_max=args.right_trend_scale_max,
        right_trend_random_slope=args.right_trend_random_slope,
        right_trend_amp=args.right_trend_amp,
        right_trend_corr_len=args.right_trend_corr_len,
        overwrite=args.overwrite,
        model_family=args.model_family,
        start_id=args.start_id,
        master_seed=args.master_seed,
        replay_manifest=args.replay_manifest,
    )


if __name__ == "__main__":
    main()
