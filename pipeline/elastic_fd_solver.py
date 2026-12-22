import math
import os
import struct
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import numpy as np

import fd_core as base

try:
    import torch
except ImportError:
    torch = None


@dataclass
class MultiSourceConfig(base.FDConfig):
    # Keep grid/material/PML settings from base FDConfig unless overwritten below.
    n: int = 280  # legacy square-grid alias, overridden by nx/nz below
    nx: int = 280
    nz: int = 140
    dx: float = 1.0
    dz: float = 1.0
    model_mat_path: str = "vmodel_slope_borehole_280x140_dx1.mat"
    source_ix: int = 200
    source_iz: int = 60
    total_time_s: float = 20.0
    dt: float = 1.5e-4
    snapshot_time_s: float = 0.130
    snapshot_divisions: int = 6

    # Receiver settings: sparse line matching the requested field-style geometry.
    receiver_count: int = 7
    receiver_spacing_m: float = 1.0
    receiver_min_offset_m: float = 2.0
    receiver_depth_idx: int = 35
    receiver_x_indices: tuple = (0, 65, 91, 115, 142, 174, 191)
    receiver_depth_below_surface_m: float = 1.0

    # Random source settings
    num_sources: int = 3000
    source_top_margin_cells: int = 5
    source_margin_cells: int = 5
    source_amp_min: float = 0.01
    source_amp_max: float = 1.0
    source_freq_min_hz: float = 1.0
    source_freq_max_hz: float = 20.0
    # Background-noise source model.  Sources are drawn below the local
    # free surface and their force direction is random in the x-z plane.
    # Use "volume_vertical" to reproduce the previous source model.
    source_distribution_mode: str = "shallow_random_2d"
    source_depth_min_below_surface_m: float = 5.0
    source_depth_max_below_surface_m: Optional[float] = None
    random_seed: int = 20260408
    output_dir: str = "output_multisource_20s"

    # Viscoelastic attenuation: three GSLS mechanisms approximate the target
    # Qp/Qs fields over the active-source band.
    attenuation_enabled: bool = False
    attenuation_mechanisms: int = 3
    attenuation_fmin_hz: float = 1.0
    attenuation_reference_frequency_hz: float = 10.0
    attenuation_fmax_hz: float = 20.0
    attenuation_q_min: float = 2.0
    attenuation_packed_update: bool = True
    air_mask_packed_update: bool = True
    # Optional fast GPU source injection.  Kept opt-in until benchmarked
    # against the legacy advanced-index assignment for this project.
    source_injection_optimized: bool = False

    # Batch concatenation only consumes the vertical receiver velocity.  This
    # switch avoids allocating/saving diagnostic products that cannot feed back
    # into the finite-difference update.
    record_v_only: bool = False

    # SAC export settings (Vy as Z component)
    export_sac: bool = True
    sac_output_subdir: str = "sac_vy"
    sac_start_time: str = "2025-08-09T03:50:00"
    sac_network: str = "SIM"
    sac_station_prefix: str = "R"
    sac_component: str = "GHZ"


def build_random_sources(cfg, rng):
    n_phys_x, n_phys_z = base._physical_shape(cfg)
    margin = int(cfg.source_margin_cells)  # left/right/bottom
    top_margin = int(cfg.source_top_margin_cells)
    if margin < 0 or top_margin < 0:
        raise ValueError("source_margin_cells and source_top_margin_cells must be >= 0.")
    if 2 * margin >= n_phys_x:
        raise ValueError("source_margin_cells too large for x-direction current grid size.")
    if top_margin + margin >= n_phys_z:
        raise ValueError("source_top_margin_cells/source_margin_cells too large for z-direction current grid size.")

    surface_z = None
    try:
        surface_z = _load_receiver_surface_z(cfg, n_phys_x)
    except Exception:
        surface_z = None

    source_mode = str(getattr(cfg, "source_distribution_mode", "volume_vertical")).strip().lower()
    valid_source_modes = {"volume_vertical", "shallow_vertical", "shallow_random_2d"}
    if source_mode not in valid_source_modes:
        raise ValueError(f"Unsupported source_distribution_mode={source_mode!r}; expected one of {sorted(valid_source_modes)}.")
    shallow_sources = source_mode.startswith("shallow_")
    random_2d_force = source_mode == "shallow_random_2d"
    if shallow_sources and surface_z is None:
        raise RuntimeError("Shallow source modes require MAT field surface_z (or a valid velocity-derived surface).")

    if surface_z is not None:
        shallow_min_m = float(getattr(cfg, "source_depth_min_below_surface_m", 0.0))
        shallow_max_raw = getattr(cfg, "source_depth_max_below_surface_m", None)
        shallow_max_m = None if shallow_max_raw is None else float(shallow_max_raw)
        if shallow_sources and (shallow_min_m < 0.0 or (shallow_max_m is not None and shallow_max_m < shallow_min_m)):
            raise ValueError("source_depth_min_below_surface_m/source_depth_max_below_surface_m are invalid.")
        candidate_ix = []
        candidate_iz = []
        for ix0 in range(margin, n_phys_x - margin):
            surface_iz = int(round(float(surface_z[ix0]) / float(cfg.dz)))
            z_start = surface_iz + top_margin
            z_stop = n_phys_z - margin
            if shallow_sources:
                # Bound against the true (possibly non-grid-aligned) surface
                # elevation, not merely against its rounded grid index.
                surface_z_m = float(surface_z[ix0])
                z_start = max(z_start, int(math.ceil((surface_z_m + shallow_min_m) / float(cfg.dz))))
                if shallow_max_m is not None:
                    z_stop = min(z_stop, int(math.floor((surface_z_m + shallow_max_m) / float(cfg.dz))) + 1)
            if z_start < z_stop:
                nz_here = z_stop - z_start
                candidate_ix.append(np.full(nz_here, ix0, dtype=np.int64))
                candidate_iz.append(np.arange(z_start, z_stop, dtype=np.int64))
        if not candidate_ix:
            raise ValueError("No valid source cells after applying the selected surface-relative source-depth bounds.")
        candidate_ix = np.concatenate(candidate_ix)
        candidate_iz = np.concatenate(candidate_iz)
        total_candidates = int(candidate_ix.size)
    else:
        valid_nx = n_phys_x - 2 * margin
        valid_nz = n_phys_z - top_margin - margin
        total_candidates = valid_nx * valid_nz

    ns = int(cfg.num_sources)
    if ns > total_candidates:
        raise ValueError(f"num_sources={ns} exceeds available cells={total_candidates}.")

    pick = rng.choice(total_candidates, size=ns, replace=False)
    if surface_z is not None:
        ix = candidate_ix[pick].astype(np.int64)
        iz = candidate_iz[pick].astype(np.int64)
    else:
        ix = (pick // valid_nz + margin).astype(np.int64)
        iz = (pick % valid_nz + top_margin).astype(np.int64)

    t0 = rng.uniform(0.0, float(cfg.total_time_s), size=ns).astype(np.float64)
    amp = rng.uniform(float(cfg.source_amp_min), float(cfg.source_amp_max), size=ns).astype(np.float64)
    freq = rng.uniform(float(cfg.source_freq_min_hz), float(cfg.source_freq_max_hz), size=ns).astype(np.float64)
    if random_2d_force:
        force_angle_rad = rng.uniform(0.0, 2.0 * math.pi, size=ns).astype(np.float64)
        force_x = np.cos(force_angle_rad)
        force_z = np.sin(force_angle_rad)
    else:
        force_angle_rad = np.full(ns, 0.5 * math.pi, dtype=np.float64)
        force_x = np.zeros(ns, dtype=np.float64)
        force_z = np.ones(ns, dtype=np.float64)

    if surface_z is not None:
        depth_below_surface_m = iz.astype(np.float64) * float(cfg.dz) - surface_z[ix]
    else:
        depth_below_surface_m = np.full(ns, np.nan, dtype=np.float64)

    return {
        "ix": ix,
        "iz": iz,
        "t0": t0,
        "amp": amp,
        "freq": freq,
        "force_angle_rad": force_angle_rad,
        "force_x": force_x,
        "force_z": force_z,
        "depth_below_surface_m": depth_below_surface_m,
        "source_distribution_mode": source_mode,
    }


def _build_gsls_parameters(q, cfg):
    """Return relaxed-modulus factors, mechanism strengths and decay factors.

    A three-mechanism generalized standard linear solid is fitted at the
    configured reference frequency. Values below attenuation_q_min are clipped
    only for the constitutive update; the raw Qp/Qs fields remain saved in the
    output Q-model file for traceability.
    """
    q = np.asarray(q, dtype=np.float64)
    nmech = int(getattr(cfg, "attenuation_mechanisms", 3))
    if nmech <= 0:
        raise ValueError("attenuation_mechanisms must be positive.")
    fmin = float(getattr(cfg, "attenuation_fmin_hz", 2.0))
    fref = float(getattr(cfg, "attenuation_reference_frequency_hz", 6.0))
    fmax = float(getattr(cfg, "attenuation_fmax_hz", 12.0))
    if min(fmin, fref, fmax) <= 0.0 or fmin > fmax:
        raise ValueError("Invalid GSLS frequency band/reference frequency.")
    if nmech == 1:
        frequencies = np.asarray([fref], dtype=np.float64)
    elif nmech == 3:
        frequencies = np.asarray([fmin, fref, fmax], dtype=np.float64)
    else:
        frequencies = np.geomspace(fmin, fmax, nmech, dtype=np.float64)

    x = fref / frequencies
    loss_basis = float(np.sum(x / (1.0 + x * x)))
    storage_basis = float(np.sum((x * x) / (1.0 + x * x)))
    solid = np.isfinite(q) & (q > 0.0)
    q_effective = np.maximum(q, float(getattr(cfg, "attenuation_q_min", 2.0)))
    strength_scale = np.zeros_like(q, dtype=np.float64)
    denominator = q_effective * loss_basis - storage_basis
    if np.any(solid & (denominator <= 0.0)):
        raise ValueError("GSLS Q is too small for the configured mechanism band.")
    strength_scale[solid] = 1.0 / denominator[solid]
    strengths = np.broadcast_to(strength_scale, (nmech,) + q.shape).copy()
    relaxed_factor = 1.0 / (1.0 + np.sum(strengths, axis=0))
    relaxation_decay = np.exp(-2.0 * np.pi * frequencies * float(cfg.dt))
    return relaxed_factor, strengths, relaxation_decay


def _gsls_stress_update_numpy(stress, memories, modulus, strain_increment, pml_decay, relaxed_factor, strengths, relaxation_decay, interior):
    """Apply one GSLS stress-component update on the active computational cells."""
    old_stress = stress[interior].copy()
    pml_old_stress = pml_decay * old_stress
    correction = np.zeros_like(old_stress)
    relaxed_modulus = modulus * relaxed_factor[interior]
    for m in range(memories.shape[0]):
        old_memory = memories[m][interior].copy()
        pml_old_memory = pml_decay * old_memory
        new_memory = (
            pml_old_memory * float(relaxation_decay[m])
            + relaxed_modulus * strengths[m][interior] * strain_increment
        )
        memories[m][interior] = new_memory
        correction += new_memory - pml_old_memory
    stress[interior] = pml_old_stress + relaxed_modulus * strain_increment + correction


def _gsls_stress_update_torch(stress, memories, modulus, strain_increment, pml_decay, relaxed_factor, strengths, relaxation_decay, interior):
    """Torch counterpart of _gsls_stress_update_numpy."""
    old_stress = stress[interior]
    pml_old_stress = pml_decay * old_stress
    correction = torch.zeros_like(old_stress)
    relaxed_modulus = modulus * relaxed_factor[interior]
    for m in range(memories.shape[0]):
        old_memory = memories[m][interior].clone()
        pml_old_memory = pml_decay * old_memory
        new_memory = (
            pml_old_memory * relaxation_decay[m]
            + relaxed_modulus * strengths[m][interior] * strain_increment
        )
        memories[m][interior] = new_memory
        correction = correction + new_memory - pml_old_memory
    stress[interior] = pml_old_stress + relaxed_modulus * strain_increment + correction


def _gsls_stress_update_torch_packed(stress, memories, moduli, strain_increment, pml_decay, relaxed_factors, strengths, relaxation_decay, interior):
    """Fused update for all 3 GSLS mechanisms and 6 split stress components."""
    idx = (slice(None),) + interior
    old_stress = stress[idx]
    pml_old_stress = pml_decay * old_stress
    relaxed_moduli = moduli[idx] * relaxed_factors[idx]

    memory_idx = (slice(None), slice(None)) + interior
    old_memory = memories[memory_idx]
    pml_old_memory = pml_decay.unsqueeze(0) * old_memory
    new_memory = (
        pml_old_memory * relaxation_decay[:, None, None, None]
        + relaxed_moduli.unsqueeze(0) * strengths[memory_idx] * strain_increment.unsqueeze(0)
    )
    memories[memory_idx] = new_memory
    stress[idx] = pml_old_stress + relaxed_moduli * strain_increment + (new_memory - pml_old_memory).sum(dim=0)


def _inject_multi_sources(U, V, t, src_ix_comp, src_iz_comp, src):
    """Inject one Ricker force pulse per source into horizontal/vertical velocity."""
    tau = math.pi * src["freq"] * (t - src["t0"])
    val = src["amp"] * (1.0 - 2.0 * (tau**2)) * np.exp(-(tau**2))
    force_x = np.asarray(src.get("force_x", np.zeros_like(val)), dtype=np.float64)
    force_z = np.asarray(src.get("force_z", np.ones_like(val)), dtype=np.float64)
    np.add.at(U, (src_ix_comp, src_iz_comp), force_x * val)
    np.add.at(V, (src_ix_comp, src_iz_comp), force_z * val)


def _load_receiver_surface_z(cfg, n_phys_x):
    model_path = base._mat_model_path(cfg)
    try:
        import scipy.io as sio

        data = sio.loadmat(model_path)
    except Exception as exc:
        raise RuntimeError(f"Failed to read receiver surface from {model_path}: {exc}") from exc

    if "surface_z" in data:
        surface_z = np.asarray(data["surface_z"], dtype=np.float64).reshape(-1)
        if surface_z.size == int(n_phys_x):
            return surface_z

    if "vmodel" not in data:
        raise RuntimeError("Model MAT must contain surface_z or vmodel to place receivers below surface.")

    vp = np.asarray(data["vmodel"], dtype=np.float64)
    if vp.ndim != 2:
        raise RuntimeError(f"Expected 2D vmodel, got shape={vp.shape}.")

    # Convert likely [z, x] models to [x, z], matching the solver orientation.
    if vp.shape[1] == int(n_phys_x):
        vp = vp.T
    elif vp.shape[0] != int(n_phys_x):
        vp = base._resample_2d_to_shape(vp, base._physical_shape(cfg))

    surface_z = np.empty((int(n_phys_x),), dtype=np.float64)
    for ix in range(int(n_phys_x)):
        nonzero = np.flatnonzero(vp[ix, :] > 0.0)
        if nonzero.size == 0:
            raise RuntimeError(f"No nonzero velocity cell found at receiver x-index {ix}.")
        surface_z[ix] = float(nonzero[0]) * float(cfg.dz)
    return surface_z


def _receiver_depth_array(rec_z, nrec):
    arr = np.asarray(rec_z, dtype=np.int64)
    if arr.ndim == 0:
        return np.full((int(nrec),), int(arr), dtype=np.int64)
    arr = arr.reshape(-1)
    if arr.size != int(nrec):
        raise ValueError(f"receiver depth count {arr.size} != receiver count {nrec}.")
    return arr


def _validate_receiver_velocity_nonzero(cfg, rec_ix, rec_z):
    model = base._load_mat_model_if_enabled(cfg)
    if model is None:
        return

    vp = np.asarray(model[0], dtype=np.float64)
    rec_ix = np.asarray(rec_ix, dtype=np.int64).reshape(-1)
    rec_z = _receiver_depth_array(rec_z, rec_ix.size)

    bad = []
    for i, (ix, iz) in enumerate(zip(rec_ix, rec_z), start=1):
        if ix < 0 or ix >= vp.shape[0] or iz < 0 or iz >= vp.shape[1]:
            bad.append((i, int(ix), int(iz), None))
            continue
        v = float(vp[int(ix), int(iz)])
        if (not np.isfinite(v)) or abs(v) <= 0.0:
            bad.append((i, int(ix), int(iz), v))

    if bad:
        details = "; ".join(
            f"R{i}: ix={ix}, iz={iz}, Vp={'out_of_bounds' if v is None else v}"
            for i, ix, iz, v in bad
        )
        raise ValueError(
            "Receiver velocity check failed: one or more receivers are placed on zero-velocity "
            f"cells. Please move them into the velocity layer. {details}"
        )


def build_center_symmetric_receivers(cfg):
    n_phys_x, _ = base._physical_shape(cfg)
    custom_ix = tuple(getattr(cfg, "receiver_x_indices", ()) or ())
    if custom_ix:
        rec_ix = np.asarray(custom_ix, dtype=np.int64)
        if np.any(rec_ix < 0) or np.any(rec_ix >= n_phys_x):
            raise ValueError(
                f"receiver_x_indices out of bounds for nx={n_phys_x}: {custom_ix}"
            )

        surface_z = _load_receiver_surface_z(cfg, n_phys_x)
        depth_below_m = float(getattr(cfg, "receiver_depth_below_surface_m", 0.0))
        rec_z = np.rint((surface_z[rec_ix] + depth_below_m) / float(cfg.dz)).astype(np.int64)
        _, n_phys_z = base._physical_shape(cfg)
        if np.any(rec_z < 0) or np.any(rec_z >= n_phys_z):
            raise ValueError(
                f"computed receiver depths out of bounds for nz={n_phys_z}: {rec_z.tolist()}"
            )
        _validate_receiver_velocity_nonzero(cfg, rec_ix, rec_z)
        return rec_ix, rec_z

    nrec = int(cfg.receiver_count)
    if nrec <= 0:
        raise ValueError("receiver_count must be a positive integer.")

    spacing_cells = int(round(float(cfg.receiver_spacing_m) / float(cfg.dx)))
    if spacing_cells <= 0:
        raise ValueError("receiver_spacing_m maps to <=0 cells; check dx and receiver_spacing_m.")

    center_ix = n_phys_x // 2
    if nrec % 2 == 1:
        half = nrec // 2
        offsets = np.arange(-half, half + 1, dtype=np.float64) * spacing_cells
    else:
        # Even receiver count: place the line symmetric around the center,
        # with no receiver exactly at the center.
        half = nrec // 2
        offsets = (np.arange(-half, half, dtype=np.float64) + 0.5) * spacing_cells

    rec_ix = np.round(center_ix + offsets).astype(np.int64)

    if rec_ix[0] < 0 or rec_ix[-1] >= n_phys_x:
        raise ValueError(
            "Center-symmetric receiver line exceeds model bounds. "
            f"Current settings: receiver_count={nrec}, receiver_spacing_m={cfg.receiver_spacing_m}, "
            f"dx={cfg.dx}, mapped spacing_cells={spacing_cells}, nx={n_phys_x}."
        )
    rec_z = int(cfg.receiver_depth_idx)
    _validate_receiver_velocity_nonzero(cfg, rec_ix, rec_z)
    return rec_ix.astype(np.int64), rec_z


def _build_snapshot_schedule(cfg):
    k_steps = int(round(cfg.total_time_s / cfg.dt))
    ndiv = max(int(cfg.snapshot_divisions), 1)
    target_times = np.linspace(float(cfg.total_time_s) / ndiv, float(cfg.total_time_s), ndiv, dtype=np.float64)
    snap_ks = []
    snap_times = []
    for t in target_times:
        k = int(round(t / cfg.dt)) - 1
        k = max(0, min(k_steps - 1, k))
        if len(snap_ks) == 0 or k != snap_ks[-1]:
            snap_ks.append(k)
            snap_times.append((k + 1) * cfg.dt)
    return snap_ks, np.asarray(snap_times, dtype=np.float64)


def simulate_multi_source_numpy(cfg, rec_ix, rec_z, src, progress_desc="FD multi-source (numpy)"):
    k_steps = int(round(cfg.total_time_s / cfg.dt))
    record_v_only = bool(getattr(cfg, "record_v_only", False))
    snap_ks, snap_times_s = _build_snapshot_schedule(cfg)
    if record_v_only:
        snap_ks, snap_times_s = [], np.empty((0,), dtype=np.float64)
    snap_index = {k: i for i, k in enumerate(snap_ks)}
    c1, c2 = 1.125, -0.04166667

    n_phys_x, n_phys_z, nabs, nx, nz, x0, z0 = base._expanded_grid_shape(cfg)
    rec_ix = np.asarray(rec_ix, dtype=np.int64)
    rec_z = _receiver_depth_array(rec_z, rec_ix.size)
    rec_ix_comp = rec_ix + x0
    rec_z_comp = rec_z + z0
    src_ix_comp = src["ix"] + x0
    src_iz_comp = src["iz"] + z0

    vp, density, lame1, lame2 = base._setup_material_numpy(cfg, n_phys_x, n_phys_z, nabs)
    dx_grid, dy_grid = base._build_pml_numpy(cfg, vp, n_phys_x, n_phys_z, nabs, nx, nz)

    zeros = lambda: np.zeros((nx, nz), dtype=np.float64)
    U_x, V_x, P_x, Q_x, R_x = zeros(), zeros(), zeros(), zeros(), zeros()
    U_y, V_y, P_y, Q_y, R_y = zeros(), zeros(), zeros(), zeros(), zeros()
    U, V, P, Q, R = zeros(), zeros(), zeros(), zeros(), zeros()
    attenuation_enabled = bool(getattr(cfg, "attenuation_enabled", False))
    if attenuation_enabled:
        vs_model = np.sqrt(np.maximum(lame2 / density, 0.0))
        qp_model, qs_model = base.estimate_qp_qs_from_vp_vs(vp, vs_model)
        p_relaxed, p_strengths, p_decay = _build_gsls_parameters(qp_model, cfg)
        s_relaxed, s_strengths, s_decay = _build_gsls_parameters(qs_model, cfg)
        nmech = int(cfg.attenuation_mechanisms)
        memory_zeros = lambda: np.zeros((nmech, nx, nz), dtype=np.float64)
        P_x_mem, P_y_mem, Q_x_mem = memory_zeros(), memory_zeros(), memory_zeros()
        Q_y_mem, R_x_mem, R_y_mem = memory_zeros(), memory_zeros(), memory_zeros()
    air_mask = vp <= 0.0

    i0 = slice(3, nx - 4)
    ip1 = slice(4, nx - 3)
    ip2 = slice(5, nx - 2)
    im1 = slice(2, nx - 5)
    im2 = slice(1, nx - 6)
    j0 = slice(3, nz - 4)
    jp1 = slice(4, nz - 3)
    jp2 = slice(5, nz - 2)
    jm1 = slice(2, nz - 5)
    jm2 = slice(1, nz - 6)

    density_i = density[i0, j0]
    inv_density_i = 1.0 / density_i
    lame1_i = lame1[i0, j0]
    lame2_i = lame2[i0, j0]
    dx_i = dx_grid[i0, j0]
    dy_i = dy_grid[i0, j0]
    damp_x_i, damp_z_i = base._compute_pml_effective_damping(cfg, dx_i, dy_i)

    ax = (1.0 - 0.5 * cfg.dt * damp_x_i) / (1.0 + 0.5 * cfg.dt * damp_x_i)
    bx = 1.0 / (1.0 + 0.5 * cfg.dt * damp_x_i)
    ay = (1.0 - 0.5 * cfg.dt * damp_z_i) / (1.0 + 0.5 * cfg.dt * damp_z_i)
    by = 1.0 / (1.0 + 0.5 * cfg.dt * damp_z_i)

    nrec = rec_ix.size
    seismogram_u = None if record_v_only else np.zeros((k_steps, nrec), dtype=np.float64)
    seismogram_v = np.zeros((k_steps, nrec), dtype=np.float64)
    disp_record = None if record_v_only else np.zeros((k_steps, nrec), dtype=np.float64)
    disp_cum = None if record_v_only else np.zeros(nrec, dtype=np.float64)
    vx_snaps = [None] * len(snap_ks)
    vy_snaps = [None] * len(snap_ks)

    for k in base._iter_steps(k_steps, progress_desc):
        dP_dx = c1 * (P[ip1, j0] - P[i0, j0]) + c2 * (P[ip2, j0] - P[im1, j0])
        dR_dz_u = c1 * (R[i0, j0] - R[i0, jm1]) + c2 * (R[i0, jp1] - R[i0, jm2])
        dR_dx_v = c1 * (R[i0, j0] - R[im1, j0]) + c2 * (R[ip1, j0] - R[im2, j0])
        dQ_dz = c1 * (Q[i0, jp1] - Q[i0, j0]) + c2 * (Q[i0, jp2] - Q[i0, jm1])

        U_x[i0, j0] = ax * U_x[i0, j0] + bx * inv_density_i * (cfg.dt / cfg.dx) * dP_dx
        U_y[i0, j0] = ay * U_y[i0, j0] + by * inv_density_i * (cfg.dt / cfg.dz) * dR_dz_u
        U[i0, j0] = U_x[i0, j0] + U_y[i0, j0]

        V_x[i0, j0] = ax * V_x[i0, j0] + bx * inv_density_i * (cfg.dt / cfg.dx) * dR_dx_v
        V_y[i0, j0] = ay * V_y[i0, j0] + by * inv_density_i * (cfg.dt / cfg.dz) * dQ_dz
        V[i0, j0] = V_x[i0, j0] + V_y[i0, j0]

        t = (k + 1) * cfg.dt
        _inject_multi_sources(U, V, t, src_ix_comp, src_iz_comp, src)
        for arr in (U_x, U_y, V_x, V_y, U, V):
            arr[air_mask] = 0.0

        dU_dx = c1 * (U[i0, j0] - U[im1, j0]) + c2 * (U[ip1, j0] - U[im2, j0])
        dV_dz = c1 * (V[i0, j0] - V[i0, jm1]) + c2 * (V[i0, jp1] - V[i0, jm2])
        dV_dx_r = c1 * (V[ip1, j0] - V[i0, j0]) + c2 * (V[ip2, j0] - V[im1, j0])
        dU_dz_r = c1 * (U[i0, jp1] - U[i0, j0]) + c2 * (U[i0, jp2] - U[i0, jm1])

        if attenuation_enabled:
            eps_ux = bx * (cfg.dt / cfg.dx) * dU_dx
            eps_vz = by * (cfg.dt / cfg.dz) * dV_dz
            eps_vx = bx * (cfg.dt / cfg.dx) * dV_dx_r
            eps_uz = by * (cfg.dt / cfg.dz) * dU_dz_r
            _gsls_stress_update_numpy(P_x, P_x_mem, lame1_i + 2.0 * lame2_i, eps_ux, ax, p_relaxed, p_strengths, p_decay, (i0, j0))
            _gsls_stress_update_numpy(P_y, P_y_mem, lame1_i, eps_vz, ay, p_relaxed, p_strengths, p_decay, (i0, j0))
            _gsls_stress_update_numpy(Q_x, Q_x_mem, lame1_i, eps_ux, ax, p_relaxed, p_strengths, p_decay, (i0, j0))
            _gsls_stress_update_numpy(Q_y, Q_y_mem, lame1_i + 2.0 * lame2_i, eps_vz, ay, p_relaxed, p_strengths, p_decay, (i0, j0))
            _gsls_stress_update_numpy(R_x, R_x_mem, lame2_i, eps_vx, ax, s_relaxed, s_strengths, s_decay, (i0, j0))
            _gsls_stress_update_numpy(R_y, R_y_mem, lame2_i, eps_uz, ay, s_relaxed, s_strengths, s_decay, (i0, j0))
        else:
            P_x[i0, j0] = ax * P_x[i0, j0] + bx * (lame1_i + 2.0 * lame2_i) * (cfg.dt / cfg.dx) * dU_dx
            P_y[i0, j0] = ay * P_y[i0, j0] + by * lame1_i * (cfg.dt / cfg.dz) * dV_dz
            Q_x[i0, j0] = ax * Q_x[i0, j0] + bx * lame1_i * (cfg.dt / cfg.dx) * dU_dx
            Q_y[i0, j0] = ay * Q_y[i0, j0] + by * (lame1_i + 2.0 * lame2_i) * (cfg.dt / cfg.dz) * dV_dz
            R_x[i0, j0] = ax * R_x[i0, j0] + bx * lame2_i * (cfg.dt / cfg.dx) * dV_dx_r
            R_y[i0, j0] = ay * R_y[i0, j0] + by * lame2_i * (cfg.dt / cfg.dz) * dU_dz_r
        P[i0, j0] = P_x[i0, j0] + P_y[i0, j0]
        Q[i0, j0] = Q_x[i0, j0] + Q_y[i0, j0]
        R[i0, j0] = R_x[i0, j0] + R_y[i0, j0]
        for arr in (P_x, P_y, Q_x, Q_y, R_x, R_y, P, Q, R):
            arr[air_mask] = 0.0

        v_rec = V[rec_ix_comp, rec_z_comp]
        seismogram_v[k, :] = v_rec
        if not record_v_only:
            u_rec = U[rec_ix_comp, rec_z_comp]
            seismogram_u[k, :] = u_rec
            disp_cum += v_rec * cfg.dt
            disp_record[k, :] = disp_cum

        si = snap_index.get(k)
        if si is not None:
            vx_snaps[si] = U[x0 : x0 + n_phys_x, z0 : z0 + n_phys_z].copy()
            vy_snaps[si] = V[x0 : x0 + n_phys_x, z0 : z0 + n_phys_z].copy()

    for i in range(len(snap_ks)):
        if vx_snaps[i] is None:
            vx_snaps[i] = U[x0 : x0 + n_phys_x, z0 : z0 + n_phys_z].copy()
        if vy_snaps[i] is None:
            vy_snaps[i] = V[x0 : x0 + n_phys_x, z0 : z0 + n_phys_z].copy()

    return {
        "vx_snapshot": None if record_v_only else vx_snaps[-1],
        "vy_snapshot": None if record_v_only else vy_snaps[-1],
        "vx_snapshots": None if record_v_only else vx_snaps,
        "vy_snapshots": None if record_v_only else vy_snaps,
        "snapshot_times_s": snap_times_s,
        "vertical_displacement": disp_record,
        "seismogram_U": seismogram_u,
        "seismogram_V": seismogram_v,
        "receiver_ix": rec_ix,
        "receiver_depth_idx": rec_z,
        "sources": src,
    }


def simulate_multi_source_torch(
    cfg,
    rec_ix,
    rec_z,
    src,
    device="cuda",
    dtype="float32",
    progress_desc="FD multi-source (torch)",
):
    if torch is None:
        print("Torch is not available, fallback to NumPy simulation.")
        return simulate_multi_source_numpy(cfg, rec_ix, rec_z, src, progress_desc.replace("torch", "numpy"))
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available, fallback to CPU.")
        device = "cpu"
    if dtype not in ("float32", "float64"):
        raise ValueError("dtype must be float32 or float64")

    tdtype = torch.float32 if dtype == "float32" else torch.float64
    tdev = torch.device(device)

    k_steps = int(round(cfg.total_time_s / cfg.dt))
    record_v_only = bool(getattr(cfg, "record_v_only", False))
    snap_ks, snap_times_s = _build_snapshot_schedule(cfg)
    if record_v_only:
        snap_ks, snap_times_s = [], np.empty((0,), dtype=np.float64)
    snap_index = {k: i for i, k in enumerate(snap_ks)}
    c1, c2 = 1.125, -0.04166667

    n_phys_x, n_phys_z, nabs, nx, nz, x0, z0 = base._expanded_grid_shape(cfg)
    rec_ix = np.asarray(rec_ix, dtype=np.int64)
    rec_z = _receiver_depth_array(rec_z, rec_ix.size)
    rec_ix_comp = rec_ix + x0
    rec_z_comp = rec_z + z0
    src_ix_comp = src["ix"] + x0
    src_iz_comp = src["iz"] + z0

    vp_np, density_np, lame1_np, lame2_np = base._setup_material_numpy(cfg, n_phys_x, n_phys_z, nabs)
    dx_np, dy_np = base._build_pml_numpy(cfg, vp_np, n_phys_x, n_phys_z, nabs, nx, nz)

    attenuation_enabled = bool(getattr(cfg, "attenuation_enabled", False))
    if attenuation_enabled:
        vs_np = np.sqrt(np.maximum(lame2_np / density_np, 0.0))
        qp_np, qs_np = base.estimate_qp_qs_from_vp_vs(vp_np, vs_np)
        p_relaxed_np, p_strengths_np, p_decay_np = _build_gsls_parameters(qp_np, cfg)
        s_relaxed_np, s_strengths_np, s_decay_np = _build_gsls_parameters(qs_np, cfg)

    density = torch.as_tensor(density_np, dtype=tdtype, device=tdev)
    lame1 = torch.as_tensor(lame1_np, dtype=tdtype, device=tdev)
    lame2 = torch.as_tensor(lame2_np, dtype=tdtype, device=tdev)
    dx_grid = torch.as_tensor(dx_np, dtype=tdtype, device=tdev)
    dy_grid = torch.as_tensor(dy_np, dtype=tdtype, device=tdev)
    if attenuation_enabled:
        p_relaxed = torch.as_tensor(p_relaxed_np, dtype=tdtype, device=tdev)
        p_strengths = torch.as_tensor(p_strengths_np, dtype=tdtype, device=tdev)
        p_decay = torch.as_tensor(p_decay_np, dtype=tdtype, device=tdev)
        s_relaxed = torch.as_tensor(s_relaxed_np, dtype=tdtype, device=tdev)
        s_strengths = torch.as_tensor(s_strengths_np, dtype=tdtype, device=tdev)
        s_decay = torch.as_tensor(s_decay_np, dtype=tdtype, device=tdev)

    # State packing lets the air-cell constraint be imposed by two tensor
    # writes per time step (velocity and stress) instead of fifteen separate
    # full-grid masked writes.  The named arrays remain views of the same
    # fields, so the numerical update equations are unchanged.
    velocity_state = torch.zeros((6, nx, nz), dtype=tdtype, device=tdev)
    U_x, U_y, V_x, V_y, U, V = velocity_state
    stress_state = torch.zeros((9, nx, nz), dtype=tdtype, device=tdev)
    P_x, P_y, Q_x, Q_y, R_x, R_y, P, Q, R = stress_state
    stress_split = stress_state[:6]
    if attenuation_enabled:
        nmech = int(cfg.attenuation_mechanisms)
        packed_gsls = bool(getattr(cfg, "attenuation_packed_update", True))
        if packed_gsls:
            gsls_memories = torch.zeros((nmech, 6, nx, nz), dtype=tdtype, device=tdev)
            gsls_moduli = torch.stack(
                (lame1 + 2.0 * lame2, lame1, lame1, lame1 + 2.0 * lame2, lame2, lame2),
                dim=0,
            )
            gsls_relaxed = torch.stack(
                (p_relaxed, p_relaxed, p_relaxed, p_relaxed, s_relaxed, s_relaxed),
                dim=0,
            )
            gsls_strengths = torch.stack(
                (p_strengths, p_strengths, p_strengths, p_strengths, s_strengths, s_strengths),
                dim=1,
            )
            gsls_decay = torch.maximum(p_decay, s_decay)
        else:
            memory_zeros = lambda: torch.zeros((nmech, nx, nz), dtype=tdtype, device=tdev)
            P_x_mem, P_y_mem, Q_x_mem = memory_zeros(), memory_zeros(), memory_zeros()
            Q_y_mem, R_x_mem, R_y_mem = memory_zeros(), memory_zeros(), memory_zeros()
    air_mask_t = torch.as_tensor(vp_np <= 0.0, dtype=torch.bool, device=tdev)

    i0 = slice(3, nx - 4)
    ip1 = slice(4, nx - 3)
    ip2 = slice(5, nx - 2)
    im1 = slice(2, nx - 5)
    im2 = slice(1, nx - 6)
    j0 = slice(3, nz - 4)
    jp1 = slice(4, nz - 3)
    jp2 = slice(5, nz - 2)
    jm1 = slice(2, nz - 5)
    jm2 = slice(1, nz - 6)

    density_i = density[i0, j0]
    inv_density_i = 1.0 / density_i
    lame1_i = lame1[i0, j0]
    lame2_i = lame2[i0, j0]
    dx_i = dx_grid[i0, j0]
    dy_i = dy_grid[i0, j0]
    damp_x_i, damp_z_i = base._compute_pml_effective_damping(cfg, dx_i, dy_i)

    ax = (1.0 - 0.5 * cfg.dt * damp_x_i) / (1.0 + 0.5 * cfg.dt * damp_x_i)
    bx = 1.0 / (1.0 + 0.5 * cfg.dt * damp_x_i)
    ay = (1.0 - 0.5 * cfg.dt * damp_z_i) / (1.0 + 0.5 * cfg.dt * damp_z_i)
    by = 1.0 / (1.0 + 0.5 * cfg.dt * damp_z_i)

    rec_ix_t = torch.as_tensor(rec_ix_comp, dtype=torch.long, device=tdev)
    rec_z_t = torch.as_tensor(rec_z_comp, dtype=torch.long, device=tdev)
    src_ix_t = torch.as_tensor(src_ix_comp, dtype=torch.long, device=tdev)
    src_iz_t = torch.as_tensor(src_iz_comp, dtype=torch.long, device=tdev)
    src_t0 = torch.as_tensor(src["t0"], dtype=tdtype, device=tdev)
    src_amp = torch.as_tensor(src["amp"], dtype=tdtype, device=tdev)
    src_freq = torch.as_tensor(src["freq"], dtype=tdtype, device=tdev)
    src_force_x = torch.as_tensor(src.get("force_x", np.zeros_like(src["amp"])), dtype=tdtype, device=tdev)
    src_force_z = torch.as_tensor(src.get("force_z", np.ones_like(src["amp"])), dtype=tdtype, device=tdev)
    source_injection_optimized = bool(getattr(cfg, "source_injection_optimized", False))
    if source_injection_optimized:
        # build_random_sources samples positions without replacement.  index_add_
        # also remains correct if duplicate source cells are introduced later.
        src_linear_t = src_ix_t * nz + src_iz_t
        src_angular_frequency = math.pi * src_freq
        u_flat = U.reshape(-1)
        v_flat = V.reshape(-1)

    nrec = rec_ix.size
    seismogram_u = None if record_v_only else torch.zeros((k_steps, nrec), dtype=tdtype, device=tdev)
    seismogram_v = torch.zeros((k_steps, nrec), dtype=tdtype, device=tdev)
    disp_record = None if record_v_only else torch.zeros((k_steps, nrec), dtype=tdtype, device=tdev)
    disp_cum = None if record_v_only else torch.zeros((nrec,), dtype=tdtype, device=tdev)
    vx_snaps = [None] * len(snap_ks)
    vy_snaps = [None] * len(snap_ks)

    with torch.no_grad():
        for k in base._iter_steps(k_steps, progress_desc):
            dP_dx = c1 * (P[ip1, j0] - P[i0, j0]) + c2 * (P[ip2, j0] - P[im1, j0])
            dR_dz_u = c1 * (R[i0, j0] - R[i0, jm1]) + c2 * (R[i0, jp1] - R[i0, jm2])
            dR_dx_v = c1 * (R[i0, j0] - R[im1, j0]) + c2 * (R[ip1, j0] - R[im2, j0])
            dQ_dz = c1 * (Q[i0, jp1] - Q[i0, j0]) + c2 * (Q[i0, jp2] - Q[i0, jm1])

            U_x[i0, j0] = ax * U_x[i0, j0] + bx * inv_density_i * (cfg.dt / cfg.dx) * dP_dx
            U_y[i0, j0] = ay * U_y[i0, j0] + by * inv_density_i * (cfg.dt / cfg.dz) * dR_dz_u
            U[i0, j0] = U_x[i0, j0] + U_y[i0, j0]

            V_x[i0, j0] = ax * V_x[i0, j0] + bx * inv_density_i * (cfg.dt / cfg.dx) * dR_dx_v
            V_y[i0, j0] = ay * V_y[i0, j0] + by * inv_density_i * (cfg.dt / cfg.dz) * dQ_dz
            V[i0, j0] = V_x[i0, j0] + V_y[i0, j0]

            if source_injection_optimized:
                # Avoid a per-step GPU scalar allocation and the gather +
                # write-back of advanced indexing; add all source values in a
                # single scatter accumulation on V's flattened storage.
                t = (k + 1) * cfg.dt
                tau = src_angular_frequency * (t - src_t0)
                val = src_amp * (1.0 - 2.0 * (tau**2)) * torch.exp(-(tau**2))
                u_flat.index_add_(0, src_linear_t, src_force_x * val)
                v_flat.index_add_(0, src_linear_t, src_force_z * val)
            else:
                t = torch.tensor((k + 1) * cfg.dt, dtype=tdtype, device=tdev)
                tau = math.pi * src_freq * (t - src_t0)
                val = src_amp * (1.0 - 2.0 * (tau**2)) * torch.exp(-(tau**2))
                U[src_ix_t, src_iz_t] = U[src_ix_t, src_iz_t] + src_force_x * val
                V[src_ix_t, src_iz_t] = V[src_ix_t, src_iz_t] + src_force_z * val
            if cfg.air_mask_packed_update:
                velocity_state[:, air_mask_t] = 0.0
            else:
                for arr in (U_x, U_y, V_x, V_y, U, V):
                    arr.masked_fill_(air_mask_t, 0.0)

            dU_dx = c1 * (U[i0, j0] - U[im1, j0]) + c2 * (U[ip1, j0] - U[im2, j0])
            dV_dz = c1 * (V[i0, j0] - V[i0, jm1]) + c2 * (V[i0, jp1] - V[i0, jm2])
            dV_dx_r = c1 * (V[ip1, j0] - V[i0, j0]) + c2 * (V[ip2, j0] - V[im1, j0])
            dU_dz_r = c1 * (U[i0, jp1] - U[i0, j0]) + c2 * (U[i0, jp2] - U[i0, jm1])

            if attenuation_enabled:
                eps_ux = bx * (cfg.dt / cfg.dx) * dU_dx
                eps_vz = by * (cfg.dt / cfg.dz) * dV_dz
                eps_vx = bx * (cfg.dt / cfg.dx) * dV_dx_r
                eps_uz = by * (cfg.dt / cfg.dz) * dU_dz_r
                if packed_gsls:
                    gsls_strain = torch.stack((eps_ux, eps_vz, eps_ux, eps_vz, eps_vx, eps_uz), dim=0)
                    gsls_pml = torch.stack((ax, ay, ax, ay, ax, ay), dim=0)
                    _gsls_stress_update_torch_packed(
                        stress_split,
                        gsls_memories,
                        gsls_moduli,
                        gsls_strain,
                        gsls_pml,
                        gsls_relaxed,
                        gsls_strengths,
                        gsls_decay,
                        (i0, j0),
                    )
                else:
                    _gsls_stress_update_torch(P_x, P_x_mem, lame1_i + 2.0 * lame2_i, eps_ux, ax, p_relaxed, p_strengths, p_decay, (i0, j0))
                    _gsls_stress_update_torch(P_y, P_y_mem, lame1_i, eps_vz, ay, p_relaxed, p_strengths, p_decay, (i0, j0))
                    _gsls_stress_update_torch(Q_x, Q_x_mem, lame1_i, eps_ux, ax, p_relaxed, p_strengths, p_decay, (i0, j0))
                    _gsls_stress_update_torch(Q_y, Q_y_mem, lame1_i + 2.0 * lame2_i, eps_vz, ay, p_relaxed, p_strengths, p_decay, (i0, j0))
                    _gsls_stress_update_torch(R_x, R_x_mem, lame2_i, eps_vx, ax, s_relaxed, s_strengths, s_decay, (i0, j0))
                    _gsls_stress_update_torch(R_y, R_y_mem, lame2_i, eps_uz, ay, s_relaxed, s_strengths, s_decay, (i0, j0))
            else:
                P_x[i0, j0] = ax * P_x[i0, j0] + bx * (lame1_i + 2.0 * lame2_i) * (cfg.dt / cfg.dx) * dU_dx
                P_y[i0, j0] = ay * P_y[i0, j0] + by * lame1_i * (cfg.dt / cfg.dz) * dV_dz
                Q_x[i0, j0] = ax * Q_x[i0, j0] + bx * lame1_i * (cfg.dt / cfg.dx) * dU_dx
                Q_y[i0, j0] = ay * Q_y[i0, j0] + by * (lame1_i + 2.0 * lame2_i) * (cfg.dt / cfg.dz) * dV_dz
                R_x[i0, j0] = ax * R_x[i0, j0] + bx * lame2_i * (cfg.dt / cfg.dx) * dV_dx_r
                R_y[i0, j0] = ay * R_y[i0, j0] + by * lame2_i * (cfg.dt / cfg.dz) * dU_dz_r
            P[i0, j0] = P_x[i0, j0] + P_y[i0, j0]
            Q[i0, j0] = Q_x[i0, j0] + Q_y[i0, j0]
            R[i0, j0] = R_x[i0, j0] + R_y[i0, j0]
            if cfg.air_mask_packed_update:
                stress_state[:, air_mask_t] = 0.0
            else:
                for arr in (P_x, P_y, Q_x, Q_y, R_x, R_y, P, Q, R):
                    arr.masked_fill_(air_mask_t, 0.0)

            v_rec = V[rec_ix_t, rec_z_t]
            seismogram_v[k, :] = v_rec
            if not record_v_only:
                u_rec = U[rec_ix_t, rec_z_t]
                seismogram_u[k, :] = u_rec
                disp_cum = disp_cum + v_rec * cfg.dt
                disp_record[k, :] = disp_cum

            si = snap_index.get(k)
            if si is not None:
                vx_snaps[si] = U[x0 : x0 + n_phys_x, z0 : z0 + n_phys_z].clone()
                vy_snaps[si] = V[x0 : x0 + n_phys_x, z0 : z0 + n_phys_z].clone()

    for i in range(len(snap_ks)):
        if vx_snaps[i] is None:
            vx_snaps[i] = U[x0 : x0 + n_phys_x, z0 : z0 + n_phys_z].clone()
        if vy_snaps[i] is None:
            vy_snaps[i] = V[x0 : x0 + n_phys_x, z0 : z0 + n_phys_z].clone()

    return {
        "vx_snapshot": None if record_v_only else base._safe_torch_to_numpy(vx_snaps[-1]),
        "vy_snapshot": None if record_v_only else base._safe_torch_to_numpy(vy_snaps[-1]),
        "vx_snapshots": None if record_v_only else [base._safe_torch_to_numpy(v) for v in vx_snaps],
        "vy_snapshots": None if record_v_only else [base._safe_torch_to_numpy(v) for v in vy_snaps],
        "snapshot_times_s": snap_times_s,
        "vertical_displacement": None if record_v_only else base._safe_torch_to_numpy(disp_record),
        "seismogram_U": None if record_v_only else base._safe_torch_to_numpy(seismogram_u),
        "seismogram_V": base._safe_torch_to_numpy(seismogram_v),
        "receiver_ix": rec_ix,
        "receiver_depth_idx": rec_z,
        "sources": src,
    }


def simulate_multi_source(cfg, rec_ix, rec_z, src, backend="torch", device="cuda", dtype="float32"):
    if backend == "torch":
        return simulate_multi_source_torch(
            cfg=cfg,
            rec_ix=rec_ix,
            rec_z=rec_z,
            src=src,
            device=device,
            dtype=dtype,
            progress_desc=f"FD {int(np.asarray(src['ix']).size)} random sources (torch:{device})",
        )
    if backend == "numpy":
        return simulate_multi_source_numpy(
            cfg=cfg,
            rec_ix=rec_ix,
            rec_z=rec_z,
            src=src,
            progress_desc=f"FD {int(np.asarray(src['ix']).size)} source component(s) (numpy)",
        )
    raise ValueError("backend must be 'torch' or 'numpy'")


def save_sources_csv(cfg, src, out_csv="random_sources_100.csv"):
    arr = np.column_stack(
        [
            np.arange(src["ix"].size, dtype=np.int64),
            src["ix"],
            src["iz"],
            src["ix"] * cfg.dx,
            src["iz"] * cfg.dz,
            src["t0"],
            src["amp"],
            src["freq"],
            src.get("depth_below_surface_m", np.full(src["ix"].size, np.nan)),
            src.get("force_angle_rad", np.full(src["ix"].size, 0.5 * math.pi)),
            src.get("force_x", np.zeros(src["ix"].size)),
            src.get("force_z", np.ones(src["ix"].size)),
        ]
    )
    header = (
        "id,ix,iz,x_m,z_m,t0_s,amplitude,frequency_hz,"
        "depth_below_surface_m,force_angle_rad,force_x,force_z"
    )
    np.savetxt(out_csv, arr, delimiter=",", header=header, comments="", fmt="%.10g")
    return out_csv


def _parse_start_time_iso(start_time_text):
    try:
        return datetime.fromisoformat(str(start_time_text))
    except Exception:
        return datetime(2025, 1, 1, 0, 0, 0)


def _sac_set_kfield(chars, index, text):
    t = ("" if text is None else str(text))[:8]
    b = t.encode("ascii", errors="ignore")[:8]
    b = b + b" " * (8 - len(b))
    chars[index * 8 : (index + 1) * 8] = b


def write_sac_trace(path, data, dt, start_time, kstnm, knetwk, kcmpnm, x_m=None, z_m=None):
    y = np.asarray(data, dtype=np.float32)
    npts = int(y.size)
    if npts <= 0:
        return

    depmin = float(np.min(y))
    depmax = float(np.max(y))
    depmen = float(np.mean(y))

    # SAC header: 70 float32 + 40 int32 + 192 char
    fh = np.full(70, -12345.0, dtype=np.float32)
    ih = np.full(40, -12345, dtype=np.int32)
    ch = bytearray(b" " * 192)

    fh[0] = float(dt)                      # delta
    fh[1] = depmin                         # depmin
    fh[2] = depmax                         # depmax
    fh[5] = 0.0                            # b
    fh[6] = float((npts - 1) * dt)         # e
    fh[56] = depmen                        # depmen
    if x_m is not None:
        fh[40] = float(x_m)                # user0: receiver x (m)
    if z_m is not None:
        fh[41] = float(z_m)                # user1: receiver z (m)

    ih[0] = int(start_time.year)           # nzyear
    ih[1] = int(start_time.timetuple().tm_yday)  # nzjday
    ih[2] = int(start_time.hour)           # nzhour
    ih[3] = int(start_time.minute)         # nzmin
    ih[4] = int(start_time.second)         # nzsec
    ih[5] = int(start_time.microsecond / 1000)   # nzmsec
    ih[6] = 6                              # nvhdr
    ih[9] = npts                           # npts
    ih[15] = 1                             # iftype = ITIME
    ih[35] = 1                             # leven = true
    ih[36] = 1                             # lovrok = true
    ih[37] = 1                             # lcalda = true

    _sac_set_kfield(ch, 0, kstnm)          # kstnm
    _sac_set_kfield(ch, 20, kcmpnm)        # kcmpnm
    _sac_set_kfield(ch, 21, knetwk)        # knetwk
    _sac_set_kfield(ch, 23, "SYNTH")       # kinst

    with open(path, "wb") as f:
        f.write(struct.pack("<70f", *fh.tolist()))
        f.write(struct.pack("<40i", *ih.tolist()))
        f.write(bytes(ch))
        f.write(y.astype("<f4", copy=False).tobytes())


def export_receivers_vy_to_sac(cfg, seismogram_v, rec_ix, out_dir, rec_z=None):
    sac_dir = os.path.join(out_dir, cfg.sac_output_subdir)
    os.makedirs(sac_dir, exist_ok=True)

    start_time = _parse_start_time_iso(cfg.sac_start_time)
    rec_ix = np.asarray(rec_ix, dtype=np.int64)
    if rec_z is None:
        rec_z = getattr(cfg, "receiver_depth_idx", 0)
    rec_z = _receiver_depth_array(rec_z, rec_ix.size)
    files = []

    for i in range(seismogram_v.shape[1]):
        kstnm = f"{cfg.sac_station_prefix}{i + 1:04d}"[:8]
        x_m = float(rec_ix[i]) * float(cfg.dx)
        z_m = float(rec_z[i]) * float(cfg.dz)
        name = f"{kstnm}.{cfg.sac_component}.sac"
        path = os.path.join(sac_dir, name)
        write_sac_trace(
            path=path,
            data=seismogram_v[:, i],
            dt=float(cfg.dt),
            start_time=start_time,
            kstnm=kstnm,
            knetwk=cfg.sac_network,
            kcmpnm=cfg.sac_component,
            x_m=x_m,
            z_m=z_m,
        )
        files.append(path)
    return files, sac_dir


def plot_source_random_params(src, out_path="00_source_random_params.png"):
    t0 = np.asarray(src["t0"], dtype=np.float64)
    freq = np.asarray(src["freq"], dtype=np.float64)
    amp = np.asarray(src["amp"], dtype=np.float64)
    iz = np.asarray(src["iz"], dtype=np.float64) if "iz" in src else np.zeros_like(t0)

    bins = 30
    panels = [
        (t0, "Random source delays", "t0 (s)", "tab:blue"),
        (freq, "Random center frequency", "fm (Hz)", "tab:green"),
        (amp, "Random source amplitude", "Amplitude", "tab:red"),
    ]
    if "iz" in src:
        panels.append((iz, "Random source depth index", "iz (cell)", "tab:purple"))

    # Prefer Matplotlib style to match the reference plotting aesthetics
    # (font, axis labels, and grid style). Fallback to Pillow if unavailable.
    try:
        import contextlib
        import io

        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            import matplotlib.pyplot as plt

        with plt.style.context("ggplot"):
            if len(panels) <= 3:
                fig, axes = plt.subplots(1, len(panels), figsize=(6.4 * len(panels), 4.0))
                if len(panels) == 1:
                    axes = [axes]
            else:
                fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.0))
                axes = list(axes.ravel())

            for ax, (data, title, xlabel, color) in zip(axes, panels):
                ax.hist(data, bins=bins, color=color, alpha=0.85)
                ax.set_title(title, fontsize=16)
                ax.set_xlabel(xlabel, fontsize=14)
                ax.set_ylabel("Count", fontsize=14)
                ax.grid(True, alpha=0.25)
                ax.tick_params(axis="both", labelsize=11)

            for ax in axes[len(panels) :]:
                ax.remove()

            fig.tight_layout()
            fig.savefig(out_path, dpi=600)
            plt.close(fig)
            return out_path
    except Exception as exc:
        print(f"Matplotlib unavailable ({exc}), fallback to Pillow style.")

    try:
        from PIL import Image, ImageDraw
    except Exception as exc:
        print(f"Pillow unavailable ({exc}), skip source-random-params figure.")
        return None

    def _fmt(v):
        av = abs(float(v))
        if av >= 1000 or (0 < av < 1e-2):
            return f"{v:.1e}"
        if av >= 100:
            return f"{v:.0f}"
        if av >= 10:
            return f"{v:.1f}"
        return f"{v:.2f}".rstrip("0").rstrip(".")

    def _draw_hist_panel(draw, rect, data, title, xlabel, color):
        x0, y0, x1, y1 = rect
        draw.rectangle([x0, y0, x1, y1], outline=(30, 40, 55), width=2)
        pad_l, pad_r, pad_t, pad_b = 56, 12, 32, 40
        px0, py0, px1, py1 = x0 + pad_l, y0 + pad_t, x1 - pad_r, y1 - pad_b
        draw.rectangle([px0, py0, px1, py1], outline=(170, 170, 170), width=1)

        hist, edges = np.histogram(data, bins=bins)
        hmax = max(int(hist.max()), 1)

        # Grid lines
        for gx in range(1, 6):
            xg = px0 + gx * (px1 - px0) / 6.0
            draw.line([xg, py0, xg, py1], fill=(228, 228, 228), width=1)
        for gy in range(1, 5):
            yg = py0 + gy * (py1 - py0) / 5.0
            draw.line([px0, yg, px1, yg], fill=(228, 228, 228), width=1)

        bw = max((px1 - px0) / bins, 1.0)
        for i, c in enumerate(hist):
            xl = px0 + i * bw
            xr = xl + bw - 1
            hh = (float(c) / hmax) * (py1 - py0)
            yt = py1 - hh
            draw.rectangle([xl, yt, xr, py1], fill=color)

        # Tick labels
        xmin = float(edges[0])
        xmax = float(edges[-1])
        if xmax <= xmin:
            xmax = xmin + 1.0
        for j in range(7):
            xv = xmin + j * (xmax - xmin) / 6.0
            xg = px0 + j * (px1 - px0) / 6.0
            draw.text((xg - 14, py1 + 8), _fmt(xv), fill=(20, 25, 40))

        for j in range(6):
            yv = int(round(j * hmax / 5.0))
            yg = py1 - j * (py1 - py0) / 5.0
            draw.text((px0 - 36, yg - 8), f"{yv}", fill=(20, 25, 40))

        draw.text((x0 + 10, y0 + 4), title, fill=(20, 25, 40))
        draw.text((x0 + 10, y0 + 18), f"min={_fmt(xmin)}  max={_fmt(xmax)}", fill=(45, 55, 75))
        draw.text((x0 + (x1 - x0) // 2 - 42, y1 - 26), xlabel, fill=(20, 25, 40))
        draw.text((x0 + 4, y0 + (y1 - y0) // 2 - 8), "Count", fill=(20, 25, 40))

    w, h = 1200, 820
    img = Image.new("RGB", (w, h), (245, 245, 245))
    draw = ImageDraw.Draw(img)

    margin = 24
    gap = 18
    pw = (w - 2 * margin - gap) // 2
    ph = (h - 2 * margin - gap) // 2

    r00 = (margin, margin, margin + pw, margin + ph)
    r01 = (margin + pw + gap, margin, margin + 2 * pw + gap, margin + ph)
    r10 = (margin, margin + ph + gap, margin + pw, margin + 2 * ph + gap)
    r11 = (margin + pw + gap, margin + ph + gap, margin + 2 * pw + gap, margin + 2 * ph + gap)

    _draw_hist_panel(draw, r00, t0, "Random source delays", "t0 (s)", (31, 119, 180))
    _draw_hist_panel(draw, r01, freq, "Random center frequency", "f0 (Hz)", (44, 160, 44))
    _draw_hist_panel(draw, r10, amp, "Random source amplitude", "Amplitude", (214, 39, 40))
    _draw_hist_panel(draw, r11, iz, "Random source depth index", "iz (cell)", (148, 103, 189))

    img.save(out_path)
    return out_path


def save_periodic_wavefield_snapshots(cfg, vx_snaps, vy_snaps, snap_times_s, out_dir):
    saved = []
    snap_times_s = np.asarray(snap_times_s, dtype=np.float64)
    for i, ts in enumerate(snap_times_s):
        ts_label = f"{ts:.3f}".rstrip("0").rstrip(".")
        vx_name = f"snapshot_vx_t{ts_label}s.png"
        vy_name = f"snapshot_vy_t{ts_label}s.png"
        vx_path = os.path.join(out_dir, vx_name)
        vy_path = os.path.join(out_dir, vy_name)
        base._plot_snapshot_pillow_with_axes(
            field=vx_snaps[i],
            out_path=vx_path,
            title=f"Wavefield Snapshot Vx at {ts:.1f} s",
            cbar_label="Vx (m/s)",
            cfg=cfg,
        )
        base._plot_snapshot_pillow_with_axes(
            field=vy_snaps[i],
            out_path=vy_path,
            title=f"Wavefield Snapshot Vy at {ts:.1f} s",
            cbar_label="Vy (m/s)",
            cfg=cfg,
        )
        saved.append(vx_path)
        saved.append(vy_path)
    return saved


def plot_multi_source_layout(cfg, src, rec_ix, rec_z=None, out_path="multi_source_receiver_layout.png"):
    from PIL import Image, ImageDraw

    model = base._load_mat_model_if_enabled(cfg)
    if model is None:
        n_phys_x, n_phys_z = base._physical_shape(cfg)
        vp = np.full((n_phys_x, n_phys_z), 1000.0, dtype=np.float64)
    else:
        vp = model[0]

    data = vp.T
    vmin = float(np.percentile(data, 1.0))
    vmax = float(np.percentile(data, 99.0))
    rgb = base._to_layer_rgb(data, vmin=vmin, vmax=vmax)

    w, h = 1580, 980
    ml, mr, mt, mb = 95, 300, 70, 90
    pw, ph = w - ml - mr, h - mt - mb
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    im = Image.fromarray(rgb, mode="RGB")
    bilinear = Image.BILINEAR
    if hasattr(Image, "Resampling"):
        bilinear = Image.Resampling.BILINEAR
    im = im.resize((pw, ph), resample=bilinear)
    img.paste(im, (ml, mt))
    draw.rectangle([ml, mt, ml + pw, mt + ph], outline=(30, 40, 55), width=2)

    n_phys_x, n_phys_z = base._physical_shape(cfg)
    x_max = (n_phys_x - 1) * cfg.dx
    z_max = (n_phys_z - 1) * cfg.dz

    def xpix(xm):
        return ml + (float(xm) / float(x_max)) * pw

    def zpix(zm):
        return mt + (float(zm) / float(z_max)) * ph

    # Grid/ticks
    x_step = 10.0 if x_max <= 60 else 20.0
    z_step = 10.0 if z_max <= 60 else 20.0
    xv = 0.0
    while xv <= x_max + 1e-9:
        x = xpix(xv)
        draw.line([x, mt, x, mt + ph], fill=(228, 228, 228), width=1)
        draw.text((x - 10, mt + ph + 10), f"{int(round(xv))}", fill=(35, 40, 55))
        xv += x_step
    zv = 0.0
    while zv <= z_max + 1e-9:
        y = zpix(zv)
        draw.line([ml, y, ml + pw, y], fill=(228, 228, 228), width=1)
        draw.text((ml - 42, y - 8), f"{int(round(zv))}", fill=(35, 40, 55))
        zv += z_step

    # Receivers
    rec_ix = np.asarray(rec_ix, dtype=np.int64)
    if rec_z is None:
        rec_z = getattr(cfg, "receiver_depth_idx", 0)
    rec_z = _receiver_depth_array(rec_z, rec_ix.size)
    for rx_idx, rz_idx in zip(rec_ix, rec_z):
        rx = xpix(float(rx_idx) * cfg.dx)
        rz = zpix(float(rz_idx) * cfg.dz)
        draw.rectangle([rx - 2, rz - 9, rx + 2, rz - 1], fill=(22, 93, 199), outline=(22, 93, 199))

    # Sources
    for sx_idx, sz_idx in zip(src["ix"], src["iz"]):
        sx = xpix(float(sx_idx) * cfg.dx)
        sz = zpix(float(sz_idx) * cfg.dz)
        draw.ellipse([sx - 3, sz - 3, sx + 3, sz + 3], fill=(220, 40, 40), outline=(130, 15, 15))

    draw.text((ml, 22), f"{src['ix'].size} Random Underground Sources + Receiver Line", fill=(20, 25, 40))
    draw.text((ml + pw // 2 - 22, h - 30), "X (m)", fill=(20, 25, 40))
    draw.text((22, mt - 4), "Z (m)", fill=(20, 25, 40))
    draw.text((ml + 8, mt + 8), f"Red: sources ({src['ix'].size})", fill=(180, 35, 35))
    draw.text((ml + 8, mt + 28), "Blue: receivers", fill=(22, 93, 199))

    # Colorbar
    cb_w = 28
    cb_x0 = ml + pw + 72
    cb_y0 = mt
    cb_h = ph
    vals = np.linspace(vmax, vmin, cb_h, dtype=np.float64).reshape(-1, 1)
    cbar_rgb = base._to_layer_rgb(vals, vmin=vmin, vmax=vmax)
    cbar_im = Image.fromarray(cbar_rgb, mode="RGB").resize((cb_w, cb_h))
    img.paste(cbar_im, (cb_x0, cb_y0))
    draw.rectangle([cb_x0, cb_y0, cb_x0 + cb_w, cb_y0 + cb_h], outline=(25, 25, 25), width=1)
    draw.text((cb_x0 + cb_w + 10, cb_y0 - 6), f"{vmax:.1f}", fill=(30, 35, 50))
    draw.text((cb_x0 + cb_w + 10, cb_y0 + cb_h // 2 - 8), f"{0.5 * (vmin + vmax):.1f}", fill=(30, 35, 50))
    draw.text((cb_x0 + cb_w + 10, cb_y0 + cb_h - 12), f"{vmin:.1f}", fill=(30, 35, 50))
    draw.text((cb_x0 - 4, cb_y0 + cb_h + 12), "Vp (m/s)", fill=(30, 35, 50))

    # Side legend block
    lx, ly = cb_x0 + 80, mt + 30
    draw.rectangle([lx - 10, ly - 14, lx + 170, ly + 110], outline=(170, 182, 198), width=1)
    draw.text((lx, ly), f"Sources: {src['ix'].size}", fill=(180, 35, 35))
    draw.text((lx, ly + 24), f"Receivers: {len(rec_ix)}", fill=(22, 93, 199))
    draw.text((lx, ly + 48), f"dx=dz={cfg.dx:g} m", fill=(35, 40, 55))
    draw.text((lx, ly + 72), f"Model: {n_phys_x} x {n_phys_z}", fill=(35, 40, 55))
    draw.text((lx, ly + 96), f"M-PML={cfg.pml_layer_cells} cells", fill=(35, 40, 55))

    img.save(out_path)
    return out_path


def main():
    cfg = MultiSourceConfig()
    base._validate_cfg(cfg)
    out_dir = cfg.output_dir if os.path.isabs(cfg.output_dir) else os.path.join(os.getcwd(), cfg.output_dir)
    os.makedirs(out_dir, exist_ok=True)
    backend = "torch"
    device = "cuda"
    dtype = "float32"

    rng = np.random.default_rng(int(cfg.random_seed))
    sources = build_random_sources(cfg, rng)
    rec_ix, rec_z = build_center_symmetric_receivers(cfg)

    result = simulate_multi_source(
        cfg=cfg,
        rec_ix=rec_ix,
        rec_z=rec_z,
        src=sources,
        backend=backend,
        device=device,
        dtype=dtype,
    )

    snapshot_files = save_periodic_wavefield_snapshots(
        cfg=cfg,
        vx_snaps=result["vx_snapshots"],
        vy_snaps=result["vy_snapshots"],
        snap_times_s=result["snapshot_times_s"],
        out_dir=out_dir,
    )

    base._plot_wiggle_pillow(
        disp_record=result["vertical_displacement"],
        rec_ix=result["receiver_ix"],
        cfg=cfg,
        out_path=os.path.join(out_dir, "seismogram_surface_vy_displacement_500ms.png"),
    )

    xt_path = base._plot_receiver_xt_pillow(
        seismogram_v=result["seismogram_V"],
        rec_ix=result["receiver_ix"],
        cfg=cfg,
        out_path=os.path.join(out_dir, f"receiver_xt_vy_{int(round(cfg.total_time_s))}s.png"),
    )
    sac_files = []
    sac_dir = None
    if bool(cfg.export_sac):
        sac_files, sac_dir = export_receivers_vy_to_sac(
            cfg=cfg,
            seismogram_v=result["seismogram_V"],
            rec_ix=result["receiver_ix"],
            rec_z=result["receiver_depth_idx"],
            out_dir=out_dir,
        )
    src_csv = save_sources_csv(cfg, sources, out_csv=os.path.join(out_dir, "random_sources_100.csv"))
    src_hist = plot_source_random_params(sources, out_path=os.path.join(out_dir, "00_source_random_params.png"))
    src_map = plot_multi_source_layout(
        cfg,
        sources,
        rec_ix,
        rec_z,
        out_path=os.path.join(out_dir, "multi_source_receiver_layout.png"),
    )

    print("Done.")
    print(f"Backend: {backend}, device: {device}, dtype: {dtype}")
    print(f"Output folder: {out_dir}")
    print(f"Saved periodic wavefield snapshots: {len(snapshot_files)} files")
    print(f"Saved: {os.path.join(out_dir, 'seismogram_surface_vy_displacement_500ms.png')}")
    if xt_path is not None:
        print(f"Saved: {xt_path}")
    if sac_dir is not None:
        print(f"Saved SAC traces: {len(sac_files)} files -> {sac_dir}")
    print(f"Saved: {src_csv}")
    if src_hist is not None:
        print(f"Saved: {src_hist}")
    print(f"Saved: {src_map}")
    print(
        "Source constraints: "
        f"count={cfg.num_sources}, top_margin={cfg.source_top_margin_cells} cells, "
        f"left/right/bottom_margin={cfg.source_margin_cells} cells, "
        f"single-shot delay=[0,{cfg.total_time_s}] s, "
        f"amp=[{cfg.source_amp_min},{cfg.source_amp_max}], "
        f"freq=[{cfg.source_freq_min_hz},{cfg.source_freq_max_hz}] Hz."
    )


if __name__ == "__main__":
    main()
