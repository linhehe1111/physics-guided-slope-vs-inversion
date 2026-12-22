import math
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np

VP_VS_RATIO_FROM_VS_MODEL = 1.73
HAN_SONG_QP_COEFFICIENT = 10.107
HAN_SONG_QP_EXPONENT = 0.9773

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

try:
    import torch
except ImportError:
    torch = None


@dataclass
class FDConfig:
    n: int = 400  # legacy square-grid alias (used when nx/nz are not set)
    nx: Optional[int] = None
    nz: Optional[int] = None
    dx: float = 0.5
    dz: float = 0.5
    dt: float = 1.0e-4
    total_time_s: float = 5.0
    fm: float = 30.0
    pml_reflect: float = 1e-4
    pml_layer_cells: int = 20
    mpml_alpha: float = 0.20  # multi-axial coupling factor
    source_ix: int = 200
    source_iz: int = 250
    snapshot_time_s: float = 0.130
    receiver_count: int = 20
    receiver_min_offset_m: float = 1.0
    receiver_spacing_m: float = 4.0
    receiver_depth_idx: int = 4
    use_mat_model: bool = True
    model_mat_path: str = "vp_vs_density_400x400.mat"
    output_dir: str = "output"


def _physical_shape(cfg):
    nx_cfg = getattr(cfg, "nx", None)
    nz_cfg = getattr(cfg, "nz", None)
    if nx_cfg is None:
        nx_cfg = getattr(cfg, "n")
    if nz_cfg is None:
        nz_cfg = getattr(cfg, "n")
    return int(nx_cfg), int(nz_cfg)


def _iter_steps(n_steps, desc):
    if tqdm is None:
        return range(n_steps)
    return tqdm(range(n_steps), desc=desc, unit="step")


def _safe_torch_to_numpy(tensor):
    tensor_cpu = tensor.detach().cpu()
    try:
        return tensor_cpu.numpy()
    except Exception:
        out_dtype = np.float64 if "64" in str(tensor_cpu.dtype) else np.float32
        return np.asarray(tensor_cpu.tolist(), dtype=out_dtype)


def _build_receiver_ix_offset(cfg):
    n_phys_x, _ = _physical_shape(cfg)
    min_off_cells = int(round(cfg.receiver_min_offset_m / cfg.dx))
    spacing_cells = int(round(cfg.receiver_spacing_m / cfg.dx))
    if min_off_cells <= 0 or spacing_cells <= 0:
        raise ValueError("receiver offsets map to <=0 cells; check dx and offset/spacing settings.")

    rx = cfg.source_ix + min_off_cells + np.arange(cfg.receiver_count, dtype=np.int64) * spacing_cells
    if rx[-1] >= n_phys_x:
        raise ValueError(
            "Receiver line out of model bounds. "
            f"Last receiver index={rx[-1]}, max valid={n_phys_x - 1}."
        )
    return rx.astype(np.int64)


def _build_receiver_ix_full_spread(cfg):
    n_phys_x, _ = _physical_shape(cfg)
    start_cells = int(round(cfg.receiver_min_offset_m / cfg.dx))
    spacing_cells = int(round(cfg.receiver_spacing_m / cfg.dx))
    if start_cells < 0:
        raise ValueError("receiver_min_offset_m maps to <0 cells; check dx and receiver_min_offset_m.")
    if spacing_cells <= 0:
        raise ValueError("receiver spacing maps to <=0 cells; check dx and receiver_spacing_m.")
    if start_cells >= n_phys_x:
        raise ValueError("receiver start position is out of model bounds.")
    # Uniform spacing from x=start to right side (inside physical model bounds).
    return np.arange(start_cells, n_phys_x, spacing_cells, dtype=np.int64)


def _build_receiver_ix_legacy(n, num_receivers, spacing_cells):
    x_pos = np.arange(1, int(num_receivers) + 1, dtype=np.int64) * int(spacing_cells)
    valid = x_pos <= n
    if not np.any(valid):
        raise ValueError("No valid receivers in legacy layout.")
    return (x_pos[valid] - 1).astype(np.int64)


def _resolve_receivers(
    cfg,
    receiver_layout,
    legacy_num_receivers=24,
    legacy_spacing_cells=4,
    legacy_receiver_depth_idx=4,
):
    if receiver_layout == "offset_from_source":
        return _build_receiver_ix_offset(cfg), int(cfg.receiver_depth_idx)
    if receiver_layout == "full_spread":
        return _build_receiver_ix_full_spread(cfg), int(cfg.receiver_depth_idx)
    if receiver_layout == "legacy_from_origin":
        n_phys_x, _ = _physical_shape(cfg)
        return (
            _build_receiver_ix_legacy(n_phys_x, legacy_num_receivers, legacy_spacing_cells),
            int(legacy_receiver_depth_idx),
        )
    raise ValueError("receiver_layout must be 'offset_from_source', 'full_spread' or 'legacy_from_origin'.")


def _validate_cfg(cfg):
    n_phys_x, n_phys_z = _physical_shape(cfg)
    if not (0 <= int(cfg.source_ix) < n_phys_x):
        raise ValueError(f"source_ix out of bounds: {cfg.source_ix}, valid=[0,{n_phys_x - 1}]")
    if not (0 <= int(cfg.source_iz) < n_phys_z):
        raise ValueError(f"source_iz out of bounds: {cfg.source_iz}, valid=[0,{n_phys_z - 1}]")
    if not (0 <= int(cfg.receiver_depth_idx) < n_phys_z):
        raise ValueError(f"receiver_depth_idx out of bounds: {cfg.receiver_depth_idx}, valid=[0,{n_phys_z - 1}]")
    if float(cfg.total_time_s) <= 0 or float(cfg.dt) <= 0:
        raise ValueError("total_time_s and dt must be positive.")
    if float(cfg.mpml_alpha) < 0.0:
        raise ValueError("mpml_alpha must be >= 0.")


def _expanded_grid_shape(cfg):
    """Expand the grid on both sides and the bottom for the absorbing layer."""
    n_phys_x, n_phys_z = _physical_shape(cfg)
    nabs = int(cfg.pml_layer_cells)
    nx = n_phys_x + 2 * nabs
    nz = n_phys_z + nabs
    x0 = nabs
    z0 = 0
    return n_phys_x, n_phys_z, nabs, nx, nz, x0, z0


def _build_pml_numpy(cfg, vp, n_phys_x, n_phys_z, nabs, nx, nz):
    dx_grid = np.zeros((nx, nz), dtype=np.float64)
    dy_grid = np.zeros((nx, nz), dtype=np.float64)
    if nabs <= 0:
        return dx_grid, dy_grid

    layer = nabs * cfg.dx
    log_term = math.log(1.0 / cfg.pml_reflect)
    base = (2.0 * vp / layer) * log_term

    ix = np.arange(nx, dtype=np.float64)
    iz = np.arange(nz, dtype=np.float64)

    left_dist = np.clip((nabs - ix) / nabs, 0.0, None) ** 4
    right_start = nabs + n_phys_x - 1
    right_dist = np.clip((ix - right_start) / nabs, 0.0, None) ** 4
    bottom_start = n_phys_z - 1
    bottom_dist = np.clip((iz - bottom_start) / nabs, 0.0, None) ** 4

    sx = np.maximum(left_dist, right_dist)[:, None]
    sz = bottom_dist[None, :]

    dx_grid = base * sx
    dy_grid = base * sz
    return dx_grid, dy_grid


def _compute_pml_effective_damping(cfg, dx_i, dy_i):
    """
    M-PML:
      damping_x = dx_i + alpha * dy_i
      damping_z = dy_i + alpha * dx_i
    """
    alpha = float(cfg.mpml_alpha)
    damp_x = dx_i + alpha * dy_i
    damp_z = dy_i + alpha * dx_i
    return damp_x, damp_z


def _mat_model_path(cfg):
    if os.path.isabs(cfg.model_mat_path):
        return cfg.model_mat_path
    cwd_path = os.path.join(os.getcwd(), cfg.model_mat_path)
    if os.path.exists(cwd_path):
        return cwd_path
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), cfg.model_mat_path)


def _resample_2d_to_shape(arr, target_shape):
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape={arr.shape}")

    tx, tz = int(target_shape[0]), int(target_shape[1])
    sx, sz = int(arr.shape[0]), int(arr.shape[1])
    if (sx, sz) == (tx, tz):
        return arr

    x_old = np.linspace(0.0, 1.0, sx, dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, tx, dtype=np.float64)
    tmp = np.empty((tx, sz), dtype=np.float64)
    for j in range(sz):
        tmp[:, j] = np.interp(x_new, x_old, arr[:, j])

    z_old = np.linspace(0.0, 1.0, sz, dtype=np.float64)
    z_new = np.linspace(0.0, 1.0, tz, dtype=np.float64)
    out = np.empty((tx, tz), dtype=np.float64)
    for i in range(tx):
        out[i, :] = np.interp(z_new, z_old, tmp[i, :])
    return out


def _estimate_vs_density_from_vp(vp_mps):
    """
    Estimate Vs and density from Vp using simplified empirical relations.
    Input/outputs are SI units (m/s, kg/m^3).
    """
    vp = np.asarray(vp_mps, dtype=np.float64)
    vp_km = np.maximum(vp / 1000.0, 1e-6)

    # Simple relations:
    # Vs = 0.57 * Vp
    # rho(kg/m^3) = 1000 * 1.74 * (Vp(km/s))^0.25
    vs = 0.57 * vp
    density = 1000.0 * 1.74 * (vp_km ** 0.25)
    return vs, density


def _estimate_vp_density_from_vs(vs_mps, vp_vs_ratio=VP_VS_RATIO_FROM_VS_MODEL):
    """Estimate Vp and density from a Vs-only model in SI units.

    Non-positive/invalid Vs cells are treated as air, where Vp and Vs must both
    remain zero.  Density is assigned a harmless positive placeholder there to
    keep the finite-difference divisions well-defined; the air wavefield is
    explicitly zeroed by the solver.
    """
    vs = np.asarray(vs_mps, dtype=np.float64)
    air_mask = (~np.isfinite(vs)) | (vs <= 0.0)
    vp = np.where(air_mask, 0.0, float(vp_vs_ratio) * vs)
    _, density = _estimate_vs_density_from_vp(vp)
    density = np.where(air_mask, 1.0, density)
    return vp, density


def estimate_qp_qs_from_vp_vs(vp_mps, vs_mps):
    """Build near-surface Qp/Qs fields from the approved Q-V relation.

    Qp = 10.107 * Vp(km/s)^0.9773
    Qs = 4 * Qp / (3 * (Vp / Vs)^2)

    The Q-V relation is applied only to solid cells. Air cells retain Qp=Qs=0.
    These fields describe the target material attenuation; the elastic solver
    does not apply attenuation until its viscoelastic memory variables are
    enabled.
    """
    vp = np.asarray(vp_mps, dtype=np.float64)
    vs = np.asarray(vs_mps, dtype=np.float64)
    if vp.shape != vs.shape:
        raise ValueError(f"Vp/Vs shape mismatch for Q model: {vp.shape} != {vs.shape}")

    qp = np.zeros_like(vp, dtype=np.float64)
    qs = np.zeros_like(vs, dtype=np.float64)
    solid = np.isfinite(vp) & np.isfinite(vs) & (vp > 0.0) & (vs > 0.0)
    if np.any(solid):
        vp_km_s = vp[solid] / 1000.0
        qp_solid = HAN_SONG_QP_COEFFICIENT * (vp_km_s ** HAN_SONG_QP_EXPONENT)
        gamma = vp[solid] / vs[solid]
        qs_solid = 4.0 * qp_solid / (3.0 * (gamma ** 2))
        qp[solid] = qp_solid
        qs[solid] = qs_solid
    return qp, qs


def _load_mat_model_if_enabled(cfg):
    if not bool(cfg.use_mat_model):
        return None

    model_path = _mat_model_path(cfg)
    if not os.path.exists(model_path):
        print(f"Model MAT not found: {model_path}. Fallback to uniform model.")
        return None

    try:
        import scipy.io as sio
    except Exception as exc:
        print(f"scipy.io unavailable ({exc}). Fallback to uniform model.")
        return None

    try:
        data = sio.loadmat(model_path)
    except Exception as exc:
        print(f"Failed to read MAT model ({exc}). Fallback to uniform model.")
        return None

    used_vmodel_single_field = False
    used_vs_model_single_field = False
    has_full_fields = False
    if all(key in data for key in ("vp", "vs", "density")):
        vp = np.asarray(data["vp"], dtype=np.float64)
        vs = np.asarray(data["vs"], dtype=np.float64)
        density = np.asarray(data["density"], dtype=np.float64)
        has_full_fields = True
    elif "vmodel" in data:
        vp = np.asarray(data["vmodel"], dtype=np.float64)
        used_vmodel_single_field = True
    elif "vs_model" in data:
        vs = np.asarray(data["vs_model"], dtype=np.float64)
        used_vs_model_single_field = True
    else:
        print(
            "MAT model missing ['vp','vs','density'], single 'vmodel', or single 'vs_model'. "
            "Fallback to uniform model."
        )
        return None

    expected = _physical_shape(cfg)
    primary_velocity = vs if used_vs_model_single_field else vp

    # If variation is mainly along axis-0, MAT is likely [z, x], so transpose to solver [x, z].
    g0 = float(np.mean(np.abs(np.diff(primary_velocity, axis=0))))
    g1 = float(np.mean(np.abs(np.diff(primary_velocity, axis=1))))
    transposed = False
    if g0 > 3.0 * max(g1, 1e-12):
        if has_full_fields:
            vp = vp.T
            vs = vs.T
            density = density.T
        elif used_vs_model_single_field:
            vs = vs.T
        else:
            vp = vp.T
        transposed = True

    shape_resampled = False
    primary_velocity = vs if used_vs_model_single_field else vp
    if primary_velocity.shape != expected or (has_full_fields and (vs.shape != expected or density.shape != expected)):
        if has_full_fields:
            vp = _resample_2d_to_shape(vp, expected)
            vs = _resample_2d_to_shape(vs, expected)
            density = _resample_2d_to_shape(density, expected)
        elif used_vs_model_single_field:
            vs = _resample_2d_to_shape(vs, expected)
        else:
            vp = _resample_2d_to_shape(vp, expected)
        shape_resampled = True

    empirical_vmodel = False
    if used_vmodel_single_field:
        vs, density = _estimate_vs_density_from_vp(vp)
        empirical_vmodel = True
    elif used_vs_model_single_field:
        vp, density = _estimate_vp_density_from_vs(vs)

    # An air cell has no propagating P or S velocity.  Preserve that invariant
    # for all input variants, including Vs-only models.
    air_mask = (~np.isfinite(vp)) | (~np.isfinite(vs)) | (vp <= 0.0) | (vs <= 0.0)
    vp = np.where(air_mask, 0.0, vp)
    vs = np.where(air_mask, 0.0, vs)
    density = np.where(air_mask, 1.0, density)

    # Density auto unit conversion: g/cm^3 -> kg/m^3.
    density_scaled = False
    if (not empirical_vmodel) and float(np.nanmax(density)) < 100.0:
        density = density * 1000.0
        density_scaled = True

    print(
        "Loaded MAT model: "
        f"{os.path.basename(model_path)} "
        f"(transpose={'yes' if transposed else 'no'}, "
        f"resample_to={expected if shape_resampled else 'no'}, "
            f"density_x1000={'yes' if density_scaled else 'no'}, "
            f"single_vmodel={'yes' if used_vmodel_single_field else 'no'}, "
            f"single_vs_model={'yes' if used_vs_model_single_field else 'no'}, "
            f"vp_vs_ratio={VP_VS_RATIO_FROM_VS_MODEL if used_vs_model_single_field else 'n/a'}, "
            f"empirical_vmodel={'yes' if empirical_vmodel else 'no'})"
        )
    return vp, vs, density


def _setup_material_numpy(cfg, n_phys_x, n_phys_z, nabs):
    model = _load_mat_model_if_enabled(cfg)
    if model is None:
        vp_phys = np.full((n_phys_x, n_phys_z), 1000.0, dtype=np.float64)
        vs_phys = np.full((n_phys_x, n_phys_z), 570.0, dtype=np.float64)
        density_phys = np.full((n_phys_x, n_phys_z), 2000.0, dtype=np.float64)
    else:
        vp_phys, vs_phys, density_phys = model

    # External expanded grid: left/right/bottom M-PML padding. Topography air cells stay in the physical grid.
    pad_spec = ((nabs, nabs), (0, nabs))
    vp = np.pad(vp_phys, pad_spec, mode="edge")
    vs = np.pad(vs_phys, pad_spec, mode="edge")
    density = np.pad(density_phys, pad_spec, mode="edge")

    lame1 = density * (vp**2 - 2.0 * vs**2)
    lame2 = density * (vs**2)
    return vp, density, lame1, lame2


def _simulate_numpy(cfg, rec_ix, rec_z, progress_desc):
    k_steps = int(round(cfg.total_time_s / cfg.dt))
    snap_k = int(round(cfg.snapshot_time_s / cfg.dt))
    c1, c2 = 1.125, -0.04166667

    n_phys_x, n_phys_z, nabs, nx, nz, x0, z0 = _expanded_grid_shape(cfg)
    rec_ix_comp = rec_ix + x0
    rec_z_comp = int(rec_z) + z0
    src_ix_comp = int(cfg.source_ix) + x0
    src_iz_comp = int(cfg.source_iz) + z0

    vp, density, lame1, lame2 = _setup_material_numpy(cfg, n_phys_x, n_phys_z, nabs)
    dx_grid, dy_grid = _build_pml_numpy(cfg, vp, n_phys_x, n_phys_z, nabs, nx, nz)

    zeros = lambda: np.zeros((nx, nz), dtype=np.float64)
    U_x, V_x, P_x, Q_x, R_x = zeros(), zeros(), zeros(), zeros(), zeros()
    U_y, V_y, P_y, Q_y, R_y = zeros(), zeros(), zeros(), zeros(), zeros()
    U, V, P, Q, R = zeros(), zeros(), zeros(), zeros(), zeros()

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
    damp_x_i, damp_z_i = _compute_pml_effective_damping(cfg, dx_i, dy_i)

    ax = (1.0 - 0.5 * cfg.dt * damp_x_i) / (1.0 + 0.5 * cfg.dt * damp_x_i)
    bx = 1.0 / (1.0 + 0.5 * cfg.dt * damp_x_i)
    ay = (1.0 - 0.5 * cfg.dt * damp_z_i) / (1.0 + 0.5 * cfg.dt * damp_z_i)
    by = 1.0 / (1.0 + 0.5 * cfg.dt * damp_z_i)

    nrec = rec_ix.size
    seismogram_u = np.zeros((k_steps, nrec), dtype=np.float64)
    seismogram_v = np.zeros((k_steps, nrec), dtype=np.float64)
    disp_record = np.zeros((k_steps, nrec), dtype=np.float64)
    disp_cum = np.zeros(nrec, dtype=np.float64)
    vx_snap = None
    vy_snap = None

    for k in _iter_steps(k_steps, progress_desc):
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

        tau = math.pi * cfg.fm * ((k + 1) - 1000) * cfg.dt
        V[src_ix_comp, src_iz_comp] = 100.0 * (1.0 - 2.0 * tau * tau) * math.exp(-(tau * tau))

        dU_dx = c1 * (U[i0, j0] - U[im1, j0]) + c2 * (U[ip1, j0] - U[im2, j0])
        dV_dz = c1 * (V[i0, j0] - V[i0, jm1]) + c2 * (V[i0, jp1] - V[i0, jm2])
        dV_dx_r = c1 * (V[ip1, j0] - V[i0, j0]) + c2 * (V[ip2, j0] - V[im1, j0])
        dU_dz_r = c1 * (U[i0, jp1] - U[i0, j0]) + c2 * (U[i0, jp2] - U[i0, jm1])

        P_x[i0, j0] = ax * P_x[i0, j0] + bx * (lame1_i + 2.0 * lame2_i) * (cfg.dt / cfg.dx) * dU_dx
        P_y[i0, j0] = ay * P_y[i0, j0] + by * lame1_i * (cfg.dt / cfg.dz) * dV_dz
        P[i0, j0] = P_x[i0, j0] + P_y[i0, j0]

        Q_x[i0, j0] = ax * Q_x[i0, j0] + bx * lame1_i * (cfg.dt / cfg.dx) * dU_dx
        Q_y[i0, j0] = ay * Q_y[i0, j0] + by * (lame1_i + 2.0 * lame2_i) * (cfg.dt / cfg.dz) * dV_dz
        Q[i0, j0] = Q_x[i0, j0] + Q_y[i0, j0]

        R_x[i0, j0] = ax * R_x[i0, j0] + bx * lame2_i * (cfg.dt / cfg.dx) * dV_dx_r
        R_y[i0, j0] = ay * R_y[i0, j0] + by * lame2_i * (cfg.dt / cfg.dz) * dU_dz_r
        R[i0, j0] = R_x[i0, j0] + R_y[i0, j0]

        u_rec = U[rec_ix_comp, rec_z_comp]
        v_rec = V[rec_ix_comp, rec_z_comp]
        seismogram_u[k, :] = u_rec
        seismogram_v[k, :] = v_rec
        disp_cum += v_rec * cfg.dt
        disp_record[k, :] = disp_cum

        if k == snap_k:
            vx_snap = U[x0 : x0 + n_phys_x, z0 : z0 + n_phys_z].copy()
            vy_snap = V[x0 : x0 + n_phys_x, z0 : z0 + n_phys_z].copy()

    if vx_snap is None or vy_snap is None:
        vx_snap = U[x0 : x0 + n_phys_x, z0 : z0 + n_phys_z].copy()
        vy_snap = V[x0 : x0 + n_phys_x, z0 : z0 + n_phys_z].copy()

    return {
        "vx_snapshot": vx_snap,
        "vy_snapshot": vy_snap,
        "vertical_displacement": disp_record,
        "seismogram_U": seismogram_u,
        "seismogram_V": seismogram_v,
        "receiver_ix": rec_ix,
        "receiver_depth_idx": rec_z,
    }


def _simulate_torch(cfg, rec_ix, rec_z, device="cuda", dtype="float32", progress_desc="FD"):
    if torch is None:
        print("Torch is not available, fallback to NumPy simulation.")
        return _simulate_numpy(cfg, rec_ix, rec_z, progress_desc.replace("torch", "numpy"))
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available, fallback to CPU.")
        device = "cpu"
    if dtype not in ("float32", "float64"):
        raise ValueError("dtype must be float32 or float64")

    tdtype = torch.float32 if dtype == "float32" else torch.float64
    tdev = torch.device(device)

    k_steps = int(round(cfg.total_time_s / cfg.dt))
    snap_k = int(round(cfg.snapshot_time_s / cfg.dt))
    c1, c2 = 1.125, -0.04166667

    n_phys_x, n_phys_z, nabs, nx, nz, x0, z0 = _expanded_grid_shape(cfg)
    rec_ix_comp = rec_ix + x0
    rec_z_comp = int(rec_z) + z0
    src_ix_comp = int(cfg.source_ix) + x0
    src_iz_comp = int(cfg.source_iz) + z0

    vp_np, density_np, lame1_np, lame2_np = _setup_material_numpy(cfg, n_phys_x, n_phys_z, nabs)
    dx_np, dy_np = _build_pml_numpy(cfg, vp_np, n_phys_x, n_phys_z, nabs, nx, nz)

    density = torch.as_tensor(density_np, dtype=tdtype, device=tdev)
    lame1 = torch.as_tensor(lame1_np, dtype=tdtype, device=tdev)
    lame2 = torch.as_tensor(lame2_np, dtype=tdtype, device=tdev)
    dx_grid = torch.as_tensor(dx_np, dtype=tdtype, device=tdev)
    dy_grid = torch.as_tensor(dy_np, dtype=tdtype, device=tdev)

    zeros = lambda: torch.zeros((nx, nz), dtype=tdtype, device=tdev)
    U_x, V_x, P_x, Q_x, R_x = zeros(), zeros(), zeros(), zeros(), zeros()
    U_y, V_y, P_y, Q_y, R_y = zeros(), zeros(), zeros(), zeros(), zeros()
    U, V, P, Q, R = zeros(), zeros(), zeros(), zeros(), zeros()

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
    damp_x_i, damp_z_i = _compute_pml_effective_damping(cfg, dx_i, dy_i)

    ax = (1.0 - 0.5 * cfg.dt * damp_x_i) / (1.0 + 0.5 * cfg.dt * damp_x_i)
    bx = 1.0 / (1.0 + 0.5 * cfg.dt * damp_x_i)
    ay = (1.0 - 0.5 * cfg.dt * damp_z_i) / (1.0 + 0.5 * cfg.dt * damp_z_i)
    by = 1.0 / (1.0 + 0.5 * cfg.dt * damp_z_i)

    rec_ix_t = torch.as_tensor(rec_ix_comp, dtype=torch.long, device=tdev)
    nrec = rec_ix.size
    seismogram_u = torch.zeros((k_steps, nrec), dtype=tdtype, device=tdev)
    seismogram_v = torch.zeros((k_steps, nrec), dtype=tdtype, device=tdev)
    disp_record = torch.zeros((k_steps, nrec), dtype=tdtype, device=tdev)
    disp_cum = torch.zeros((nrec,), dtype=tdtype, device=tdev)

    vx_snap = None
    vy_snap = None

    with torch.no_grad():
        for k in _iter_steps(k_steps, progress_desc):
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

            tau = math.pi * cfg.fm * ((k + 1) - 1000) * cfg.dt
            V[src_ix_comp, src_iz_comp] = 100.0 * (1.0 - 2.0 * tau * tau) * math.exp(-(tau * tau))

            dU_dx = c1 * (U[i0, j0] - U[im1, j0]) + c2 * (U[ip1, j0] - U[im2, j0])
            dV_dz = c1 * (V[i0, j0] - V[i0, jm1]) + c2 * (V[i0, jp1] - V[i0, jm2])
            dV_dx_r = c1 * (V[ip1, j0] - V[i0, j0]) + c2 * (V[ip2, j0] - V[im1, j0])
            dU_dz_r = c1 * (U[i0, jp1] - U[i0, j0]) + c2 * (U[i0, jp2] - U[i0, jm1])

            P_x[i0, j0] = ax * P_x[i0, j0] + bx * (lame1_i + 2.0 * lame2_i) * (cfg.dt / cfg.dx) * dU_dx
            P_y[i0, j0] = ay * P_y[i0, j0] + by * lame1_i * (cfg.dt / cfg.dz) * dV_dz
            P[i0, j0] = P_x[i0, j0] + P_y[i0, j0]

            Q_x[i0, j0] = ax * Q_x[i0, j0] + bx * lame1_i * (cfg.dt / cfg.dx) * dU_dx
            Q_y[i0, j0] = ay * Q_y[i0, j0] + by * (lame1_i + 2.0 * lame2_i) * (cfg.dt / cfg.dz) * dV_dz
            Q[i0, j0] = Q_x[i0, j0] + Q_y[i0, j0]

            R_x[i0, j0] = ax * R_x[i0, j0] + bx * lame2_i * (cfg.dt / cfg.dx) * dV_dx_r
            R_y[i0, j0] = ay * R_y[i0, j0] + by * lame2_i * (cfg.dt / cfg.dz) * dU_dz_r
            R[i0, j0] = R_x[i0, j0] + R_y[i0, j0]

            u_rec = U[rec_ix_t, rec_z_comp]
            v_rec = V[rec_ix_t, rec_z_comp]
            seismogram_u[k, :] = u_rec
            seismogram_v[k, :] = v_rec
            disp_cum = disp_cum + v_rec * cfg.dt
            disp_record[k, :] = disp_cum

            if k == snap_k:
                vx_snap = U[x0 : x0 + n_phys_x, z0 : z0 + n_phys_z].clone()
                vy_snap = V[x0 : x0 + n_phys_x, z0 : z0 + n_phys_z].clone()

    if vx_snap is None or vy_snap is None:
        vx_snap = U[x0 : x0 + n_phys_x, z0 : z0 + n_phys_z].clone()
        vy_snap = V[x0 : x0 + n_phys_x, z0 : z0 + n_phys_z].clone()

    return {
        "vx_snapshot": _safe_torch_to_numpy(vx_snap),
        "vy_snapshot": _safe_torch_to_numpy(vy_snap),
        "vertical_displacement": _safe_torch_to_numpy(disp_record),
        "seismogram_U": _safe_torch_to_numpy(seismogram_u),
        "seismogram_V": _safe_torch_to_numpy(seismogram_v),
        "receiver_ix": rec_ix,
        "receiver_depth_idx": rec_z,
    }


def simulate_fd(
    cfg=None,
    backend="torch",
    device="cuda",
    dtype="float32",
    receiver_layout="offset_from_source",
    legacy_num_receivers=24,
    legacy_spacing_cells=4,
    legacy_receiver_depth_idx=4,
):
    """Run the elastic solver and return snapshots and receiver records."""
    if cfg is None:
        cfg = FDConfig()
    _validate_cfg(cfg)

    rec_ix, rec_z = _resolve_receivers(
        cfg=cfg,
        receiver_layout=receiver_layout,
        legacy_num_receivers=legacy_num_receivers,
        legacy_spacing_cells=legacy_spacing_cells,
        legacy_receiver_depth_idx=legacy_receiver_depth_idx,
    )
    progress_desc = f"FD ({backend})"

    if backend == "numpy":
        return _simulate_numpy(cfg, rec_ix, rec_z, progress_desc=progress_desc)
    if backend == "torch":
        return _simulate_torch(
            cfg,
            rec_ix,
            rec_z,
            device=device,
            dtype=dtype,
            progress_desc=progress_desc,
        )
    raise ValueError("backend must be 'torch' or 'numpy'")


def run_simulation(
    backend="torch",
    device="cuda",
    dtype="float32",
    cfg=None,
):
    """Compatibility entry point returning horizontal and vertical records."""
    if cfg is None:
        cfg = FDConfig(total_time_s=5.0, dt=1.0e-4, source_ix=200, source_iz=250, receiver_depth_idx=4)

    result = simulate_fd(
        cfg=cfg,
        backend=backend,
        device=device,
        dtype=dtype,
        receiver_layout="legacy_from_origin",
        legacy_num_receivers=24,
        legacy_spacing_cells=4,
        legacy_receiver_depth_idx=4,
    )
    return result["seismogram_U"], result["seismogram_V"]


def _to_bwr_rgb(arr, clip_value=None):
    a = np.asarray(arr, dtype=np.float64)
    if clip_value is None:
        clip_value = float(np.percentile(np.abs(a), 99.0))
    if clip_value <= 0.0:
        clip_value = 1.0
    x = np.clip(a / clip_value, -1.0, 1.0)

    pos = x >= 0.0
    r = np.where(pos, 255.0, 255.0 * (1.0 + x))
    g = np.where(pos, 255.0 * (1.0 - x), 255.0 * (1.0 + x))
    b = np.where(pos, 255.0 * (1.0 - x), 255.0)

    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def _plot_snapshot_pillow_with_axes(field, out_path, title, cbar_label, cfg):
    from PIL import Image, ImageDraw

    # field is [x,z]; display as image [z,x]
    data = np.asarray(field, dtype=np.float64).T
    clip = float(np.percentile(np.abs(data), 99.0))
    if clip <= 0.0:
        clip = 1.0
    rgb = _to_bwr_rgb(data, clip_value=clip)

    w, h = 1320, 980
    ml, mr, mt, mb = 95, 210, 70, 90
    pw, ph = w - ml - mr, h - mt - mb

    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    im = Image.fromarray(rgb, mode="RGB")
    nearest = Image.NEAREST
    if hasattr(Image, "Resampling"):
        nearest = Image.Resampling.BILINEAR
    im = im.resize((pw, ph), resample=nearest)
    img.paste(im, (ml, mt))
    draw.rectangle([ml, mt, ml + pw, mt + ph], outline=(30, 40, 55), width=2)

    n_phys_x, n_phys_z = _physical_shape(cfg)
    x_max = (n_phys_x - 1) * cfg.dx
    z_max = (n_phys_z - 1) * cfg.dz
    x_step = 25.0 if x_max <= 260 else 50.0
    z_step = 25.0 if z_max <= 260 else 50.0

    def xpix(xm):
        return ml + (float(xm) / float(x_max)) * pw

    def zpix(zm):
        return mt + (float(zm) / float(z_max)) * ph

    # Grid/ticks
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

    # Colorbar
    cb_w = 28
    cb_x0 = ml + pw + 55
    cb_y0 = mt
    cb_h = ph
    vals = np.linspace(clip, -clip, cb_h, dtype=np.float64).reshape(-1, 1)
    cbar_rgb = _to_bwr_rgb(vals, clip_value=clip)
    cbar_im = Image.fromarray(cbar_rgb, mode="RGB").resize((cb_w, cb_h))
    img.paste(cbar_im, (cb_x0, cb_y0))
    draw.rectangle([cb_x0, cb_y0, cb_x0 + cb_w, cb_y0 + cb_h], outline=(25, 25, 25), width=1)

    draw.text((cb_x0 + cb_w + 10, cb_y0 - 6), f"+{clip:.3g}", fill=(30, 35, 50))
    draw.text((cb_x0 + cb_w + 10, cb_y0 + cb_h // 2 - 8), "0", fill=(30, 35, 50))
    draw.text((cb_x0 + cb_w + 10, cb_y0 + cb_h - 12), f"-{clip:.3g}", fill=(30, 35, 50))
    draw.text((cb_x0 - 4, cb_y0 + cb_h + 12), cbar_label, fill=(30, 35, 50))

    # Titles/axis labels
    draw.text((ml, 22), title, fill=(20, 25, 40))
    draw.text((ml + pw // 2 - 22, h - 30), "X (m)", fill=(20, 25, 40))
    draw.text((22, mt - 4), "Z (m)", fill=(20, 25, 40))

    img.save(out_path)


def _prepare_wiggle_data(disp_record, rec_ix, cfg, tmax_ms=500.0):
    time_ms = np.arange(disp_record.shape[0], dtype=np.float64) * cfg.dt * 1000.0
    if time_ms.size == 0:
        return np.empty((0, disp_record.shape[1])), np.empty((0,)), np.asarray([])
    t_end = min(float(tmax_ms), float(time_ms[-1]))
    mask = time_ms <= t_end + 1e-12
    data = np.asarray(disp_record[mask, :], dtype=np.float64)
    t_ms = time_ms[mask]
    offsets_m = (np.asarray(rec_ix, dtype=np.float64) - float(cfg.source_ix)) * float(cfg.dx)

    # Remove DC drift and normalize each trace for standard wiggle display.
    data = data - np.mean(data, axis=0, keepdims=True)
    amp = np.max(np.abs(data), axis=0, keepdims=True)
    amp[amp < 1e-12] = 1.0
    data_n = data / amp
    return data_n, t_ms, offsets_m


def _plot_wiggle_matplotlib(disp_record, rec_ix, cfg, out_path="seismogram_surface_vy_displacement_500ms.png"):
    import matplotlib.pyplot as plt

    data_n, t_ms, offsets_m = _prepare_wiggle_data(disp_record, rec_ix, cfg, tmax_ms=500.0)
    if data_n.size == 0:
        return

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111)

    if offsets_m.size > 1:
        spacing = float(np.median(np.diff(offsets_m)))
    else:
        spacing = 1.0
    wiggle_scale = 0.42 * spacing

    for i in range(data_n.shape[1]):
        x0 = offsets_m[i]
        x = x0 + wiggle_scale * data_n[:, i]
        ax.plot(x, t_ms, color="black", linewidth=0.7)

    ax.set_xlim(float(offsets_m.min()) - spacing, float(offsets_m.max()) + spacing)
    ax.set_ylim(500.0, 0.0)
    ax.set_xlabel("Offset (m)")
    ax.set_ylabel("Time (ms)")
    ax.set_title("Surface Vertical Displacement Seismogram (Wiggle, Normalized)")
    ax.grid(True, which="major", linestyle="-", linewidth=0.4, alpha=0.45)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_wiggle_pillow(disp_record, rec_ix, cfg, out_path="seismogram_surface_vy_displacement_500ms.png"):
    from PIL import Image, ImageDraw

    data_n, t_ms, offsets_m = _prepare_wiggle_data(disp_record, rec_ix, cfg, tmax_ms=500.0)
    if data_n.size == 0:
        return

    w, h = 1300, 900
    ml, mr, mt, mb = 110, 70, 70, 85
    pw = w - ml - mr
    ph = h - mt - mb

    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    off_min = float(offsets_m.min())
    off_max = float(offsets_m.max())
    if abs(off_max - off_min) < 1e-12:
        off_max = off_min + 1.0

    t_min = 0.0
    t_max = 500.0

    def xpix(off):
        return ml + (off - off_min) / (off_max - off_min) * pw

    def ypix(t):
        return mt + (t - t_min) / (t_max - t_min) * ph

    # Axes box
    draw.rectangle([ml, mt, ml + pw, mt + ph], outline=(30, 40, 55), width=2)

    # Grid lines and ticks
    for tm in range(0, 501, 50):
        y = ypix(float(tm))
        draw.line([ml, y, ml + pw, y], fill=(210, 210, 210), width=1)
        draw.text((ml - 48, y - 8), f"{tm}", fill=(40, 45, 60))

    x_tick_start = int(math.floor(off_min / 5.0) * 5)
    x_tick_end = int(math.ceil(off_max / 5.0) * 5)
    for xm in range(x_tick_start, x_tick_end + 1, 5):
        x = xpix(float(xm))
        draw.line([x, mt, x, mt + ph], fill=(225, 225, 225), width=1)
        draw.text((x - 8, mt + ph + 10), f"{xm}", fill=(40, 45, 60))

    # Wiggles
    if offsets_m.size > 1:
        spacing_px = float(np.median(np.diff([xpix(v) for v in offsets_m])))
    else:
        spacing_px = 18.0
    amp_scale_px = 0.42 * spacing_px

    yv = np.asarray([ypix(v) for v in t_ms], dtype=np.float64)
    for i in range(data_n.shape[1]):
        x0 = xpix(float(offsets_m[i]))
        xv = x0 + amp_scale_px * data_n[:, i]
        pts = np.column_stack([xv, yv]).astype(np.int32)
        draw.line([tuple(p) for p in pts], fill=(0, 0, 0), width=1)

    # Labels
    draw.text((w // 2 - 120, 18), "Surface Vertical Displacement Seismogram (Wiggle, Normalized)", fill=(20, 25, 40))
    draw.text((w // 2 - 35, h - 30), "Offset (m)", fill=(20, 25, 40))
    draw.text((20, 20), "Time (ms)", fill=(20, 25, 40))

    img.save(out_path)


def _plot_receiver_xt_pillow(seismogram_v, rec_ix, cfg, out_path="receiver_xt_vy_5s.png"):
    from PIL import Image, ImageDraw

    data = np.asarray(seismogram_v, dtype=np.float64)
    if data.ndim != 2 or data.shape[0] == 0 or data.shape[1] == 0:
        return None

    rec_ix = np.asarray(rec_ix, dtype=np.int64)
    x_m = rec_ix.astype(np.float64) * float(cfg.dx)
    x_min = float(np.min(x_m))
    x_max = float(np.max(x_m))
    if abs(x_max - x_min) < 1e-12:
        x_max = x_min + 1.0

    clip = float(np.percentile(np.abs(data), 99.0))
    if clip <= 0.0:
        clip = 1.0
    rgb = _to_bwr_rgb(data, clip_value=clip)

    w, h = 1320, 980
    ml, mr, mt, mb = 95, 210, 70, 90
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

    def xpix(xv):
        return ml + (float(xv) - x_min) / (x_max - x_min) * pw

    t_max = float(cfg.total_time_s)

    def ypix(tv):
        return mt + (float(tv) / t_max) * ph

    # Grid and ticks
    x_step = 20.0
    x_tick_start = int(math.floor(x_min / x_step) * x_step)
    x_tick_end = int(math.ceil(x_max / x_step) * x_step)
    for xv in range(x_tick_start, x_tick_end + 1, int(x_step)):
        x = xpix(float(xv))
        draw.line([x, mt, x, mt + ph], fill=(228, 228, 228), width=1)
        draw.text((x - 10, mt + ph + 10), f"{xv}", fill=(35, 40, 55))

    if t_max <= 1.0:
        t_step = 0.1
    elif t_max <= 5.0:
        t_step = 0.5
    else:
        t_step = 1.0
    nticks = int(round(t_max / t_step))
    for i in range(nticks + 1):
        tv = i * t_step
        y = ypix(tv)
        draw.line([ml, y, ml + pw, y], fill=(228, 228, 228), width=1)
        draw.text((ml - 56, y - 8), f"{tv:g}", fill=(35, 40, 55))

    # Colorbar
    cb_w = 28
    cb_x0 = ml + pw + 55
    cb_y0 = mt
    cb_h = ph
    vals = np.linspace(clip, -clip, cb_h, dtype=np.float64).reshape(-1, 1)
    cbar_rgb = _to_bwr_rgb(vals, clip_value=clip)
    cbar_im = Image.fromarray(cbar_rgb, mode="RGB").resize((cb_w, cb_h))
    img.paste(cbar_im, (cb_x0, cb_y0))
    draw.rectangle([cb_x0, cb_y0, cb_x0 + cb_w, cb_y0 + cb_h], outline=(25, 25, 25), width=1)
    draw.text((cb_x0 + cb_w + 10, cb_y0 - 6), f"+{clip:.3g}", fill=(30, 35, 50))
    draw.text((cb_x0 + cb_w + 10, cb_y0 + cb_h // 2 - 8), "0", fill=(30, 35, 50))
    draw.text((cb_x0 + cb_w + 10, cb_y0 + cb_h - 12), f"-{clip:.3g}", fill=(30, 35, 50))
    draw.text((cb_x0 - 8, cb_y0 + cb_h + 12), "Vy (m/s)", fill=(30, 35, 50))

    draw.text((ml, 22), "Wavefield-Style Receiver Gather (Vy x-t Image)", fill=(20, 25, 40))
    draw.text((ml + pw // 2 - 22, h - 30), "X (m)", fill=(20, 25, 40))
    draw.text((18, mt - 2), "Time (s)", fill=(20, 25, 40))

    img.save(out_path)
    return out_path


def _plot_with_matplotlib(vx_snap, vy_snap, disp_record, rec_ix, cfg, output_dir="."):
    import matplotlib.pyplot as plt

    snap_ms = cfg.snapshot_time_s * 1000.0
    n_phys_x, n_phys_z = _physical_shape(cfg)
    x_m = np.arange(n_phys_x) * cfg.dx
    z_m = np.arange(n_phys_z) * cfg.dz
    extent = [x_m.min(), x_m.max(), z_m.max(), z_m.min()]

    fig1 = plt.figure(figsize=(8, 6))
    ax1 = fig1.add_subplot(111)
    im1 = ax1.imshow(vx_snap.T, extent=extent, cmap="seismic", aspect="auto")
    ax1.set_title(f"Wavefield Snapshot Vx at {snap_ms:.1f} ms")
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Z (m)")
    fig1.colorbar(im1, ax=ax1, label="Vx (m/s)")
    fig1.tight_layout()
    fig1.savefig(os.path.join(output_dir, "snapshot_vx_130ms.png"), dpi=300)
    plt.close(fig1)

    fig2 = plt.figure(figsize=(8, 6))
    ax2 = fig2.add_subplot(111)
    im2 = ax2.imshow(vy_snap.T, extent=extent, cmap="seismic", aspect="auto")
    ax2.set_title(f"Wavefield Snapshot Vy at {snap_ms:.1f} ms")
    ax2.set_xlabel("X (m)")
    ax2.set_ylabel("Z (m)")
    fig2.colorbar(im2, ax=ax2, label="Vy (m/s)")
    fig2.tight_layout()
    fig2.savefig(os.path.join(output_dir, "snapshot_vy_130ms.png"), dpi=300)
    plt.close(fig2)

    _plot_wiggle_matplotlib(
        disp_record=disp_record,
        rec_ix=rec_ix,
        cfg=cfg,
        out_path=os.path.join(output_dir, "seismogram_surface_vy_displacement_500ms.png"),
    )


def _plot_with_pillow(vx_snap, vy_snap, disp_record, rec_ix, cfg, output_dir="."):
    snap_ms = cfg.snapshot_time_s * 1000.0

    _plot_snapshot_pillow_with_axes(
        field=vx_snap,
        out_path=os.path.join(output_dir, "snapshot_vx_130ms.png"),
        title=f"Wavefield Snapshot Vx at {snap_ms:.1f} ms",
        cbar_label="Vx (m/s)",
        cfg=cfg,
    )
    _plot_snapshot_pillow_with_axes(
        field=vy_snap,
        out_path=os.path.join(output_dir, "snapshot_vy_130ms.png"),
        title=f"Wavefield Snapshot Vy at {snap_ms:.1f} ms",
        cbar_label="Vy (m/s)",
        cfg=cfg,
    )
    _plot_wiggle_pillow(
        disp_record=disp_record,
        rec_ix=rec_ix,
        cfg=cfg,
        out_path=os.path.join(output_dir, "seismogram_surface_vy_displacement_500ms.png"),
    )


def _to_layer_rgb(arr, vmin=None, vmax=None):
    a = np.asarray(arr, dtype=np.float64)
    if vmin is None:
        vmin = float(np.min(a))
    if vmax is None:
        vmax = float(np.max(a))
    if vmax <= vmin:
        vmax = vmin + 1.0

    x = np.clip((a - vmin) / (vmax - vmin), 0.0, 1.0)
    anchors = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)
    colors = np.array(
        [
            [18.0, 58.0, 112.0],   # deep blue
            [51.0, 136.0, 189.0],  # blue-cyan
            [198.0, 225.0, 120.0], # yellow-green
            [240.0, 172.0, 65.0],  # orange
            [152.0, 84.0, 34.0],   # brown
        ],
        dtype=np.float64,
    )

    r = np.interp(x, anchors, colors[:, 0])
    g = np.interp(x, anchors, colors[:, 1])
    b = np.interp(x, anchors, colors[:, 2])
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def generate_layer_source_receiver_schematic(
    cfg,
    rec_ix,
    out_path="layer_source_receiver_layout.png",
    property_name="vp",
):
    """
    Plot physical-layer background with source and receiver locations.
    """
    from PIL import Image, ImageDraw

    rec_ix = np.asarray(rec_ix, dtype=np.int64)

    model = _load_mat_model_if_enabled(cfg)
    if model is None:
        n_phys_x, n_phys_z = _physical_shape(cfg)
        vp = np.full((n_phys_x, n_phys_z), 1000.0, dtype=np.float64)
        vs = np.full((n_phys_x, n_phys_z), 570.0, dtype=np.float64)
        density = np.full((n_phys_x, n_phys_z), 2000.0, dtype=np.float64)
    else:
        vp, vs, density = model

    key = str(property_name).lower()
    if key == "vs":
        field = vs
        field_label = "Vs (m/s)"
    elif key == "density":
        field = density
        field_label = "Density (kg/m^3)"
    else:
        field = vp
        field_label = "Vp (m/s)"
        key = "vp"

    # field is [x,z]; image should be [z,x]
    data = np.asarray(field, dtype=np.float64).T
    vmin = float(np.percentile(data, 1.0))
    vmax = float(np.percentile(data, 99.0))
    rgb = _to_layer_rgb(data, vmin=vmin, vmax=vmax)

    w, h = 1500, 980
    ml, mr, mt, mb = 95, 250, 70, 90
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

    n_phys_x, n_phys_z = _physical_shape(cfg)
    x_max = (n_phys_x - 1) * cfg.dx
    z_max = (n_phys_z - 1) * cfg.dz
    x_step = 25.0 if x_max <= 260 else 50.0
    z_step = 25.0 if z_max <= 260 else 50.0

    def xpix(xm):
        return ml + (float(xm) / float(x_max)) * pw

    def zpix(zm):
        return mt + (float(zm) / float(z_max)) * ph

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

    # Source marker (red target)
    sx = xpix(cfg.source_ix * cfg.dx)
    sz = zpix(cfg.source_iz * cfg.dz)
    rr = 7
    draw.ellipse([sx - rr, sz - rr, sx + rr, sz + rr], outline=(175, 28, 33), width=2, fill=(230, 78, 82))
    draw.line([sx - 12, sz, sx + 12, sz], fill=(175, 28, 33), width=2)
    draw.line([sx, sz - 12, sx, sz + 12], fill=(175, 28, 33), width=2)

    # Receiver markers (blue bars)
    rz = zpix(cfg.receiver_depth_idx * cfg.dz)
    for rx_idx in rec_ix:
        rx = xpix(float(rx_idx) * cfg.dx)
        draw.rectangle([rx - 2, rz - 9, rx + 2, rz - 1], fill=(22, 93, 199), outline=(22, 93, 199))

    if rec_ix.size > 0:
        rx0 = xpix(float(rec_ix[0]) * cfg.dx)
        rx1 = xpix(float(rec_ix[-1]) * cfg.dx)
        draw.line([rx0, rz - 14, rx1, rz - 14], fill=(22, 93, 199), width=2)

    # Colorbar
    cb_w = 28
    cb_x0 = ml + pw + 65
    cb_y0 = mt
    cb_h = ph
    vals = np.linspace(vmax, vmin, cb_h, dtype=np.float64).reshape(-1, 1)
    cbar_rgb = _to_layer_rgb(vals, vmin=vmin, vmax=vmax)
    cbar_im = Image.fromarray(cbar_rgb, mode="RGB").resize((cb_w, cb_h))
    img.paste(cbar_im, (cb_x0, cb_y0))
    draw.rectangle([cb_x0, cb_y0, cb_x0 + cb_w, cb_y0 + cb_h], outline=(25, 25, 25), width=1)
    draw.text((cb_x0 + cb_w + 10, cb_y0 - 6), f"{vmax:.1f}", fill=(30, 35, 50))
    draw.text((cb_x0 + cb_w + 10, cb_y0 + cb_h // 2 - 8), f"{0.5 * (vmin + vmax):.1f}", fill=(30, 35, 50))
    draw.text((cb_x0 + cb_w + 10, cb_y0 + cb_h - 12), f"{vmin:.1f}", fill=(30, 35, 50))
    draw.text((cb_x0 - 2, cb_y0 + cb_h + 12), field_label, fill=(30, 35, 50))

    draw.text((ml, 22), f"Layer Model ({key.upper()}) with Source and Receivers", fill=(20, 25, 40))
    draw.text((ml + pw // 2 - 22, h - 30), "X (m)", fill=(20, 25, 40))
    draw.text((22, mt - 4), "Z (m)", fill=(20, 25, 40))
    draw.text((ml + 8, mt + 8), "Red: Source", fill=(175, 28, 33))
    draw.text((ml + 8, mt + 28), "Blue: Receivers", fill=(22, 93, 199))

    img.save(out_path)
    return out_path


def generate_grid_boundary_partition_schematic(
    cfg,
    rec_ix,
    out_path="grid_boundary_partition_schematic.png",
):
    """
    Generate the boundary partition schematic directly from current model settings:
    - slope free surface through masked Vp=0 air cells
    - external M-PML at left/right/bottom
    - source and receiver locations
    """
    from PIL import Image, ImageDraw

    n_phys_x, n_phys_z, nabs, nx, nz, x0, z0 = _expanded_grid_shape(cfg)
    rec_ix = np.asarray(rec_ix, dtype=np.int64)

    src_comp_x = int(cfg.source_ix) + x0
    src_comp_z = int(cfg.source_iz) + z0
    rec_comp_x = rec_ix + x0
    rec_comp_z = int(cfg.receiver_depth_idx) + z0

    w, h = 1680, 1120
    img = Image.new("RGB", (w, h), (248, 251, 255))
    draw = ImageDraw.Draw(img)

    left, top = 120, 120
    grid_w = 900
    right = left + grid_w
    bottom = top + int(grid_w * nz / nx)

    def px(ix):
        return left + float(ix) / float(nx - 1) * (right - left)

    def pz(iz):
        return top + float(iz) / float(nz - 1) * (bottom - top)

    c_grid = (62, 86, 120)
    c_phys = (234, 245, 255)
    c_pml = (255, 226, 146)
    c_src = (214, 48, 49)
    c_rec = (0, 112, 214)
    c_txt = (30, 42, 62)

    draw.rectangle([left, top, right, bottom], fill=(255, 255, 255), outline=c_grid, width=3)

    # External PML blocks
    draw.rectangle([px(0), top, px(x0 - 1), bottom], fill=c_pml)
    draw.rectangle([px(x0 + n_phys_x), top, px(nx - 1), bottom], fill=c_pml)
    draw.rectangle([left, pz(z0 + n_phys_z), right, pz(nz - 1)], fill=c_pml)

    # Physical domain
    phys_x0 = px(x0)
    phys_x1 = px(x0 + n_phys_x - 1)
    phys_z0 = pz(z0)
    phys_z1 = pz(z0 + n_phys_z - 1)
    draw.rectangle([phys_x0, phys_z0, phys_x1, phys_z1], fill=c_phys, outline=(70, 130, 180), width=3)

    draw.rectangle([left, top, right, bottom], outline=c_grid, width=3)

    # Source
    r = 7
    sx, sz = px(src_comp_x), pz(src_comp_z)
    draw.ellipse([sx - r, sz - r, sx + r, sz + r], fill=c_src, outline=(120, 20, 20), width=2)

    # Receivers
    for rx in rec_comp_x:
        x, z = px(int(rx)), pz(rec_comp_z)
        draw.rectangle([x - 2, z - 9, x + 2, z - 1], fill=c_rec, outline=c_rec)

    draw.text(
        (60, 34),
        "Grid Boundary Partition: Slope Free Surface + Left/Right/Bottom M-PML",
        fill=c_txt,
    )
    draw.text(
        (60, 62),
        (
            f"Computational grid: {nx} x {nz} ; Physical model: {n_phys_x} x {n_phys_z} ; "
            f"dx=dz={cfg.dx:g} m ; PML=M-PML (alpha={cfg.mpml_alpha:g})"
        ),
        fill=c_txt,
    )

    draw.text((px(4), top + 22), f"Left PML x=0..{x0 - 1}", fill=(120, 88, 0))
    draw.text((px(x0 + n_phys_x + 1), top + 22), f"Right PML x={x0 + n_phys_x}..{nx - 1}", fill=(120, 88, 0))
    draw.text((phys_x0 + 12, pz(4)), "No top PML: Vp=0 air cells are masked", fill=(18, 105, 140))
    draw.text((px(175), pz(z0 + n_phys_z + 3)), f"Bottom PML z={z0 + n_phys_z}..{nz - 1}", fill=(120, 88, 0))
    draw.text(
        (phys_x0 + 10, phys_z1 - 22),
        f"Physical domain: x={x0}..{x0 + n_phys_x - 1}, z={z0}..{z0 + n_phys_z - 1}",
        fill=(40, 105, 150),
    )

    draw.line([sx + 12, sz + 2, sx + 230, sz + 34], fill=c_src, width=2)
    draw.text(
        (sx + 235, sz + 24),
        f"Source: phys({cfg.source_ix},{cfg.source_iz}) -> comp({src_comp_x},{src_comp_z})",
        fill=c_src,
    )

    if rec_comp_x.size > 0:
        rx0 = px(int(rec_comp_x[0]))
        rx1 = px(int(rec_comp_x[-1]))
        rz = pz(rec_comp_z)
        draw.line([rx0, rz - 14, rx1, rz - 14], fill=c_rec, width=2)
        draw.text((rx0, rz - 56), f"{rec_comp_x.size} receivers on z={cfg.receiver_depth_idx} (physical)", fill=c_rec)
        draw.text(
            (rx0, rz - 36),
            f"min offset={cfg.receiver_min_offset_m:g} m, spacing={cfg.receiver_spacing_m:g} m",
            fill=c_rec,
        )

    # Legend
    lx, ly = 1090, 170
    draw.rectangle([lx, ly, lx + 540, ly + 350], fill=(255, 255, 255), outline=(170, 182, 198), width=2)
    draw.text((lx + 16, ly + 12), "Legend", fill=c_txt)
    draw.rectangle([lx + 20, ly + 50, lx + 62, ly + 82], fill=c_pml)
    draw.text((lx + 76, ly + 56), "External M-PML region (left/right/bottom)", fill=c_txt)
    draw.rectangle([lx + 20, ly + 96, lx + 62, ly + 128], fill=c_phys, outline=(70, 130, 180), width=2)
    draw.text((lx + 76, ly + 102), "Physical modeling domain", fill=c_txt)
    draw.ellipse([lx + 20, ly + 190, lx + 38, ly + 208], fill=c_src)
    draw.text((lx + 76, ly + 190), "Single source point", fill=c_txt)
    draw.rectangle([lx + 20, ly + 234, lx + 24, ly + 252], fill=c_rec)
    draw.text((lx + 76, ly + 234), "Receiver points", fill=c_txt)
    draw.text((lx + 20, ly + 284), "Slope free surface approximated by air-cell mask", fill=c_txt)
    draw.text((lx + 20, ly + 308), "Solver runs on expanded grid; outputs are cropped to physical grid", fill=c_txt)

    img.save(out_path)
    return out_path


def plot_three_figures(vx_snap, vy_snap, disp_record, rec_ix, cfg, prefer_matplotlib=False, output_dir="."):
    if prefer_matplotlib:
        try:
            _plot_with_matplotlib(vx_snap, vy_snap, disp_record, rec_ix, cfg, output_dir=output_dir)
            return
        except Exception as exc:
            print(f"Matplotlib unavailable ({exc}). Fallback to Pillow PNG writer.")
    _plot_with_pillow(vx_snap, vy_snap, disp_record, rec_ix, cfg, output_dir=output_dir)


def main():
    cfg = FDConfig()
    backend = "torch"
    device = "cuda"
    dtype = "float32"
    prefer_matplotlib = False
    out_dir = cfg.output_dir if os.path.isabs(cfg.output_dir) else os.path.join(os.getcwd(), cfg.output_dir)
    os.makedirs(out_dir, exist_ok=True)

    result = simulate_fd(
        cfg=cfg,
        backend=backend,
        device=device,
        dtype=dtype,
        receiver_layout="full_spread",
    )

    plot_three_figures(
        vx_snap=result["vx_snapshot"],
        vy_snap=result["vy_snapshot"],
        disp_record=result["vertical_displacement"],
        rec_ix=result["receiver_ix"],
        cfg=cfg,
        prefer_matplotlib=prefer_matplotlib,
        output_dir=out_dir,
    )

    print("Done.")
    print(f"Output folder: {out_dir}")
    print(f"Saved: {os.path.join(out_dir, 'snapshot_vx_130ms.png')}")
    print(f"Saved: {os.path.join(out_dir, 'snapshot_vy_130ms.png')}")
    print(f"Saved: {os.path.join(out_dir, 'seismogram_surface_vy_displacement_500ms.png')}")
    xt_fig = _plot_receiver_xt_pillow(
        seismogram_v=result["seismogram_V"],
        rec_ix=result["receiver_ix"],
        cfg=cfg,
        out_path=os.path.join(out_dir, "receiver_xt_vy_5s.png"),
    )
    if xt_fig is not None:
        print(f"Saved: {xt_fig}")
    layer_fig = generate_layer_source_receiver_schematic(
        cfg=cfg,
        rec_ix=result["receiver_ix"],
        out_path=os.path.join(out_dir, "layer_source_receiver_layout.png"),
        property_name="vp",
    )
    print(f"Saved: {layer_fig}")
    schematic = generate_grid_boundary_partition_schematic(
        cfg=cfg,
        rec_ix=result["receiver_ix"],
        out_path=os.path.join(out_dir, "grid_boundary_partition_schematic.png"),
    )
    print(f"Saved: {schematic}")
    print(f"Record length = {cfg.total_time_s * 1000:.1f} ms, traces = {result['seismogram_V'].shape[1]}")
    print(f"Min offset = {cfg.receiver_min_offset_m:.1f} m, trace spacing = {cfg.receiver_spacing_m:.1f} m")


if __name__ == "__main__":
    main()
