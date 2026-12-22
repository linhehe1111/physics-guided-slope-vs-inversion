import argparse
import copy
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction
from pathlib import Path

import numpy as np


import elastic_fd_solver as sim
import fd_core as base


DEFAULT_OFFSETS_M = (0.0, 64.78534, 90.91769, 114.66693, 142.19681, 174.38199, 191.34532)
DEFAULT_SOURCE_X_M = 30.0
SANJIACUN_FREQUENCIES_HZ = "4,6,8,10,12,15"
def _natural_sort_key(path):
    name = Path(path).stem
    parts = []
    token = ""
    token_is_digit = None
    for ch in name:
        ch_is_digit = ch.isdigit()
        if token_is_digit is None or ch_is_digit == token_is_digit:
            token += ch
        else:
            parts.append(int(token) if token_is_digit else token.lower())
            token = ch
        token_is_digit = ch_is_digit
    if token:
        parts.append(int(token) if token_is_digit else token.lower())
    return parts


def _parse_float_list(text):
    if text is None or str(text).strip() == "":
        return np.asarray(DEFAULT_OFFSETS_M, dtype=np.float64)
    return np.asarray([float(x.strip()) for x in str(text).split(",") if x.strip()], dtype=np.float64)


def _parse_frequency_list(text):
    if text is None or str(text).strip() == "":
        return []
    return [float(x.strip()) for x in str(text).split(",") if x.strip()]


def _frequency_suffix(freq_hz):
    text = f"{float(freq_hz):g}".replace(".", "p")
    return f"f{text}hz"


def _run_specs(args):
    if str(args.source_wavelet).strip().lower() != "ricker":
        return [("", args)]

    freqs = _parse_frequency_list(args.source_frequencies_hz)
    if not freqs:
        freqs = [float(args.source_frequency_hz)]
    specs = []
    for freq in freqs:
        run_args = copy.copy(args)
        run_args.source_frequency_hz = float(freq)
        specs.append((_frequency_suffix(freq), run_args))
    return specs


def _load_model_geometry(model_path):
    try:
        import scipy.io as sio
    except Exception as exc:
        raise RuntimeError(f"scipy.io is required to inspect MAT models: {exc}") from exc

    data = sio.loadmat(model_path)
    if "nx" in data and "nz" in data:
        nx = int(np.asarray(data["nx"]).reshape(-1)[0])
        nz = int(np.asarray(data["nz"]).reshape(-1)[0])
    elif "vs_model" in data:
        arr = np.asarray(data["vs_model"])
        nz, nx = int(arr.shape[0]), int(arr.shape[1])
    elif "vmodel" in data:
        arr = np.asarray(data["vmodel"])
        nz, nx = int(arr.shape[0]), int(arr.shape[1])
    else:
        raise RuntimeError(f"Cannot infer geometry from {model_path}")

    dx = float(np.asarray(data.get("dx", [[1.0]])).reshape(-1)[0])
    dz = float(np.asarray(data.get("dz", [[1.0]])).reshape(-1)[0])
    return nx, nz, dx, dz


def _configure_fd(model_path, args):
    cfg = sim.MultiSourceConfig()
    nx, nz, dx, dz = _load_model_geometry(model_path)
    cfg.model_mat_path = str(Path(model_path).resolve())
    cfg.n = int(nx)
    cfg.nx = int(nx)
    cfg.nz = int(nz)
    cfg.dx = float(dx)
    cfg.dz = float(dz)
    cfg.total_time_s = float(args.total_time_s)
    cfg.dt = float(args.dt)
    cfg.pml_layer_cells = int(args.pml_layer_cells)
    cfg.pml_reflect = float(args.pml_reflect)
    cfg.record_v_only = not bool(args.save_snapshots)
    cfg.export_sac = False
    cfg.source_injection_optimized = bool(args.optimized_source_injection) or str(args.source_wavelet).strip().lower() == "bandlimited"
    cfg.attenuation_enabled = bool(args.attenuation_enabled)
    cfg.attenuation_mechanisms = int(args.attenuation_mechanisms)
    cfg.attenuation_fmin_hz = float(args.attenuation_fmin_hz)
    cfg.attenuation_reference_frequency_hz = float(args.attenuation_reference_frequency_hz)
    cfg.attenuation_fmax_hz = float(args.attenuation_fmax_hz)
    cfg.attenuation_q_min = float(args.attenuation_q_min)
    return cfg


def _print_dry_run_plan(model_path, args):
    """Validate model/geometry/material setup and report the planned calculation."""
    model_path = Path(model_path).resolve()
    if not model_path.exists():
        raise FileNotFoundError(model_path)
    cfg = _configure_fd(model_path, args)
    offsets_m = _parse_float_list(args.receiver_offsets_m)
    _, _, rec_ix, rec_z, surface_z = _receiver_and_source_geometry(
        cfg,
        source_x_m=float(args.source_x_m),
        offsets_m=offsets_m,
        receiver_depth_m=float(args.receiver_depth_below_surface_m),
        source_depth_m=float(args.source_depth_below_surface_m),
    )
    source_ix, source_iz = _build_source_station_indices(
        cfg,
        rec_ix,
        surface_z,
        float(args.source_depth_below_surface_m),
        args.source_mode,
    )
    nx, nz, _, _, _, _, _ = base._expanded_grid_shape(cfg)
    vp, density, lame1, lame2 = base._setup_material_numpy(
        cfg, nx, nz, int(cfg.pml_layer_cells)
    )
    vs = np.sqrt(np.maximum(lame2 / np.maximum(density, 1e-12), 0.0))
    physical_vp = vp[int(cfg.pml_layer_cells):int(cfg.pml_layer_cells) + nx, :nz]
    physical_vs = vs[int(cfg.pml_layer_cells):int(cfg.pml_layer_cells) + nx, :nz]
    solid_vp = physical_vp[physical_vp > 0.0]
    solid_vs = physical_vs[physical_vs > 0.0]
    frequencies = _parse_frequency_list(args.source_frequencies_hz)
    maximum_frequency = max(frequencies) if frequencies else float(args.source_frequency_hz)
    courant = float(np.max(solid_vp)) * float(cfg.dt) / min(float(cfg.dx), float(cfg.dz))
    cells_per_minimum_wavelength = (
        float(np.min(solid_vs)) / maximum_frequency / max(float(cfg.dx), float(cfg.dz))
    )
    print("Forward-model dry run")
    print(f"  model={model_path}")
    print(f"  physical_grid=(nx={nx}, nz={nz}), dx={cfg.dx}, dz={cfg.dz}")
    print(f"  Vs_positive_range_mps={solid_vs.min():.3f}-{solid_vs.max():.3f}")
    print(f"  Vp_positive_range_mps={solid_vp.min():.3f}-{solid_vp.max():.3f}")
    print(f"  density_positive_range_kgm3={density[density > 1.0].min():.3f}-{density.max():.3f}")
    print(f"  sources={len(source_ix)}, receivers={len(rec_ix)}, frequencies_hz={frequencies}")
    print(f"  source_ix={source_ix.tolist()}, source_iz={source_iz.tolist()}")
    print(f"  receiver_ix={rec_ix.tolist()}, receiver_iz={rec_z.tolist()}")
    print(f"  dt={cfg.dt}, output_dt={args.output_dt}, total_time_s={cfg.total_time_s}")
    print(f"  Courant_vp_dt_over_dx={courant:.4f}")
    print(f"  cells_per_minimum_S_wavelength_at_{maximum_frequency:g}Hz={cells_per_minimum_wavelength:.2f}")
    print(f"  attenuation_enabled={cfg.attenuation_enabled}")
    if cfg.attenuation_enabled:
        print(
            "  attenuation="
            f"GSLS({cfg.attenuation_mechanisms} mechanisms, "
            f"{cfg.attenuation_fmin_hz}-{cfg.attenuation_fmax_hz} Hz, "
            f"reference={cfg.attenuation_reference_frequency_hz} Hz)"
        )
    print(f"  output_dir={Path(args.output_dir).resolve()}")


def _receiver_and_source_geometry(cfg, source_x_m, offsets_m, receiver_depth_m, source_depth_m):
    n_phys_x, n_phys_z = base._physical_shape(cfg)
    source_ix = int(round(float(source_x_m) / float(cfg.dx)))
    rec_ix = np.rint((float(source_x_m) + offsets_m) / float(cfg.dx)).astype(np.int64)
    if source_ix < 0 or source_ix >= n_phys_x:
        raise ValueError(f"source_x_m={source_x_m} maps outside model nx={n_phys_x}")
    if np.any(rec_ix < 0) or np.any(rec_ix >= n_phys_x):
        raise ValueError(
            "Receiver line maps outside the model. "
            f"indices={rec_ix.tolist()}, valid=[0,{n_phys_x - 1}]"
        )

    surface_z = np.asarray(sim._load_receiver_surface_z(cfg, n_phys_x), dtype=np.float64).reshape(-1)
    rec_z = np.rint((surface_z[rec_ix] + float(receiver_depth_m)) / float(cfg.dz)).astype(np.int64)
    source_iz = int(round((float(surface_z[source_ix]) + float(source_depth_m)) / float(cfg.dz)))

    if np.any(rec_z < 0) or np.any(rec_z >= n_phys_z):
        raise ValueError(f"Receiver depths are outside nz={n_phys_z}: {rec_z.tolist()}")
    if source_iz < 0 or source_iz >= n_phys_z:
        raise ValueError(f"Source depth index is outside nz={n_phys_z}: {source_iz}")

    sim._validate_receiver_velocity_nonzero(cfg, rec_ix, rec_z)
    sim._validate_receiver_velocity_nonzero(cfg, np.asarray([source_ix], dtype=np.int64), np.asarray([source_iz], dtype=np.int64))

    return source_ix, source_iz, rec_ix, rec_z, surface_z


def _bandlimited_frequencies(args):
    low = float(args.source_band_low_hz)
    high = float(args.source_band_high_hz)
    step = float(args.source_band_step_hz)
    if low <= 0.0 or high <= 0.0 or high < low:
        raise ValueError("source band limits must satisfy 0 < low <= high.")
    if step <= 0.0:
        raise ValueError("source_band_step_hz must be positive.")
    return np.arange(low, high + 0.5 * step, step, dtype=np.float64)


def _bandlimited_component_frequencies(args):
    """Return an explicit Ricker bank when requested, else the regular band grid."""
    explicit = _parse_frequency_list(getattr(args, "source_component_frequencies_hz", ""))
    if explicit:
        frequencies = np.asarray(explicit, dtype=np.float64)
        if np.any(frequencies <= 0.0):
            raise ValueError("source component frequencies must be positive")
        return frequencies
    return _bandlimited_frequencies(args)


def _build_vertical_source(source_ix, source_iz, args, source_depth_m):
    wavelet = str(args.source_wavelet).strip().lower()
    if wavelet == "ricker":
        freq = np.asarray([float(args.source_frequency_hz)], dtype=np.float64)
        amp = np.asarray([float(args.source_amplitude)], dtype=np.float64)
        wavelet_name = "ricker"
    elif wavelet == "bandlimited":
        freq = _bandlimited_component_frequencies(args)
        # Equalize each Ricker component so the combined source is not dominated
        # only by the low-frequency, broader pulses.
        amp = np.full(freq.size, float(args.source_amplitude) / max(float(freq.size), 1.0), dtype=np.float64)
        wavelet_name = "bandlimited_ricker_bank"
    else:
        raise ValueError("source_wavelet must be 'ricker' or 'bandlimited'.")

    ncomp = int(freq.size)
    return {
        "ix": np.full(ncomp, int(source_ix), dtype=np.int64),
        "iz": np.full(ncomp, int(source_iz), dtype=np.int64),
        "t0": np.full(ncomp, float(args.source_t0_s), dtype=np.float64),
        "amp": amp,
        "freq": freq,
        "force_angle_rad": np.full(ncomp, 0.5 * np.pi, dtype=np.float64),
        "force_x": np.zeros(ncomp, dtype=np.float64),
        "force_z": np.ones(ncomp, dtype=np.float64),
        "depth_below_surface_m": np.full(ncomp, float(source_depth_m), dtype=np.float64),
        "source_distribution_mode": f"deterministic_vertical_{wavelet_name}",
    }


def _build_source_station_indices(cfg, rec_ix, surface_z, source_depth_m, source_mode):
    mode = str(source_mode).strip().lower()
    if mode == "first":
        source_ix = np.asarray([rec_ix[0]], dtype=np.int64)
    elif mode == "all":
        source_ix = np.asarray(rec_ix, dtype=np.int64).copy()
    else:
        raise ValueError("source_mode must be 'first' or 'all'.")

    _, n_phys_z = base._physical_shape(cfg)
    source_iz = np.rint((surface_z[source_ix] + float(source_depth_m)) / float(cfg.dz)).astype(np.int64)
    if np.any(source_iz < 0) or np.any(source_iz >= n_phys_z):
        raise ValueError(f"Source depth indices are outside nz={n_phys_z}: {source_iz.tolist()}")
    sim._validate_receiver_velocity_nonzero(cfg, source_ix, source_iz)
    return source_ix, source_iz


def _resample_records(records_nt_nr, dt, target_dt):
    target_dt = float(target_dt)
    if target_dt <= 0.0:
        return records_nt_nr, np.arange(records_nt_nr.shape[0], dtype=np.float64) * float(dt), float(dt)
    if abs(target_dt - float(dt)) < 1e-12:
        return records_nt_nr, np.arange(records_nt_nr.shape[0], dtype=np.float64) * float(dt), float(dt)
    try:
        from scipy.signal import resample_poly
    except Exception as exc:
        raise RuntimeError(f"scipy.signal is required for resampling to dt={target_dt}: {exc}") from exc

    ratio = Fraction(float(dt) / target_dt).limit_denominator(100000)
    out = resample_poly(records_nt_nr, ratio.numerator, ratio.denominator, axis=0)
    time_s = np.arange(out.shape[0], dtype=np.float64) * target_dt
    return out.astype(np.float32, copy=False), time_s, target_dt


def _plot_record_section(records_nt_nr, time_s, receiver_distance_m, out_png):
    from PIL import Image, ImageDraw

    data = np.asarray(records_nt_nr, dtype=np.float64)
    scale = np.max(np.abs(data), axis=0)
    scale[scale == 0.0] = 1.0
    display = np.clip(data / scale[None, :], -1.0, 1.0)

    neg = display < 0.0
    rgb = np.empty(display.shape + (3,), dtype=np.uint8)
    rgb[..., 0] = np.where(neg, 255.0 * (1.0 + display), 255.0)
    rgb[..., 1] = np.where(neg, 255.0 * (1.0 + display), 255.0 * (1.0 - display))
    rgb[..., 2] = np.where(neg, 255.0, 255.0 * (1.0 - display))

    heat = Image.fromarray(rgb, mode="RGB")
    plot_w, plot_h = 900, 560
    resample = getattr(Image, "Resampling", Image).BILINEAR
    heat = heat.resize((plot_w, plot_h), resample=resample)

    margin_l, margin_t, margin_r, margin_b = 78, 42, 28, 58
    canvas = Image.new("RGB", (plot_w + margin_l + margin_r, plot_h + margin_t + margin_b), "white")
    canvas.paste(heat, (margin_l, margin_t))
    draw = ImageDraw.Draw(canvas)
    x0, y0 = margin_l, margin_t
    x1, y1 = margin_l + plot_w, margin_t + plot_h
    draw.rectangle([x0, y0, x1, y1], outline="black", width=1)
    draw.text((x0, 12), "Active-source vertical records", fill="black")
    draw.text((x0 + plot_w // 2 - 85, y1 + 34), "Offset from active source (m)", fill="black")
    draw.text((8, y0 + plot_h // 2), "Time (s)", fill="black")

    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        x = x0 + int(round(plot_w * frac))
        offset = float(receiver_distance_m[0] + frac * (receiver_distance_m[-1] - receiver_distance_m[0]))
        draw.line([x, y1, x, y1 + 5], fill="black")
        draw.text((x - 18, y1 + 10), f"{offset:.0f}", fill="black")
        y = y0 + int(round(plot_h * frac))
        t = float(time_s[0] + frac * (time_s[-1] - time_s[0]))
        draw.line([x0 - 5, y, x0, y], fill="black")
        draw.text((18, y - 6), f"{t:.2f}", fill="black")

    canvas.save(out_png)


def run_one_model(model_path, output_dir, args):
    model_path = Path(model_path).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    offsets_m = _parse_float_list(args.receiver_offsets_m)
    cfg = _configure_fd(model_path, args)
    first_source_ix, first_source_iz, rec_ix, rec_z, surface_z = _receiver_and_source_geometry(
        cfg=cfg,
        source_x_m=float(args.source_x_m),
        offsets_m=offsets_m,
        receiver_depth_m=float(args.receiver_depth_below_surface_m),
        source_depth_m=float(args.source_depth_below_surface_m),
    )
    source_ix_arr, source_iz_arr = _build_source_station_indices(
        cfg=cfg,
        rec_ix=rec_ix,
        surface_z=surface_z,
        source_depth_m=float(args.source_depth_below_surface_m),
        source_mode=args.source_mode,
    )

    receiver_x_m = rec_ix.astype(np.float64) * float(cfg.dx)
    receiver_z_m = rec_z.astype(np.float64) * float(cfg.dz)
    source_x_m = source_ix_arr.astype(np.float64) * float(cfg.dx)
    source_z_m = source_iz_arr.astype(np.float64) * float(cfg.dz)
    source_receiver_offset_m = receiver_x_m[None, :] - source_x_m[:, None]

    active_records = []
    raw_active_records = []
    raw_time_s = None
    resampled_time_s = None
    resampled_dt = None
    plot_saved = False

    for isrc, (source_ix, source_iz) in enumerate(zip(source_ix_arr, source_iz_arr), start=1):
        src = _build_vertical_source(
            source_ix=int(source_ix),
            source_iz=int(source_iz),
            args=args,
            source_depth_m=float(args.source_depth_below_surface_m),
        )
        result = sim.simulate_multi_source(
            cfg=cfg,
            rec_ix=rec_ix,
            rec_z=rec_z,
            src=src,
            backend=args.backend,
            device=args.device,
            dtype=args.dtype,
        )
        raw_records = np.asarray(result["seismogram_V"], dtype=np.float32)
        if raw_time_s is None:
            raw_time_s = np.arange(raw_records.shape[0], dtype=np.float64) * float(cfg.dt)
        resampled_records, this_time_s, this_dt = _resample_records(
            raw_records,
            dt=float(cfg.dt),
            target_dt=float(args.output_dt),
        )
        if resampled_time_s is None:
            resampled_time_s = this_time_s
            resampled_dt = this_dt
        elif resampled_records.shape[0] != resampled_time_s.size:
            raise RuntimeError(
                f"Source {isrc} resampled length {resampled_records.shape[0]} differs from "
                f"first source length {resampled_time_s.size}."
            )

        active_records.append(resampled_records.T.astype(np.float32))
        raw_active_records.append(raw_records.T.astype(np.float32))

        plot_name = "active_source_redblue.png" if isrc == 1 else f"active_source_source{isrc:02d}_redblue.png"
        plot_path = output_dir / plot_name
        try:
            _plot_record_section(
                records_nt_nr=resampled_records,
                time_s=resampled_time_s,
                receiver_distance_m=source_receiver_offset_m[isrc - 1],
                out_png=plot_path,
            )
            plot_saved = True
        except Exception as exc:
            print(f"Warning: failed to save plot for source {isrc} ({exc}). NPZ output is still valid.")

    active_records = np.stack(active_records, axis=0).astype(np.float32)
    raw_active_records = np.stack(raw_active_records, axis=0).astype(np.float32)

    npz_path = output_dir / "active_source_records.npz"
    np.savez_compressed(
        npz_path,
        active_records=active_records,
        records_v=active_records[0].T.astype(np.float32),
        records_v_all_sources=active_records,
        time_s=resampled_time_s.astype(np.float32),
        dt=np.asarray(resampled_dt, dtype=np.float64),
        raw_active_records=raw_active_records,
        raw_records_v=raw_active_records[0].T.astype(np.float32),
        raw_time_s=raw_time_s.astype(np.float32),
        raw_dt=np.asarray(float(cfg.dt), dtype=np.float64),
        receiver_offset_m=offsets_m.astype(np.float32),
        source_receiver_offset_m=source_receiver_offset_m.astype(np.float32),
        receiver_x_m=receiver_x_m.astype(np.float32),
        receiver_z_m=receiver_z_m.astype(np.float32),
        receiver_ix=rec_ix.astype(np.int32),
        receiver_iz=rec_z.astype(np.int32),
        receiver_surface_z_m=surface_z[rec_ix].astype(np.float32),
        source_x_m=source_x_m.astype(np.float32),
        source_z_m=source_z_m.astype(np.float32),
        source_ix=source_ix_arr.astype(np.int32),
        source_iz=source_iz_arr.astype(np.int32),
        first_source_ix=np.asarray(first_source_ix, dtype=np.int32),
        first_source_iz=np.asarray(first_source_iz, dtype=np.int32),
        source_mode=str(args.source_mode),
        source_wavelet=str(args.source_wavelet),
        source_band_low_hz=np.asarray(float(args.source_band_low_hz), dtype=np.float32),
        source_band_high_hz=np.asarray(float(args.source_band_high_hz), dtype=np.float32),
        source_band_step_hz=np.asarray(float(args.source_band_step_hz), dtype=np.float32),
        source_component_frequencies_hz=_bandlimited_component_frequencies(args).astype(np.float32)
        if str(args.source_wavelet).strip().lower() == "bandlimited"
        else np.asarray([float(args.source_frequency_hz)], dtype=np.float32),
        source_frequency_hz=np.asarray(float(args.source_frequency_hz), dtype=np.float32),
        source_t0_s=np.asarray(float(args.source_t0_s), dtype=np.float32),
        source_amplitude=np.asarray(float(args.source_amplitude), dtype=np.float32),
        nx=np.asarray(cfg.nx, dtype=np.int32),
        nz=np.asarray(cfg.nz, dtype=np.int32),
        dx=np.asarray(cfg.dx, dtype=np.float64),
        dz=np.asarray(cfg.dz, dtype=np.float64),
        pml_layer_cells=np.asarray(cfg.pml_layer_cells, dtype=np.int32),
        pml_reflect=np.asarray(cfg.pml_reflect, dtype=np.float64),
        spatial_difference_order=np.asarray(4, dtype=np.int32),
        time_accuracy_order=np.asarray(2, dtype=np.int32),
        vp_vs_ratio=np.asarray(base.VP_VS_RATIO_FROM_VS_MODEL, dtype=np.float64),
        attenuation_enabled=np.asarray(cfg.attenuation_enabled),
        model_path=str(model_path),
        model_name=model_path.stem,
    )

    meta_path = output_dir / "active_source_geometry.txt"
    with open(meta_path, "w", encoding="utf-8") as f:
        f.write(f"model_path={model_path}\n")
        f.write(f"source_mode={args.source_mode}\n")
        f.write("source_ix=" + ",".join(str(int(x)) for x in source_ix_arr) + "\n")
        f.write("source_iz=" + ",".join(str(int(z)) for z in source_iz_arr) + "\n")
        f.write("source_x_m=" + ",".join(f"{x:.3f}" for x in source_x_m) + "\n")
        f.write("source_z_m=" + ",".join(f"{z:.3f}" for z in source_z_m) + "\n")
        f.write("receiver_ix=" + ",".join(str(int(x)) for x in rec_ix) + "\n")
        f.write("receiver_iz=" + ",".join(str(int(z)) for z in rec_z) + "\n")
        f.write("receiver_x_m=" + ",".join(f"{x:.3f}" for x in receiver_x_m) + "\n")
        f.write("receiver_z_m=" + ",".join(f"{z:.3f}" for z in receiver_z_m) + "\n")
        f.write("receiver_offset_m=" + ",".join(f"{x:.3f}" for x in offsets_m) + "\n")
        f.write("source_receiver_offset_m_rows=" + str(source_receiver_offset_m.shape) + "\n")
        for i, row in enumerate(source_receiver_offset_m, start=1):
            f.write(f"source{i:02d}_receiver_offset_m=" + ",".join(f"{x:.3f}" for x in row) + "\n")
        f.write(f"raw_dt={cfg.dt}, output_dt={resampled_dt}, total_time_s={cfg.total_time_s}\n")
        f.write(f"source_wavelet={args.source_wavelet}\n")
        f.write(
            f"source_frequency_hz={args.source_frequency_hz}, "
            f"source_band_hz={args.source_band_low_hz}-{args.source_band_high_hz}, "
            f"source_band_step_hz={args.source_band_step_hz}, source_t0_s={args.source_t0_s}\n"
        )
        f.write(f"attenuation_enabled={cfg.attenuation_enabled}\n")
        f.write(
            f"attenuation_mechanisms={cfg.attenuation_mechanisms}, "
            f"attenuation_band_hz={cfg.attenuation_fmin_hz}-{cfg.attenuation_fmax_hz}, "
            f"attenuation_reference_frequency_hz={cfg.attenuation_reference_frequency_hz}, "
            f"attenuation_q_min={cfg.attenuation_q_min}\n"
        )
        f.write(f"active_records_shape={active_records.shape}\n")

    print(f"Saved NPZ: {npz_path}")
    if plot_saved:
        print(f"Saved plot(s): {output_dir}")
    print(f"Saved geometry: {meta_path}")
    return npz_path


def _run_one_model_job(job):
    model_path, output_dir, args = job
    return run_one_model(Path(model_path), Path(output_dir), args)


def _run_frequency_jobs(model_path, output_root, specs, args):
    jobs = []
    for suffix, run_args in specs:
        out_dir = output_root / model_path.stem / suffix if suffix else output_root / model_path.stem
        jobs.append((str(model_path), str(out_dir), run_args))

    workers = int(getattr(args, "frequency_workers", 1))
    if workers <= 1 or len(jobs) <= 1:
        for job in jobs:
            _run_one_model_job(job)
        return

    workers = min(workers, len(jobs))
    print(f"Running {len(jobs)} frequency job(s) for {model_path.stem} with frequency_workers={workers}")
    with ProcessPoolExecutor(max_workers=workers) as executor:
        future_to_job = {executor.submit(_run_one_model_job, job): job for job in jobs}
        for future in as_completed(future_to_job):
            job = future_to_job[future]
            try:
                future.result()
            except Exception as exc:
                raise RuntimeError(f"Frequency job failed: model={job[0]}, output={job[1]}") from exc


def main():
    parser = argparse.ArgumentParser(
        description="Run deterministic vertical-source modeling with the 2D elastic finite-difference solver."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print the resolved model, geometry, material assumptions, and stability indicators without simulating.",
    )
    model_group = parser.add_mutually_exclusive_group(required=True)
    model_group.add_argument("--model", type=str, help="Single MAT velocity model.")
    model_group.add_argument(
        "--model-dir",
        type=str,
        help="Directory searched recursively for MAT velocity models.",
    )
    parser.add_argument("--model-limit", type=int, default=0, help="Limit model-dir runs; 0 means all models.")
    parser.add_argument("--output-dir", type=str, required=True, help="Output directory.")
    parser.add_argument("--source-x-m", type=float, default=DEFAULT_SOURCE_X_M, help="Active source x position in meters.")
    parser.add_argument(
        "--source-mode",
        type=str,
        default="all",
        choices=["first", "all"],
        help="'all' makes every receiver station act as an active source in turn; 'first' keeps the old single-source mode.",
    )
    parser.add_argument("--source-depth-below-surface-m", type=float, default=1.0, help="Source depth below free surface.")
    parser.add_argument("--receiver-depth-below-surface-m", type=float, default=1.0, help="Receiver depth below free surface.")
    parser.add_argument(
        "--receiver-offsets-m",
        type=str,
        default=",".join(str(x) for x in DEFAULT_OFFSETS_M),
        help="Comma-separated receiver offsets from source, in meters.",
    )
    parser.add_argument(
        "--source-wavelet",
        type=str,
        default="ricker",
        choices=["bandlimited", "ricker"],
        help="Use one broadband band-limited pulse or a single-frequency Ricker pulse.",
    )
    parser.add_argument("--source-frequency-hz", type=float, default=8.0, help="Ricker source frequency used when --source-wavelet ricker.")
    parser.add_argument(
        "--source-frequencies-hz",
        type=str,
        default="4,6,8,10,12,15",
        help="Comma-separated Ricker frequencies to run as separate augmented samples. Empty string uses --source-frequency-hz only.",
    )
    parser.add_argument("--source-band-low-hz", type=float, default=1.0, help="Low frequency for the broadband source.")
    parser.add_argument("--source-band-high-hz", type=float, default=20.0, help="High frequency for the broadband source.")
    parser.add_argument("--source-band-step-hz", type=float, default=1.0, help="Frequency spacing for broadband Ricker-bank components.")
    parser.add_argument(
        "--source-component-frequencies-hz",
        type=str,
        default="",
        help="Optional comma-separated Ricker components for one bandlimited run; overrides the regular band grid.",
    )
    parser.add_argument("--source-t0-s", type=float, default=1.0, help="Source center time.")
    parser.add_argument("--source-amplitude", type=float, default=1.0, help="Source amplitude.")
    parser.add_argument("--total-time-s", type=float, default=4.0, help="Modeled record length.")
    parser.add_argument("--dt", type=float, default=1.5e-4, help="FD time step.")
    parser.add_argument("--output-dt", type=float, default=0.001, help="Output interval; 0.001 s gives 1000-Hz records.")
    parser.add_argument("--backend", type=str, default="torch", choices=["torch", "numpy"])
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--dtype", type=str, default="float32", choices=["float32", "float64"])
    parser.add_argument(
        "--frequency-workers",
        type=int,
        default=1,
        help="Number of Ricker frequencies to run concurrently per model. Keep 1 on a single GPU unless tested.",
    )
    parser.add_argument("--pml-layer-cells", type=int, default=20)
    parser.add_argument("--pml-reflect", type=float, default=1e-4)
    parser.add_argument(
        "--attenuation-enabled",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable the optional GSLS viscoelastic attenuation model; disabled for the primary lossless run.",
    )
    parser.add_argument("--attenuation-mechanisms", type=int, default=3)
    parser.add_argument("--attenuation-fmin-hz", type=float, default=1.0)
    parser.add_argument("--attenuation-reference-frequency-hz", type=float, default=10.0)
    parser.add_argument("--attenuation-fmax-hz", type=float, default=20.0)
    parser.add_argument("--attenuation-q-min", type=float, default=2.0)
    parser.add_argument("--save-snapshots", action="store_true", help="Also retain wavefield snapshots in solver memory.")
    parser.add_argument("--optimized-source-injection", action="store_true")
    args = parser.parse_args()

    if args.attenuation_mechanisms < 1:
        parser.error("--attenuation-mechanisms must be at least 1")
    if min(args.attenuation_fmin_hz, args.attenuation_reference_frequency_hz, args.attenuation_fmax_hz) <= 0.0:
        parser.error("attenuation frequencies must be positive")
    if args.attenuation_fmin_hz > args.attenuation_fmax_hz:
        parser.error("--attenuation-fmin-hz cannot exceed --attenuation-fmax-hz")
    if args.output_dt > 0.002:
        print(
            f"Warning: output_dt={args.output_dt:g} s is coarser than 500 Hz. "
            "Use --output-dt 0.001 for the 1000-Hz field-feature comparison."
        )
    if args.device == "cuda" and args.frequency_workers > 1:
        print(
            "Warning: multiple frequency workers share one CUDA device and may exhaust GPU memory. "
            "Use --frequency-workers 1 unless multi-process GPU memory use has been tested."
        )

    output_root = Path(args.output_dir)
    specs = _run_specs(args)
    if args.dry_run:
        if args.model_dir:
            model_paths = sorted(Path(args.model_dir).rglob("*.mat"), key=_natural_sort_key)
            if args.model_limit and args.model_limit > 0:
                model_paths = model_paths[: int(args.model_limit)]
            if not model_paths:
                raise RuntimeError(f"No .mat files found in {args.model_dir}")
            for model_path in model_paths:
                _print_dry_run_plan(model_path, args)
        else:
            _print_dry_run_plan(Path(args.model), args)
        return
    if args.model_dir:
        model_dir = Path(args.model_dir)
        model_paths = sorted(model_dir.rglob("*.mat"), key=_natural_sort_key)
        if args.model_limit and args.model_limit > 0:
            model_paths = model_paths[: int(args.model_limit)]
        if not model_paths:
            raise RuntimeError(f"No .mat files found in {model_dir}")
        for model_path in model_paths:
            _run_frequency_jobs(model_path, output_root, specs, args)
    else:
        model_path = Path(args.model)
        if len(specs) > 1:
            _run_frequency_jobs(model_path, output_root, specs, args)
        else:
            suffix, run_args = specs[0]
            out_dir = output_root / model_path.stem / suffix if suffix else output_root
            run_one_model(model_path, out_dir, run_args)


if __name__ == "__main__":
    main()
