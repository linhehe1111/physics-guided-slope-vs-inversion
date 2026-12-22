import argparse
import csv
import os
import re
import struct
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from obspy import read as obspy_read
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, detrend, resample_poly, sosfiltfilt
from scipy.signal.windows import tukey


def _next_pow2(n: int) -> int:
    return 1 if n <= 1 else 1 << (int(n - 1).bit_length())


def parse_args():
    parser = argparse.ArgumentParser(
        description="Seismic interferometry virtual-source reconstruction for SAC traces."
    )
    parser.add_argument("--sac_dir", type=str, required=True, help="Directory containing the seven input SAC files")
    parser.add_argument("--pattern", type=str, default="*.sac", help="Glob pattern for input SAC files")
    parser.add_argument("--expected_station_count", type=int, default=7)
    parser.add_argument("--expected_sampling_rate_hz", type=float, default=1000.0)
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Output folder",
    )

    parser.add_argument("--decimate", type=int, default=1, help="Integer decimation factor. 1 means no downsampling")
    parser.add_argument("--bandpass_low", type=float, default=1.0, help="Bandpass low cutoff (Hz), <=0 disables")
    parser.add_argument("--bandpass_high", type=float, default=20.0, help="Bandpass high cutoff (Hz), <=0 disables")
    parser.add_argument("--bandpass_order", type=int, default=4, help="Butterworth bandpass order")

    parser.add_argument("--window_s", type=float, default=60.0, help="Window length in seconds")
    parser.add_argument("--overlap", type=float, default=0, help="Window overlap ratio in [0,1)")
    parser.add_argument("--max_lag_s", type=float, default=3, help="Max lag (s) kept in SI result")
    parser.add_argument(
        "--pre_time_norm",
        type=str,
        default="running_abs",
        choices=["none", "running_abs"],
        help="Passive-source time-domain normalization before correlation.",
    )
    parser.add_argument(
        "--pre_time_norm_win_s",
        type=float,
        default=10.0,
        help="Window length for running-absolute time normalization.",
    )
    parser.add_argument(
        "--pre_whiten",
        type=str,
        default="phase_only",
        choices=["none", "phase_only"],
        help="Spectral whitening mode before correlation.",
    )
    parser.add_argument(
        "--pre_whiten_low",
        type=float,
        default=None,
        help="Low cutoff for whitening. Default follows --bandpass_low.",
    )
    parser.add_argument(
        "--pre_whiten_high",
        type=float,
        default=None,
        help="High cutoff for whitening. Default follows --bandpass_high.",
    )
    parser.add_argument(
        "--pre_whiten_smooth_hz",
        type=float,
        default=0.0,
        help="Frequency smoothing width used by phase-only whitening.",
    )
    parser.add_argument(
        "--pre_whiten_taper_hz",
        type=float,
        default=0.5,
        help="Cosine taper width at whitening band edges.",
    )
    parser.add_argument(
        "--taper_alpha",
        type=float,
        default=0.0,
        help="Tukey taper alpha applied to each correlation window.",
    )
    parser.add_argument(
        "--window_rms_reject_factor",
        type=float,
        default=6.0,
        help="Reject windows whose pre-normalization RMS exceeds median RMS times this factor. <=0 disables.",
    )
    parser.add_argument(
        "--zero_lag_mute_s",
        type=float,
        default=0.0,
        help="Half-width around zero lag muted after stacking. <=0 disables.",
    )
    parser.add_argument(
        "--zero_lag_mute_taper_s",
        type=float,
        default=0.05,
        help="Cosine recovery taper outside the zero-lag mute window.",
    )

    parser.add_argument(
        "--max_duration_s",
        type=float,
        default=None,
        help="Optional truncate duration (s) for quick tests. Default uses full trace",
    )
    parser.add_argument("--max_receivers", type=int, default=7, help="Optional limit on receiver count")
    parser.add_argument("--receiver_start", type=int, default=0, help="Start index for receiver subset")

    parser.add_argument(
        "--virtual_source_mode",
        type=str,
        default="all",
        choices=["middle", "all", "name", "index"],
        help="Virtual source selection mode. Default uses receiver index from --virtual_source_index.",
    )
    parser.add_argument(
        "--virtual_source_name",
        type=str,
        default=None,
        help="Used when virtual_source_mode=name, e.g. R151.BHZ",
    )
    parser.add_argument(
        "--virtual_source_index",
        type=int,
        default=1,
        help="1-based receiver index used when virtual_source_mode=index",
    )

    parser.add_argument(
        "--distance_mode",
        type=str,
        default="geometry",
        choices=["auto", "uniform", "sac", "geometry"],
        help="auto=geometry>sac>uniform; geometry=use RTK CSV; sac=use SAC dist(km); uniform=fixed spacing",
    )
    parser.add_argument("--distance_start_m", type=float, default=0.0, help="First receiver distance in meters")
    parser.add_argument("--distance_step_m", type=float, default=25.0, help="Receiver spacing in meters")
    parser.add_argument(
        "--geometry_csv",
        type=str,
        required=True,
        help="RTK coordinate CSV for station IDs 15 through 21",
    )
    parser.add_argument("--geometry_id_start", type=int, default=15, help="First station id in RTK CSV")
    parser.add_argument(
        "--geometry_id_end",
        type=int,
        default=None,
        help="Last station id in RTK CSV. None means start+receiver_count-1",
    )
    parser.add_argument(
        "--geometry_distance_dim",
        type=str,
        default="3d",
        choices=["2d", "3d"],
        help="Distance integration dimension for RTK geometry",
    )
    parser.add_argument(
        "--static_correction",
        type=str,
        default="none",
        choices=["auto", "none", "apply"],
        help="Elevation static correction mode. auto applies only when RTK elevations are available",
    )
    parser.add_argument(
        "--static_velocity_mps",
        type=float,
        default=500.0,
        help="Reference near-surface velocity (m/s) for elevation static correction",
    )
    parser.add_argument(
        "--static_ref_mode",
        type=str,
        default="mean",
        choices=["mean", "min", "max"],
        help="Reference elevation mode for static correction",
    )
    parser.add_argument(
        "--input_mode",
        type=str,
        default="none",
        choices=["auto", "obspy", "sac_robust"],
        help="How to read input traces. auto tries obspy first, then robust SAC fallback.",
    )
    parser.add_argument(
        "--byteorder",
        type=str,
        default="auto",
        choices=["auto", "little", "big"],
        help="Byte order used by robust SAC reader.",
    )
    parser.add_argument(
        "--bad_file_policy",
        type=str,
        default="error",
        choices=["error", "skip"],
        help="How to handle unreadable files.",
    )
    parser.add_argument("--save_preview", action="store_true", help="Save quick preview image")
    return parser.parse_args()


def _trace_sort_key(path: Path):
    nums = re.findall(r"\d+", path.stem)
    if nums:
        return (0, tuple(int(x) for x in nums))
    return (1, path.stem)


def _find_sac_files(sac_dir: str, pattern: str) -> List[Path]:
    files = [f for f in Path(sac_dir).glob(pattern) if f.is_file()]
    files = sorted(files, key=_trace_sort_key)
    if not files:
        raise FileNotFoundError(f"No files matched pattern '{pattern}' under: {sac_dir}")
    return files


def _select_files(files: List[Path], receiver_start: int, max_receivers: Optional[int]) -> List[Path]:
    start = max(0, int(receiver_start))
    picked = files[start:]
    if max_receivers is not None and int(max_receivers) > 0:
        picked = picked[: int(max_receivers)]
    if not picked:
        raise ValueError("Receiver subset is empty after applying receiver_start/max_receivers")
    return picked


def _station_from_trace(path: Path, tr) -> str:
    _ = tr
    # Keep station labels aligned with SAC file names, e.g. R151.BHZ.
    return path.stem


def _sac_distance_m(tr) -> Optional[float]:
    sac = getattr(tr.stats, "sac", None)
    if sac is None:
        return None

    dist_km = None
    if hasattr(sac, "get"):
        dist_km = sac.get("dist", None)
    if dist_km is None:
        dist_km = getattr(sac, "dist", None)

    if dist_km is None:
        return None

    try:
        dist_km = float(dist_km)
    except Exception:
        return None

    if not np.isfinite(dist_km):
        return None

    return dist_km * 1000.0


def _read_f32(header: bytes, offset: int, byteorder: str) -> float:
    fmt = "<f" if byteorder == "little" else ">f"
    return float(struct.unpack_from(fmt, header, offset)[0])


def _read_i32(header: bytes, offset: int, byteorder: str) -> int:
    fmt = "<i" if byteorder == "little" else ">i"
    return int(struct.unpack_from(fmt, header, offset)[0])


def _score_byteorder(header: bytes, byteorder: str, file_npts: int) -> float:
    try:
        delta = _read_f32(header, 0, byteorder)
        npts_hdr = _read_i32(header, 316, byteorder)
        b_val = _read_f32(header, 20, byteorder)
    except Exception:
        return -1e9

    score = 0.0
    if np.isfinite(delta) and 1e-7 <= delta <= 10.0:
        score += 3.0
    else:
        score -= 10.0

    if np.isfinite(b_val):
        score += 0.5

    if npts_hdr > 0:
        score += 1.0
        diff = abs(npts_hdr - file_npts)
        if diff == 0:
            score += 4.0
        elif diff <= 256:
            score += 3.0
        elif diff <= 4096:
            score += 1.5
        elif diff <= max(file_npts // 10, 100000):
            score += 0.2
        else:
            score -= 3.0
    else:
        score -= 2.0
    return score


def _choose_byteorder(header: bytes, file_npts: int, requested: str) -> str:
    if requested in ("little", "big"):
        return requested
    score_little = _score_byteorder(header, "little", file_npts)
    score_big = _score_byteorder(header, "big", file_npts)
    return "little" if score_little >= score_big else "big"


def _load_one_sac_robust(path: Path, byteorder: str = "auto") -> Tuple[np.ndarray, float, str, Optional[float], str]:
    raw = path.read_bytes()
    if len(raw) <= 632:
        raise ValueError(f"File too small for SAC binary layout: {path.name}")

    data_bytes = len(raw) - 632
    if data_bytes < 4:
        raise ValueError(f"No payload samples in file: {path.name}")

    file_npts = data_bytes // 4
    if file_npts < 1:
        raise ValueError(f"Derived sample count is zero: {path.name}")

    header = raw[:632]
    bo = _choose_byteorder(header=header, file_npts=file_npts, requested=byteorder)

    dt = _read_f32(header, 0, bo)
    if (not np.isfinite(dt)) or dt <= 0.0:
        raise ValueError(f"Invalid dt from SAC header in {path.name}: {dt}")

    npts_hdr = _read_i32(header, 316, bo)
    if npts_hdr > 0:
        if npts_hdr <= file_npts:
            n_use = npts_hdr
        else:
            mismatch = npts_hdr - file_npts
            if mismatch <= 256:
                print(
                    f"[warn] {path.name}: header npts={npts_hdr} larger than payload npts={file_npts}. "
                    f"Using payload length."
                )
                n_use = file_npts
            else:
                raise ValueError(
                    f"npts mismatch too large in {path.name}: header={npts_hdr}, payload={file_npts}"
                )
    else:
        n_use = file_npts

    dtype = np.dtype("<f4" if bo == "little" else ">f4")
    data = np.frombuffer(raw, dtype=dtype, count=n_use, offset=632).astype(np.float64)

    dist_km = _read_f32(header, 200, bo)
    dist_m = float(dist_km) * 1000.0 if np.isfinite(dist_km) and dist_km > -1e20 else None
    station = path.stem
    return data, float(dt), station, dist_m, f"robust-{bo}"


def _load_one_sac(path: Path, input_mode: str, byteorder: str) -> Tuple[np.ndarray, float, str, Optional[float], str]:
    if input_mode == "sac_robust":
        return _load_one_sac_robust(path=path, byteorder=byteorder)

    if input_mode == "obspy":
        st = obspy_read(str(path))
        if len(st) < 1:
            raise ValueError(f"No trace found in {path.name}")
        tr = st[0]
        trace = np.asarray(tr.data, dtype=np.float64).reshape(-1)
        dt = float(tr.stats.delta)
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError(f"Invalid dt in {path.name}: {dt}")
        station = _station_from_trace(path, tr)
        dist_m = _sac_distance_m(tr)
        return trace, dt, station, dist_m, "obspy"

    try:
        st = obspy_read(str(path))
        if len(st) < 1:
            raise ValueError(f"No trace found in {path.name}")
        tr = st[0]
        trace = np.asarray(tr.data, dtype=np.float64).reshape(-1)
        dt = float(tr.stats.delta)
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError(f"Invalid dt in {path.name}: {dt}")
        station = _station_from_trace(path, tr)
        dist_m = _sac_distance_m(tr)
        return trace, dt, station, dist_m, "obspy"
    except Exception as exc:
        print(f"[warn] obspy failed on {path.name}: {exc}. Trying robust SAC reader.")
        return _load_one_sac_robust(path=path, byteorder=byteorder)


def _load_and_preprocess_traces(
    files: List[Path],
    decimate: int,
    bandpass_low: float,
    bandpass_high: float,
    bandpass_order: int,
    max_duration_s: Optional[float],
    input_mode: str,
    byteorder: str,
    bad_file_policy: str,
) -> Tuple[np.ndarray, float, List[str], List[str], List[Optional[float]]]:
    traces: List[np.ndarray] = []
    stations: List[str] = []
    file_names: List[str] = []
    distances_sac_m: List[Optional[float]] = []

    dt_raw = None
    dt_new = None
    n_bad = 0

    for i, fp in enumerate(files, start=1):
        try:
            data, dt_i, station, dist_sac_m, read_mode = _load_one_sac(
                path=fp,
                input_mode=input_mode,
                byteorder=byteorder,
            )
        except Exception as exc:
            n_bad += 1
            msg = f"[warn] failed to read {fp.name}: {exc}"
            if bad_file_policy == "skip":
                print(msg + " (skipped)")
                continue
            raise RuntimeError(msg) from exc

        if dt_raw is None:
            dt_raw = dt_i
        elif abs(dt_i - dt_raw) > 1e-9:
            raise ValueError(f"dt mismatch: {fp.name}, got {dt_i}, expected {dt_raw}")

        if max_duration_s is not None and max_duration_s > 0.0:
            n_keep = min(data.shape[0], int(round(max_duration_s / dt_i)))
            data = data[:n_keep]

        data = detrend(data, type="linear")

        if decimate > 1:
            data = resample_poly(data, up=1, down=int(decimate))

        dt_new = dt_i * int(decimate)
        fs = 1.0 / dt_new

        if bandpass_low > 0.0 and bandpass_high > 0.0 and bandpass_high > bandpass_low:
            nyq = 0.5 * fs
            low = bandpass_low / nyq
            high = min(bandpass_high / nyq, 0.999)
            if high > low > 0.0:
                sos = butter(int(bandpass_order), [low, high], btype="bandpass", output="sos")
                data = sosfiltfilt(sos, data)

        # Keep the correlation input centred after filtering.  Together with
        # the linear detrend above, the default preprocessing is now limited
        # to detrending, demeaning, and band-pass filtering.
        data = data - np.mean(data)

        traces.append(data.astype(np.float32))
        stations.append(station)
        file_names.append(fp.name)
        distances_sac_m.append(dist_sac_m)
        print(
            f"[load] {i:03d}/{len(files)} {fp.name} ({read_mode}) -> npts={len(data)}, dt={dt_new:.6f}s"
        )

    if not traces:
        raise RuntimeError("No valid traces loaded. Check file format or set --bad_file_policy skip.")
    if n_bad > 0:
        print(f"[info] skipped bad files: {n_bad}")

    min_len = min(len(x) for x in traces)
    data_mat = np.stack([x[:min_len] for x in traces], axis=0)
    return data_mat, float(dt_new), stations, file_names, distances_sac_m


def _prepare_window(seg: np.ndarray, norm: str, taper: np.ndarray) -> np.ndarray:
    seg = seg - np.mean(seg, axis=1, keepdims=True)

    if norm == "onebit":
        seg = np.sign(seg)
    elif norm == "rms":
        rms = np.sqrt(np.mean(seg * seg, axis=1, keepdims=True) + 1e-12)
        seg = seg / rms

    seg = seg * taper[None, :]
    return seg


def _running_abs_normalize_inplace(data: np.ndarray, dt: float, win_s: float) -> np.ndarray:
    nrec, _ = data.shape
    win_n = max(3, int(round(float(win_s) / float(dt))))
    if win_n % 2 == 0:
        win_n += 1

    eps = 1e-8
    for i in range(nrec):
        abs_ma = uniform_filter1d(np.abs(data[i, :]), size=win_n, mode="nearest")
        data[i, :] = (data[i, :] / np.maximum(abs_ma, eps)).astype(np.float32)
        if (i + 1) % 25 == 0 or i == nrec - 1:
            print(f"[pre] running-abs norm {i + 1:03d}/{nrec}, win={win_n} samples")
    return data


def _cosine_band_taper(freq: np.ndarray, f_low: float, f_high: float, taper_hz: float) -> np.ndarray:
    w = np.zeros_like(freq, dtype=np.float64)
    if f_high <= f_low:
        return w

    t = max(1e-12, float(taper_hz))
    in_flat = (freq >= f_low) & (freq <= f_high)
    w[in_flat] = 1.0

    left = (freq >= (f_low - t)) & (freq < f_low)
    if np.any(left):
        x = (freq[left] - (f_low - t)) / t
        w[left] = 0.5 * (1.0 - np.cos(np.pi * x))

    right = (freq > f_high) & (freq <= (f_high + t))
    if np.any(right):
        x = (freq[right] - f_high) / t
        w[right] = 0.5 * (1.0 + np.cos(np.pi * x))

    return np.clip(w, 0.0, 1.0)


def _spectral_whiten_inplace(
    data: np.ndarray,
    dt: float,
    mode: str,
    f_low: Optional[float],
    f_high: Optional[float],
    smooth_hz: float,
    taper_hz: float,
) -> np.ndarray:
    if mode == "none":
        return data

    nrec, nsamp = data.shape
    freq = np.fft.rfftfreq(nsamp, d=float(dt))
    if freq.size < 2:
        return data

    fs = 1.0 / float(dt)
    nyq = 0.5 * fs
    fl = 0.0 if f_low is None else max(0.0, float(f_low))
    fh = nyq if f_high is None else min(nyq, float(f_high))
    if fh <= fl:
        raise ValueError(f"Invalid whitening band: low={fl}, high={fh}")

    band_w = _cosine_band_taper(freq=freq, f_low=fl, f_high=fh, taper_hz=float(taper_hz))
    df = float(freq[1] - freq[0])
    smooth_n = max(1, int(round(float(smooth_hz) / max(df, 1e-12))))
    if smooth_n % 2 == 0:
        smooth_n += 1

    eps = 1e-8
    for i in range(nrec):
        spec = np.fft.rfft(data[i, :].astype(np.float64), axis=0)
        amp = np.abs(spec)
        if smooth_n > 1:
            amp_ref = uniform_filter1d(amp, size=smooth_n, mode="nearest")
        else:
            amp_ref = amp
        if mode == "phase_only":
            spec_w = (spec / np.maximum(amp_ref, eps)) * band_w
        else:
            spec_w = spec * band_w
        tr_w = np.fft.irfft(spec_w, n=nsamp, axis=0)
        data[i, :] = tr_w.astype(np.float32)
        if (i + 1) % 25 == 0 or i == nrec - 1:
            print(
                f"[pre] spectral whiten {i + 1:03d}/{nrec}, band=[{fl:.3f},{fh:.3f}]Hz, smooth={smooth_n} bins"
            )
    return data


def _apply_passive_preprocess(
    data: np.ndarray,
    dt: float,
    pre_time_norm: str,
    pre_time_norm_win_s: float,
    pre_whiten: str,
    pre_whiten_low: Optional[float],
    pre_whiten_high: Optional[float],
    pre_whiten_smooth_hz: float,
    pre_whiten_taper_hz: float,
) -> np.ndarray:
    out = data.astype(np.float32, copy=True)

    if pre_time_norm == "running_abs":
        out = _running_abs_normalize_inplace(out, dt=dt, win_s=float(pre_time_norm_win_s))

    if pre_whiten != "none":
        out = _spectral_whiten_inplace(
            out,
            dt=dt,
            mode=pre_whiten,
            f_low=pre_whiten_low,
            f_high=pre_whiten_high,
            smooth_hz=float(pre_whiten_smooth_hz),
            taper_hz=float(pre_whiten_taper_hz),
        )

    return out


def _zero_lag_mute_weights(lag_times: np.ndarray, mute_s: float, taper_s: float) -> np.ndarray:
    t_abs = np.abs(np.asarray(lag_times, dtype=np.float64))
    mute = max(0.0, float(mute_s))
    taper = max(0.0, float(taper_s))
    weights = np.ones_like(t_abs, dtype=np.float32)

    if mute <= 0.0:
        return weights

    weights[t_abs <= mute] = 0.0
    if taper > 0.0:
        ramp = (t_abs > mute) & (t_abs < mute + taper)
        if np.any(ramp):
            x = (t_abs[ramp] - mute) / taper
            weights[ramp] = (0.5 * (1.0 - np.cos(np.pi * x))).astype(np.float32)
    return weights


def _apply_zero_lag_mute(
    cube: np.ndarray,
    lag_times: np.ndarray,
    mute_s: float,
    taper_s: float,
) -> Tuple[np.ndarray, int]:
    weights = _zero_lag_mute_weights(lag_times=lag_times, mute_s=mute_s, taper_s=taper_s)
    changed = int(np.count_nonzero(weights < 0.999999))
    if changed == 0:
        return cube, changed
    out = cube.astype(np.float32, copy=True)
    out *= weights.reshape(1, 1, -1)
    return out, changed


def _select_virtual_source_indices(
    stations: List[str],
    mode: str,
    virtual_source_name: Optional[str],
    virtual_source_index: Optional[int],
) -> List[int]:
    nrec = len(stations)
    if nrec == 0:
        raise ValueError("No receivers available for virtual source selection")

    if mode == "all":
        return list(range(nrec))
    if mode == "middle":
        return [nrec // 2]
    if mode == "name":
        if not virtual_source_name:
            raise ValueError("virtual_source_mode=name requires --virtual_source_name")
        if virtual_source_name not in stations:
            raise ValueError(f"virtual_source_name '{virtual_source_name}' not found in receivers")
        return [stations.index(virtual_source_name)]
    if mode == "index":
        if virtual_source_index is None:
            raise ValueError("virtual_source_mode=index requires --virtual_source_index")
        idx = int(virtual_source_index) - 1
        if idx < 0 or idx >= nrec:
            raise ValueError(f"virtual_source_index out of range: {virtual_source_index}, valid 1..{nrec}")
        return [idx]

    raise ValueError(f"Unknown virtual_source_mode: {mode}")


def _compute_receiver_distances(
    mode: str,
    sac_distances_m: List[Optional[float]],
    nrec: int,
    distance_start_m: float,
    distance_step_m: float,
    geometry_distances_m: Optional[np.ndarray],
) -> np.ndarray:
    if mode in ("auto", "geometry"):
        if geometry_distances_m is not None and geometry_distances_m.size == nrec:
            return geometry_distances_m.astype(np.float64)
        if mode == "geometry":
            print("[warn] distance_mode=geometry requested, but RTK geometry is unavailable. Fallback to SAC/uniform.")

    if mode == "sac":
        if len(sac_distances_m) == nrec and all(d is not None and np.isfinite(float(d)) for d in sac_distances_m):
            return np.asarray(sac_distances_m, dtype=np.float64)
        print("[warn] distance_mode=sac requested, but SAC dist header is incomplete. Fallback to uniform distances.")
    elif mode == "auto":
        if len(sac_distances_m) == nrec and all(d is not None and np.isfinite(float(d)) for d in sac_distances_m):
            return np.asarray(sac_distances_m, dtype=np.float64)

    return float(distance_start_m) + float(distance_step_m) * np.arange(nrec, dtype=np.float64)


def _decode_csv_text(raw: bytes) -> Tuple[str, str]:
    for enc in ("utf-8-sig", "utf-8", "gb18030", "gbk", "cp936"):
        try:
            text = raw.decode(enc)
            if text.count(",") > 10:
                return text, enc
        except Exception:
            pass
    return raw.decode("latin1", errors="replace"), "latin1"


def _dms_text_to_deg(text: str) -> Optional[float]:
    vals = [float(x) for x in re.findall(r"[-+]?\d+(?:\.\d+)?", str(text))]
    if len(vals) == 1:
        return vals[0]
    if len(vals) < 3:
        return None
    deg, minute, sec = vals[0], vals[1], vals[2]
    sign = -1.0 if deg < 0 else 1.0
    deg = abs(deg)
    return sign * (deg + minute / 60.0 + sec / 3600.0)


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1 = np.deg2rad(lat1)
    p2 = np.deg2rad(lat2)
    dp = np.deg2rad(lat2 - lat1)
    dl = np.deg2rad(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return float(2.0 * r * np.arcsin(np.sqrt(a)))


def _find_geometry_csv(sac_dir: str, script_dir: Path, requested: str) -> Optional[Path]:
    if requested and requested.lower() != "auto":
        p = Path(requested)
        return p if p.exists() else None

    for root in (Path(sac_dir), script_dir):
        files = sorted([f for f in root.glob("*.csv") if f.is_file()])
        if files:
            return files[0]
    return None


def _load_geometry_from_csv(
    csv_path: Path,
    id_start: int,
    id_end: Optional[int],
    expected_nrec: int,
    distance_dim: str,
) -> Optional[Dict[str, np.ndarray]]:
    raw = csv_path.read_bytes()
    text, enc = _decode_csv_text(raw)
    rows = list(csv.reader(text.splitlines()))
    if len(rows) < 2:
        return None

    if id_end is None:
        id_end = int(id_start) + int(expected_nrec) - 1

    rec: List[Tuple[int, float, float, float]] = []
    for r in rows[1:]:
        if len(r) < 4:
            continue
        sid_txt = str(r[0]).strip()
        if not re.fullmatch(r"\d+", sid_txt):
            continue
        sid = int(sid_txt)
        if sid < int(id_start) or sid > int(id_end):
            continue

        lat = _dms_text_to_deg(r[1])
        lon = _dms_text_to_deg(r[2])
        try:
            elev = float(r[3])
        except Exception:
            elev = np.nan
        if lat is None or lon is None or not np.isfinite(elev):
            continue
        rec.append((sid, float(lat), float(lon), float(elev)))

    rec = sorted(rec, key=lambda x: x[0])
    if len(rec) != int(expected_nrec):
        print(
            f"[warn] RTK geometry count mismatch in {csv_path.name}: expected {expected_nrec}, got {len(rec)} "
            f"(id range {id_start}-{id_end})."
        )
        return None

    station_id = np.asarray([x[0] for x in rec], dtype=np.int32)
    lat = np.asarray([x[1] for x in rec], dtype=np.float64)
    lon = np.asarray([x[2] for x in rec], dtype=np.float64)
    elev = np.asarray([x[3] for x in rec], dtype=np.float64)

    dist = np.zeros(expected_nrec, dtype=np.float64)
    for i in range(1, expected_nrec):
        dh = _haversine_m(lat[i - 1], lon[i - 1], lat[i], lon[i])
        dz = elev[i] - elev[i - 1]
        ds = np.sqrt(dh * dh + dz * dz) if distance_dim == "3d" else dh
        dist[i] = dist[i - 1] + ds

    print(
        f"[info] RTK geometry loaded: file={csv_path.name}, encoding={enc}, "
        f"station_id={station_id[0]}..{station_id[-1]}, dist_total={dist[-1]:.3f}m"
    )
    return {
        "station_id": station_id,
        "lat_deg": lat.astype(np.float32),
        "lon_deg": lon.astype(np.float32),
        "elevation_m": elev.astype(np.float32),
        "distance_m": dist.astype(np.float32),
    }


def _apply_elevation_static_correction(
    data: np.ndarray,
    dt: float,
    elevation_m: np.ndarray,
    velocity_mps: float,
    ref_mode: str,
) -> Tuple[np.ndarray, np.ndarray, float]:
    if velocity_mps <= 0.0:
        raise ValueError("static_velocity_mps must be > 0")

    z = np.asarray(elevation_m, dtype=np.float64).reshape(-1)
    if ref_mode == "mean":
        z_ref = float(np.mean(z))
    elif ref_mode == "min":
        z_ref = float(np.min(z))
    else:
        z_ref = float(np.max(z))

    shift_s = (z_ref - z) / float(velocity_mps)
    nrec, nsamp = data.shape
    t = np.arange(nsamp, dtype=np.float64) * float(dt)
    out = np.zeros_like(data, dtype=np.float32)
    for i in range(nrec):
        out[i, :] = np.interp(t + shift_s[i], t, data[i, :], left=0.0, right=0.0).astype(np.float32)

    return out, shift_s.astype(np.float32), z_ref


def build_virtual_source_records(
    data: np.ndarray,
    dt: float,
    window_s: float,
    overlap: float,
    max_lag_s: float,
    norm: str,
    taper_alpha: float,
    virtual_source_indices: List[int],
    reject_data: Optional[np.ndarray] = None,
    window_rms_reject_factor: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, int, int, np.ndarray, np.ndarray, float]:
    nrec, nsamp = data.shape
    win_n = int(round(float(window_s) / float(dt)))
    if win_n < 8:
        raise ValueError("window_s is too small for current dt")
    if not (0.0 <= overlap < 1.0):
        raise ValueError("overlap must be in [0,1)")

    step_n = max(1, int(round(win_n * (1.0 - overlap))))
    max_lag_n = int(round(float(max_lag_s) / float(dt)))
    max_lag_n = min(max_lag_n, win_n - 1)
    if max_lag_n < 1:
        raise ValueError("max_lag_s is too small")

    lags = np.arange(-max_lag_n, max_lag_n + 1, dtype=np.int64)
    lag_times = lags.astype(np.float64) * float(dt)

    nfft = _next_pow2(2 * win_n - 1)
    taper = tukey(win_n, alpha=float(np.clip(taper_alpha, 0.0, 1.0))).astype(np.float32)
    starts = list(range(0, nsamp - win_n + 1, step_n))

    reject_threshold = None
    rms_values = np.full(len(starts), np.nan, dtype=np.float64)
    if reject_data is not None and float(window_rms_reject_factor) > 0.0:
        reject_arr = np.asarray(reject_data)
        if reject_arr.shape != data.shape:
            raise ValueError("reject_data shape must match data shape")
        values = []
        for s in starts:
            seg0 = reject_arr[:, s : s + win_n].astype(np.float64, copy=False)
            values.append(float(np.sqrt(np.mean(seg0 * seg0))))
        rms_values = np.asarray(values, dtype=np.float64)
        finite = np.isfinite(rms_values)
        if np.any(finite):
            median_rms = float(np.median(rms_values[finite]))
            reject_threshold = median_rms * float(window_rms_reject_factor)
            print(
                f"[si] transient reject: median_rms={median_rms:.6g}, "
                f"threshold={reject_threshold:.6g}, factor={float(window_rms_reject_factor):.3g}"
            )

    if not virtual_source_indices:
        raise ValueError("virtual_source_indices is empty")

    nvir = len(virtual_source_indices)
    stack = np.zeros((nvir, nrec, lag_times.size), dtype=np.float64)
    nwin_used = 0
    nwin_rejected = 0
    accepted_mask = np.ones(len(starts), dtype=bool)

    for window_index, s in enumerate(starts):
        if reject_threshold is not None:
            seg0 = np.asarray(reject_data[:, s : s + win_n], dtype=np.float64)
            rms0 = float(np.sqrt(np.mean(seg0 * seg0)))
            if (not np.isfinite(rms0)) or rms0 > reject_threshold:
                nwin_rejected += 1
                accepted_mask[window_index] = False
                continue

        seg = data[:, s : s + win_n].astype(np.float32, copy=True)
        seg = _prepare_window(seg, norm=norm, taper=taper)
        fft_seg = np.fft.rfft(seg, n=nfft, axis=1).astype(np.complex64)

        for j_out, j in enumerate(virtual_source_indices):
            cspec = fft_seg * np.conj(fft_seg[j : j + 1, :])
            corr = np.fft.irfft(cspec, n=nfft, axis=1)

            corr_center = np.concatenate([corr[:, -(win_n - 1) :], corr[:, :win_n]], axis=1)
            mid = win_n - 1
            sli = slice(mid - max_lag_n, mid + max_lag_n + 1)
            stack[j_out, :, :] += corr_center[:, sli]

        nwin_used += 1
        if nwin_used % 200 == 0:
            print(f"[si] processed windows: {nwin_used}")

    if nwin_used == 0:
        raise RuntimeError("No windows processed; check window_s and data length")

    stack /= float(nwin_used)
    if nwin_rejected:
        print(f"[si] rejected windows: {nwin_rejected}/{len(starts)}")
    threshold_value = np.nan if reject_threshold is None else float(reject_threshold)
    return (
        stack.astype(np.float32),
        lag_times.astype(np.float32),
        nwin_used,
        nwin_rejected,
        accepted_mask,
        rms_values,
        threshold_value,
    )


def save_npz(
    output_dir: str,
    cube: np.ndarray,
    lag_times: np.ndarray,
    dt: float,
    virtual_stations: List[str],
    receiver_stations: List[str],
    file_names: List[str],
    receiver_distance_m: np.ndarray,
    receiver_spacing_m: float,
    nwin: int,
    receiver_elevation_m: Optional[np.ndarray] = None,
    receiver_lat_deg: Optional[np.ndarray] = None,
    receiver_lon_deg: Optional[np.ndarray] = None,
    receiver_station_id: Optional[np.ndarray] = None,
    static_shift_s: Optional[np.ndarray] = None,
    static_ref_elevation_m: Optional[float] = None,
    nwin_rejected: int = 0,
    pre_time_norm: str = "none",
    pre_time_norm_win_s: float = 0.0,
    pre_whiten: str = "none",
    pre_whiten_low: Optional[float] = None,
    pre_whiten_high: Optional[float] = None,
    pre_whiten_smooth_hz: float = 0.0,
    pre_whiten_taper_hz: float = 0.0,
    taper_alpha: float = 0.0,
    window_rms_reject_factor: float = 0.0,
    zero_lag_mute_s: float = 0.0,
    zero_lag_mute_taper_s: float = 0.0,
    zero_lag_mute_samples: int = 0,
    accepted_window_mask: Optional[np.ndarray] = None,
    window_rms: Optional[np.ndarray] = None,
    rejection_threshold: Optional[float] = None,
):
    out = Path(output_dir) / "virtual_source_records_si.npz"
    payload = dict(
        virtual_records=cube,
        lag_times=lag_times,
        dt=float(dt),
        stations=np.asarray(virtual_stations, dtype=object),
        virtual_stations=np.asarray(virtual_stations, dtype=object),
        receiver_stations=np.asarray(receiver_stations, dtype=object),
        file_names=np.asarray(file_names, dtype=object),
        receiver_distance_m=np.asarray(receiver_distance_m, dtype=np.float32),
        receiver_spacing_m=np.float32(receiver_spacing_m),
        nwin=int(nwin),
        nwin_rejected=int(nwin_rejected),
        pre_time_norm=str(pre_time_norm),
        pre_time_norm_win_s=np.float32(pre_time_norm_win_s),
        pre_whiten=str(pre_whiten),
        pre_whiten_low=np.float32(pre_whiten_low if pre_whiten_low is not None else np.nan),
        pre_whiten_high=np.float32(pre_whiten_high if pre_whiten_high is not None else np.nan),
        pre_whiten_smooth_hz=np.float32(pre_whiten_smooth_hz),
        pre_whiten_taper_hz=np.float32(pre_whiten_taper_hz),
        taper_alpha=np.float32(taper_alpha),
        window_rms_reject_factor=np.float32(window_rms_reject_factor),
        zero_lag_mute_s=np.float32(zero_lag_mute_s),
        zero_lag_mute_taper_s=np.float32(zero_lag_mute_taper_s),
        zero_lag_mute_samples=int(zero_lag_mute_samples),
        accepted_window_mask=np.asarray(accepted_window_mask if accepted_window_mask is not None else [], dtype=bool),
        window_rms=np.asarray(window_rms if window_rms is not None else [], dtype=np.float64),
        rejection_threshold=np.float64(np.nan if rejection_threshold is None else rejection_threshold),
    )
    if receiver_elevation_m is not None:
        payload["receiver_elevation_m"] = np.asarray(receiver_elevation_m, dtype=np.float32)
        payload["receiver_lat_deg"] = (
            np.asarray(receiver_lat_deg, dtype=np.float32) if receiver_lat_deg is not None else np.asarray([], dtype=np.float32)
        )
        payload["receiver_lon_deg"] = (
            np.asarray(receiver_lon_deg, dtype=np.float32) if receiver_lon_deg is not None else np.asarray([], dtype=np.float32)
        )
        payload["receiver_station_id"] = (
            np.asarray(receiver_station_id, dtype=np.int32) if receiver_station_id is not None else np.asarray([], dtype=np.int32)
        )
        payload["static_shift_s"] = (
            np.asarray(static_shift_s, dtype=np.float32) if static_shift_s is not None else np.asarray([], dtype=np.float32)
        )
        payload["static_ref_elevation_m"] = (
            np.float32(static_ref_elevation_m) if static_ref_elevation_m is not None else np.float32(np.nan)
        )
    np.savez_compressed(out, **payload)
    print(f"[save] NPZ: {out}")


def save_preview(output_dir: str, cube: np.ndarray, lag_times: np.ndarray, stations: List[str]):
    try:
        from PIL import Image, ImageDraw
    except Exception as exc:
        print(f"[warn] preview skipped: Pillow unavailable ({exc})")
        return

    nvir, _, _ = cube.shape
    j = nvir // 2
    gather = cube[j, :, :].astype(np.float32)

    vmax = float(np.percentile(np.abs(gather), 99.0) + 1e-12)
    x = np.clip(gather / vmax, -1.0, 1.0)
    pos = np.clip(x, 0.0, 1.0)
    neg = np.clip(-x, 0.0, 1.0)

    r = (255.0 * (1.0 - neg)).astype(np.uint8)
    g = (255.0 * (1.0 - pos - neg)).clip(0.0, 255.0).astype(np.uint8)
    b = (255.0 * (1.0 - pos)).astype(np.uint8)
    rgb = np.stack([r, g, b], axis=2)

    panel = Image.fromarray(rgb, mode="RGB")
    panel = panel.resize((panel.width * 2, panel.height * 4), resample=Image.NEAREST)

    canvas = Image.new("RGB", (panel.width + 20, panel.height + 40), (255, 255, 255))
    canvas.paste(panel, (10, 20))
    draw = ImageDraw.Draw(canvas)

    vname = stations[j] if j < len(stations) else f"V{j + 1:03d}"
    draw.text(
        (10, 2),
        f"Preview virtual source: {vname}, lag=[{float(lag_times[0]):.3f},{float(lag_times[-1]):.3f}] s",
        fill=(0, 0, 0),
    )

    out = Path(output_dir) / "virtual_source_preview.png"
    canvas.save(out)
    print(f"[save] preview: {out}")


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    script_dir = Path(__file__).resolve().parent

    files = _find_sac_files(args.sac_dir, args.pattern)
    files = _select_files(files, receiver_start=args.receiver_start, max_receivers=args.max_receivers)
    if len(files) != int(args.expected_station_count):
        raise RuntimeError(
            f"Expected {int(args.expected_station_count)} station files, found {len(files)}"
        )
    print(f"[info] using {len(files)} files")

    data, dt_new, stations, file_names, sac_distances_m = _load_and_preprocess_traces(
        files=files,
        decimate=max(1, int(args.decimate)),
        bandpass_low=float(args.bandpass_low),
        bandpass_high=float(args.bandpass_high),
        bandpass_order=max(1, int(args.bandpass_order)),
        max_duration_s=args.max_duration_s,
        input_mode=args.input_mode,
        byteorder=args.byteorder,
        bad_file_policy=args.bad_file_policy,
    )
    print(
        f"[info] data matrix shape={data.shape}, dt={dt_new:.6f}s, "
        f"input_mode={args.input_mode}, byteorder={args.byteorder}, bad_file_policy={args.bad_file_policy}"
    )
    resolved_sampling_rate = 1.0 / float(dt_new)
    if not np.isclose(resolved_sampling_rate, float(args.expected_sampling_rate_hz), rtol=0.0, atol=1e-6):
        raise RuntimeError(
            f"Expected sampling rate {float(args.expected_sampling_rate_hz):g} Hz, "
            f"found {resolved_sampling_rate:g} Hz"
        )

    print("[info] base preprocess: linear detrend, demeaning, and band-pass filtering")

    geom = None
    geom_csv = _find_geometry_csv(sac_dir=args.sac_dir, script_dir=script_dir, requested=args.geometry_csv)
    if geom_csv is not None:
        geom = _load_geometry_from_csv(
            csv_path=geom_csv,
            id_start=int(args.geometry_id_start),
            id_end=args.geometry_id_end,
            expected_nrec=len(stations),
            distance_dim=args.geometry_distance_dim,
        )
    else:
        if args.distance_mode == "geometry":
            print("[warn] distance_mode=geometry requested, but no CSV file was found.")
        print("[info] RTK geometry not found. Using SAC/uniform distances.")

    static_shift_s = None
    static_ref_elev_m = None
    if args.static_correction in ("auto", "apply") and geom is not None:
        data, static_shift_s, static_ref_elev_m = _apply_elevation_static_correction(
            data=data,
            dt=dt_new,
            elevation_m=geom["elevation_m"],
            velocity_mps=float(args.static_velocity_mps),
            ref_mode=args.static_ref_mode,
        )
        print(
            f"[info] elevation static correction applied: v_ref={float(args.static_velocity_mps):.1f}m/s, "
            f"z_ref={float(static_ref_elev_m):.3f}m, shift=[{float(np.min(static_shift_s)):.4f},{float(np.max(static_shift_s)):.4f}]s"
        )
    elif args.static_correction == "apply":
        print("[warn] static_correction=apply requested, but RTK elevation is unavailable. Skipped.")

    reject_data = data.astype(np.float32, copy=True)
    whiten_low = args.pre_whiten_low if args.pre_whiten_low is not None else float(args.bandpass_low)
    whiten_high = args.pre_whiten_high if args.pre_whiten_high is not None else float(args.bandpass_high)
    data = _apply_passive_preprocess(
        data=data,
        dt=dt_new,
        pre_time_norm=args.pre_time_norm,
        pre_time_norm_win_s=float(args.pre_time_norm_win_s),
        pre_whiten=args.pre_whiten,
        pre_whiten_low=whiten_low,
        pre_whiten_high=whiten_high,
        pre_whiten_smooth_hz=float(args.pre_whiten_smooth_hz),
        pre_whiten_taper_hz=float(args.pre_whiten_taper_hz),
    )
    print(
        f"[info] passive preprocess: time_norm={args.pre_time_norm}, "
        f"time_norm_win={float(args.pre_time_norm_win_s):.3f}s, "
        f"whiten={args.pre_whiten}, whiten_band=[{float(whiten_low):.3f},{float(whiten_high):.3f}]Hz"
    )

    virtual_indices = _select_virtual_source_indices(
        stations=stations,
        mode=args.virtual_source_mode,
        virtual_source_name=args.virtual_source_name,
        virtual_source_index=args.virtual_source_index,
    )
    virtual_stations = [stations[i] for i in virtual_indices]
    print(f"[info] virtual source mode={args.virtual_source_mode}, selected={virtual_stations}")

    cube, lag_times, nwin, nwin_rejected, accepted_mask, window_rms, rejection_threshold = build_virtual_source_records(
        data=data,
        dt=dt_new,
        window_s=float(args.window_s),
        overlap=float(args.overlap),
        max_lag_s=float(args.max_lag_s),
        norm="none",
        taper_alpha=float(args.taper_alpha),
        virtual_source_indices=virtual_indices,
        reject_data=reject_data,
        window_rms_reject_factor=float(args.window_rms_reject_factor),
    )
    cube, zero_lag_mute_samples = _apply_zero_lag_mute(
        cube=cube,
        lag_times=lag_times,
        mute_s=float(args.zero_lag_mute_s),
        taper_s=float(args.zero_lag_mute_taper_s),
    )
    print(
        f"[info] SI done: cube shape={cube.shape}, windows={nwin}, "
        f"rejected={nwin_rejected}, zero_lag_mute_samples={zero_lag_mute_samples}"
    )

    nrec = len(stations)
    receiver_distance_m = _compute_receiver_distances(
        mode=args.distance_mode,
        sac_distances_m=sac_distances_m,
        nrec=nrec,
        distance_start_m=float(args.distance_start_m),
        distance_step_m=float(args.distance_step_m),
        geometry_distances_m=(geom["distance_m"] if geom is not None else None),
    )

    receiver_elevation_m = geom["elevation_m"] if geom is not None else None
    receiver_lat_deg = geom["lat_deg"] if geom is not None else None
    receiver_lon_deg = geom["lon_deg"] if geom is not None else None
    receiver_station_id = geom["station_id"] if geom is not None else None

    if nrec > 1:
        spacing_used = float(np.mean(np.diff(receiver_distance_m)))
    else:
        spacing_used = float(args.distance_step_m)

    save_npz(
        output_dir=args.output_dir,
        cube=cube,
        lag_times=lag_times,
        dt=dt_new,
        virtual_stations=virtual_stations,
        receiver_stations=stations,
        file_names=file_names,
        receiver_distance_m=receiver_distance_m,
        receiver_spacing_m=spacing_used,
        nwin=nwin,
        receiver_elevation_m=receiver_elevation_m,
        receiver_lat_deg=receiver_lat_deg,
        receiver_lon_deg=receiver_lon_deg,
        receiver_station_id=receiver_station_id,
        static_shift_s=static_shift_s,
        static_ref_elevation_m=static_ref_elev_m,
        nwin_rejected=nwin_rejected,
        pre_time_norm=args.pre_time_norm,
        pre_time_norm_win_s=float(args.pre_time_norm_win_s),
        pre_whiten=args.pre_whiten,
        pre_whiten_low=whiten_low,
        pre_whiten_high=whiten_high,
        pre_whiten_smooth_hz=float(args.pre_whiten_smooth_hz),
        pre_whiten_taper_hz=float(args.pre_whiten_taper_hz),
        taper_alpha=float(args.taper_alpha),
        window_rms_reject_factor=float(args.window_rms_reject_factor),
        zero_lag_mute_s=float(args.zero_lag_mute_s),
        zero_lag_mute_taper_s=float(args.zero_lag_mute_taper_s),
        zero_lag_mute_samples=zero_lag_mute_samples,
        accepted_window_mask=accepted_mask,
        window_rms=window_rms,
        rejection_threshold=rejection_threshold,
    )

    if args.save_preview:
        save_preview(output_dir=args.output_dir, cube=cube, lag_times=lag_times, stations=virtual_stations)

    print("[done] Virtual-source reconstruction finished for SAC traces")


if __name__ == "__main__":
    main()
