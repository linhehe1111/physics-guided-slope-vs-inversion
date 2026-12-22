"""Create a shape-valid, physically meaningless feature file for interface tests."""

from pathlib import Path

import numpy as np


FREQUENCIES_HZ = np.asarray([4, 6, 8, 10, 12, 15], dtype=np.float32)
GEOMETRY_NAMES = (
    "source_x_m", "source_z_m", "receiver_x_m", "receiver_z_m", "dx_m",
    "dz_m", "distance_m", "midpoint_x_m", "midpoint_z_m", "angle_rad",
)


def main():
    output = Path(__file__).with_name("example_feature.npz")
    source_x = np.linspace(20.0, 260.0, 7, dtype=np.float32)
    receiver_x = source_x.copy()
    source_z = np.full(7, 12.0, dtype=np.float32)
    receiver_z = source_z.copy()
    sx, rx = source_x[:, None], receiver_x[None, :]
    sz, rz = source_z[:, None], receiver_z[None, :]
    dx, dz = rx - sx, rz - sz
    distance = np.hypot(dx, dz)
    geometry = np.stack(
        (
            np.broadcast_to(sx, dx.shape), np.broadcast_to(sz, dx.shape),
            np.broadcast_to(rx, dx.shape), np.broadcast_to(rz, dx.shape),
            dx, dz, distance, 0.5 * (sx + rx), 0.5 * (sz + rz),
            np.arctan2(dz, dx),
        ), axis=-1,
    ).astype(np.float32)
    shape = (7, 7, 6)
    propagation = np.zeros(shape, dtype=np.float32)
    phase_cos = np.ones(shape, dtype=np.float32)
    phase_sin = np.zeros(shape, dtype=np.float32)
    amplitude = np.ones(shape, dtype=np.float32)
    snr = np.full(shape, 10.0, dtype=np.float32)
    valid = np.ones(shape, dtype=bool)
    channel_names, channels = [], []
    for index, frequency in enumerate(FREQUENCIES_HZ):
        label = f"{frequency:g}hz"
        channel_names.extend(
            [f"propagation_time_s_band_{label}", f"phase_cos_band_{label}",
             f"phase_sin_band_{label}", f"envelope_snr_band_{label}",
             f"valid_mask_band_{label}"]
        )
        channels.extend(
            [propagation[..., index], phase_cos[..., index], phase_sin[..., index],
             np.log1p(snr[..., index]), valid[..., index].astype(np.float32)]
        )
    channel_names.extend(GEOMETRY_NAMES)
    channels.extend([geometry[..., index] for index in range(10)])
    features = np.stack(channels, axis=-1).astype(np.float32)
    surface_z = np.linspace(12.0, 26.0, 280, dtype=np.float32)
    reference = np.zeros((7, 6), dtype=np.int16)
    np.savez_compressed(
        output, features=features, channel_names=np.asarray(channel_names),
        frequency_hz=FREQUENCIES_HZ, propagation_time_s=propagation,
        phase_cos=phase_cos, phase_sin=phase_sin, phase_amplitude=amplitude,
        envelope_snr=snr, valid_mask=valid, geometry=geometry,
        reference_receiver_index=reference, surface_z=surface_z,
        source_x_m=source_x, source_z_m=source_z,
        receiver_x_m=receiver_x, receiver_z_m=receiver_z,
    )
    print(f"Wrote shape-valid dummy input to: {output}")
    print("This file is not a physically meaningful seismic observation.")


if __name__ == "__main__":
    main()
