"""Validate the schema and geometry of an active-source NPZ file."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


REQUIRED_KEYS = {
    "active_records",
    "raw_active_records",
    "time_s",
    "raw_time_s",
    "dt",
    "raw_dt",
    "receiver_x_m",
    "receiver_z_m",
    "source_x_m",
    "source_z_m",
    "source_receiver_offset_m",
    "source_frequency_hz",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("npz", type=Path)
    parser.add_argument("--expected-sources", type=int, default=7)
    parser.add_argument("--expected-receivers", type=int, default=7)
    parser.add_argument("--expected-output-dt", type=float, default=0.001)
    args = parser.parse_args()

    with np.load(args.npz, allow_pickle=False) as data:
        missing = sorted(REQUIRED_KEYS.difference(data.files))
        if missing:
            raise KeyError(f"Missing required NPZ keys: {missing}")
        records = np.asarray(data["active_records"])
        if records.ndim != 3:
            raise ValueError(f"active_records must be 3D, got {records.shape}")
        if records.shape[:2] != (args.expected_sources, args.expected_receivers):
            raise ValueError(
                f"Expected source-receiver shape {(args.expected_sources, args.expected_receivers)}, "
                f"got {records.shape[:2]}"
            )
        output_dt = float(np.asarray(data["dt"]).reshape(-1)[0])
        if not np.isclose(output_dt, args.expected_output_dt, rtol=0.0, atol=1e-12):
            raise ValueError(f"Unexpected output interval: {output_dt}")
        if not np.all(np.isfinite(records)):
            raise ValueError("active_records contains non-finite values")
        print(
            f"Valid output: shape={records.shape}, dt={output_dt:g} s, "
            f"frequency={float(np.asarray(data['source_frequency_hz']).reshape(-1)[0]):g} Hz"
        )


if __name__ == "__main__":
    main()
