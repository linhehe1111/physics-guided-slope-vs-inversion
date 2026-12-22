"""Export the seven field SAC traces to documented station CSV files."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from obspy import read


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pattern", default="*.sac")
    parser.add_argument("--expected-stations", type=int, default=7)
    parser.add_argument("--chunk-samples", type=int, default=1_000_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    files = sorted(args.input_dir.glob(args.pattern))
    if len(files) != args.expected_stations:
        raise RuntimeError(f"Expected {args.expected_stations} SAC files, found {len(files)}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    for station_index, source in enumerate(files, start=1):
        stream = read(str(source))
        if len(stream) != 1:
            raise RuntimeError(f"Expected one trace in {source.name}, found {len(stream)}")
        trace = stream[0]
        values = np.asarray(trace.data, dtype=np.float32)
        sampling_rate = float(trace.stats.sampling_rate)
        dt = float(trace.stats.delta)
        station = str(trace.stats.station or f"station_{station_index:02d}")
        target = args.output_dir / f"station_{station_index:02d}_{station}.csv"

        with target.open("w", newline="", encoding="utf-8") as stream_out:
            writer = csv.writer(stream_out)
            writer.writerow(["sample_index", "time_s", "amplitude"])
            for start in range(0, values.size, args.chunk_samples):
                stop = min(start + args.chunk_samples, values.size)
                indices = np.arange(start, stop, dtype=np.int64)
                writer.writerows(
                    zip(indices.tolist(), (indices * dt).tolist(), values[start:stop].tolist())
                )

        metadata = {
            "station_index": station_index,
            "station": station,
            "network": str(trace.stats.network or ""),
            "channel": str(trace.stats.channel or ""),
            "start_time_utc": str(trace.stats.starttime),
            "end_time_utc": str(trace.stats.endtime),
            "sampling_rate_hz": sampling_rate,
            "sample_interval_s": dt,
            "sample_count": int(values.size),
            "input_file": source.name,
            "input_sha256": sha256(source),
            "csv_file": target.name,
            "csv_sha256": sha256(target),
        }
        with target.with_suffix(".json").open("w", encoding="utf-8") as stream_out:
            json.dump(metadata, stream_out, indent=2)
        manifest_rows.append(metadata)
        print(f"Exported {source.name} -> {target.name}")

    manifest = args.output_dir / "station_manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=manifest_rows[0].keys())
        writer.writeheader()
        writer.writerows(manifest_rows)
    print(f"Manifest written to: {manifest}")


if __name__ == "__main__":
    main()
