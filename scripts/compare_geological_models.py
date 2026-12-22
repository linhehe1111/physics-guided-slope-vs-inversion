"""Compare generated Vs models with a reference directory."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import scipy.io


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--generated-dir", type=Path, required=True)
    parser.add_argument("--pattern", default="vs_model*.mat")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = sorted(args.generated_dir.glob(args.pattern))
    if not paths:
        raise FileNotFoundError(f"No files matching {args.pattern!r} in {args.generated_dir}")

    failures = []
    for generated_path in paths:
        reference_path = args.reference_dir / generated_path.name
        if not reference_path.exists():
            failures.append((generated_path.name, "missing reference"))
            continue
        generated = np.asarray(scipy.io.loadmat(generated_path)["vs_model"])
        reference = np.asarray(scipy.io.loadmat(reference_path)["vs_model"])
        if generated.shape != reference.shape:
            failures.append((generated_path.name, f"shape {generated.shape} != {reference.shape}"))
            continue
        max_error = float(np.max(np.abs(generated - reference)))
        if not np.array_equal(generated, reference):
            failures.append((generated_path.name, f"maximum absolute error = {max_error:g}"))

    if failures:
        details = "\n".join(f"  {name}: {reason}" for name, reason in failures[:20])
        raise RuntimeError(f"{len(failures)} model comparisons failed:\n{details}")
    print(f"Exact comparison passed for {len(paths)} model files.")


if __name__ == "__main__":
    main()
