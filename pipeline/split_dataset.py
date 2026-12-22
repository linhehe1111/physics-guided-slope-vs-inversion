"""Create the fixed train/validation/test split and a reproducibility manifest.

The released experiments use 1,000 models without a weak layer (IDs 1--1000)
and 1,000 models with a weak layer (IDs 1001--2000). Each model family is split
independently into 70% training, 20% validation, and 10% testing subsets.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
from pathlib import Path


EXPECTED_COUNTS = {"train": 1400, "validation": 400, "test": 200}


def split_for_model(model_id: int) -> str:
    """Return the fixed subset assigned to a model identifier."""
    local_id = model_id if model_id <= 1000 else model_id - 1000
    if not 1 <= local_id <= 1000:
        raise ValueError(f"Model ID {model_id} is outside the supported range 1--2000")
    if local_id <= 700:
        return "train"
    if local_id <= 900:
        return "validation"
    return "test"


def sha256(path: Path) -> str:
    """Calculate a SHA-256 checksum without loading the complete file into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def find_label(label_dirs: list[Path], model_id: int) -> Path:
    """Locate a velocity-model label using the supported public file formats."""
    for label_dir in label_dirs:
        for suffix in (".mat", ".npy", ".npz"):
            candidate = label_dir / f"vs_model{model_id}{suffix}"
            if candidate.exists():
                return candidate
    raise FileNotFoundError(f"No label found for model {model_id} in {label_dirs}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument(
        "--label-dir",
        type=Path,
        required=True,
        action="append",
        help="Label directory; repeat for multiple model-family directories.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--materialize",
        choices=("none", "copy"),
        default="none",
        help="Optionally copy files into split-specific directories.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    counts = {name: 0 for name in EXPECTED_COUNTS}

    for model_id in range(1, 2001):
        feature = args.feature_dir / f"features_vs_model{model_id}.npz"
        if not feature.exists():
            raise FileNotFoundError(f"Missing feature file: {feature}")
        label = find_label(args.label_dir, model_id)
        subset = split_for_model(model_id)
        family = "without_weak_layer" if model_id <= 1000 else "with_weak_layer"
        counts[subset] += 1

        if args.materialize == "copy":
            feature_target = args.output_dir / subset / "features" / feature.name
            label_target = args.output_dir / subset / "labels" / label.name
            feature_target.parent.mkdir(parents=True, exist_ok=True)
            label_target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(feature, feature_target)
            shutil.copy2(label, label_target)

        rows.append(
            {
                "model_id": model_id,
                "model_family": family,
                "split": subset,
                "feature_file": feature.name,
                "feature_bytes": feature.stat().st_size,
                "feature_sha256": sha256(feature),
                "label_file": label.name,
                "label_bytes": label.stat().st_size,
                "label_sha256": sha256(label),
            }
        )

    if counts != EXPECTED_COUNTS:
        raise RuntimeError(f"Unexpected split counts: {counts}; expected {EXPECTED_COUNTS}")

    manifest = args.output_dir / "split_manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"Split counts: {counts}")
    print(f"Manifest written to: {manifest}")


if __name__ == "__main__":
    main()
