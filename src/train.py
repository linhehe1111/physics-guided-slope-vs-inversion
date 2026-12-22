"""Train the public, leakage-free Proposed v6.8 inversion model."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml

from models import EnhancedProgressiveUNet, EikonalProgressiveUNet
from teacher_student import TrainableTeacherPhaseBackgroundUNet
from training import add_common_arguments, load_explicit_splits_from_args, load_feature, run_training


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPOSITORY_ROOT / "configs" / "proposed_v68.yaml"


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        document = yaml.safe_load(handle) or {}
    defaults = {}
    for section in document.values():
        if isinstance(section, dict):
            defaults.update(section)
    return defaults


def build_parser() -> argparse.ArgumentParser:
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    known, _ = pre_parser.parse_known_args()
    if not known.config.is_file():
        raise FileNotFoundError(f"Configuration file not found: {known.config}")

    parser = argparse.ArgumentParser(
        description=__doc__, parents=[pre_parser]
    )
    add_common_arguments(parser)
    parser.add_argument("--dropout", type=float)
    parser.add_argument("--maximum-log-correction", type=float)
    parser.set_defaults(**load_config(known.config))
    parser.set_defaults(
        train_feature_dir=None,
        train_label_dir=None,
        validation_feature_dir=None,
        validation_label_dir=None,
        test_feature_dir=None,
        test_label_dir=None,
        physics_statistics=None,
        output_dir=REPOSITORY_ROOT / "outputs" / "proposed_v68",
        initial_checkpoint=None,
        select_initial_checkpoint=False,
        allow_new_checkpoint_parameters=False,
        freeze_velocity_backbone=False,
        freeze_anomaly_head=False,
        freeze_rayleigh_factors=False,
        physics_head_only_epochs=0,
    )
    return parser


def require_paths(args) -> None:
    required = {
        "--train-feature-dir": args.train_feature_dir,
        "--train-label-dir": args.train_label_dir,
        "--validation-feature-dir": args.validation_feature_dir,
        "--validation-label-dir": args.validation_label_dir,
        "--test-feature-dir": args.test_feature_dir,
        "--test-label-dir": args.test_label_dir,
        "--physics-statistics": args.physics_statistics,
    }
    missing = [flag for flag, value in required.items() if value is None]
    if missing:
        raise ValueError("Required public-data arguments are missing: " + ", ".join(missing))
    nonexistent = [f"{flag}={value}" for flag, value in required.items() if not Path(value).exists()]
    if nonexistent:
        raise FileNotFoundError("Input paths do not exist: " + "; ".join(nonexistent))


def main() -> None:
    args = build_parser().parse_args()
    require_paths(args)
    train_pairs, validation_pairs, test_pairs = load_explicit_splits_from_args(args)
    first_feature_path = train_pairs[0][0]
    in_channels = int(load_feature(first_feature_path).shape[-1])
    with np.load(first_feature_path, allow_pickle=False) as data:
        source_count = int(np.asarray(data["propagation_time_s"]).shape[0])
        frequency_count = int(np.asarray(data["frequency_hz"]).size)

    student = EikonalProgressiveUNet(
        in_channels,
        (args.output_nz, args.output_nx),
        source_count=source_count,
        frequency_count=frequency_count,
        travel_time_scale_s=args.travel_time_scale_s,
        dropout=args.dropout,
    )
    teacher = EnhancedProgressiveUNet(
        in_channels, (args.output_nz, args.output_nx), dropout=args.dropout
    )
    model = TrainableTeacherPhaseBackgroundUNet(
        student,
        teacher,
        in_channels,
        maximum_log_correction=args.maximum_log_correction,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"Explicit split: train={len(train_pairs)}, validation={len(validation_pairs)}, "
        f"test={len(test_pairs)}"
    )
    run_training(
        model,
        "Physics-guided teacher-fixed Proposed v6.8",
        args,
        train_pairs,
        test_pairs,
        args.output_dir,
        validation_pairs=validation_pairs,
    )


if __name__ == "__main__":
    main()
