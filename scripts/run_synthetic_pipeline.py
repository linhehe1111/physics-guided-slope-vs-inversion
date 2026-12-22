"""Run the public synthetic-data pipeline without field data or inversion."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


STAGES = ("geology", "forward", "features", "split", "statistics")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--background-parameter-manifest", type=Path)
    parser.add_argument("--weak-layer-parameter-manifest", type=Path)
    parser.add_argument("--num-models-per-family", type=int, default=1000)
    parser.add_argument("--master-seed", type=int, default=42)
    parser.add_argument("--start-stage", choices=STAGES, default="geology")
    parser.add_argument("--stop-after", choices=STAGES, default="statistics")
    parser.add_argument("--backend", choices=("torch", "numpy"), default="torch")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--plan-only", action="store_true")
    return parser.parse_args()


def command_text(command: list[str]) -> str:
    return " ".join(f'"{item}"' if " " in item else item for item in command)


def main() -> None:
    args = parse_args()
    repository = Path(__file__).resolve().parents[1]
    python = sys.executable
    workspace = args.workspace.resolve()
    background = workspace / "geology" / "background"
    weak = workspace / "geology" / "weak_layer"
    forward = workspace / "forward_records"
    features = workspace / "features"
    dataset = workspace / "dataset"
    statistics = workspace / "physics_statistics"

    commands: dict[str, list[list[str]]] = {stage: [] for stage in STAGES}
    for family, output, start_id, manifest in (
        ("no_anomaly", background, 1, args.background_parameter_manifest),
        ("weak_layer", weak, 1001, args.weak_layer_parameter_manifest),
    ):
        command = [
            python,
            str(repository / "pipeline" / "generate_geological_models.py"),
            "--out_root", str(output),
            "--model_family", family,
            "--start_id", str(start_id),
            "--num_models", str(args.num_models_per_family),
            "--master_seed", str(args.master_seed),
        ]
        if manifest is not None:
            command.extend(("--replay_manifest", str(manifest.resolve())))
        commands["geology"].append(command)

    for model_dir in (background / "mat", weak / "mat"):
        commands["forward"].append(
            [
                python,
                str(repository / "pipeline" / "simulate_active_source.py"),
                "--model-dir", str(model_dir),
                "--output-dir", str(forward),
                "--source-mode", "all",
                "--source-frequencies-hz", "4,6,8,10,12,15",
                "--output-dt", "0.001",
                "--backend", args.backend,
                "--device", args.device,
                "--frequency-workers", "1",
            ]
        )

    commands["features"].append(
        [
            python,
            str(repository / "pipeline" / "extract_features.py"),
            "--active-root", str(forward),
            "--output-dir", str(features),
        ]
    )
    commands["split"].append(
        [
            python,
            str(repository / "pipeline" / "split_dataset.py"),
            "--feature-dir", str(features),
            "--label-dir", str(background / "mat"),
            "--label-dir", str(weak / "mat"),
            "--output-dir", str(dataset),
            "--materialize", "copy",
        ]
    )
    commands["statistics"].append(
        [
            python,
            str(repository / "pipeline" / "fit_physics_statistics.py"),
            "--feature-dir", str(dataset / "train" / "features"),
            "--output-dir", str(statistics),
        ]
    )

    first = STAGES.index(args.start_stage)
    last = STAGES.index(args.stop_after)
    if first > last:
        raise ValueError("--start-stage must not follow --stop-after")

    for stage in STAGES[first : last + 1]:
        for command in commands[stage]:
            print(f"[{stage}] {command_text(command)}", flush=True)
            if not args.plan_only:
                subprocess.run(command, cwd=repository, check=True)


if __name__ == "__main__":
    main()
