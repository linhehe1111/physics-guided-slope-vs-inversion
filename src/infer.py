"""Run Proposed-method inference for one public feature NPZ file."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from scipy.io import savemat

from models import EnhancedProgressiveUNet, EikonalProgressiveUNet
from teacher_student import TrainableTeacherPhaseBackgroundUNet
from training import load_feature, load_statistics, model_prediction, target_to_vs


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPOSITORY_ROOT / "configs" / "proposed_v68.yaml"


def read_model_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    return config["model"]


def build_surface_context(surface_z, output_shape):
    nz, nx = map(int, output_shape)
    surface_z = np.asarray(surface_z, dtype=np.float32).reshape(-1)
    if surface_z.size != nx:
        surface_z = np.interp(
            np.linspace(0.0, 1.0, nx),
            np.linspace(0.0, 1.0, surface_z.size),
            surface_z,
        ).astype(np.float32)
    surface_z = np.clip(surface_z, 0.0, float(nz))
    rows = np.arange(nz, dtype=np.float32)[:, None]
    solid = rows >= surface_z[None, :]
    signed_depth = (rows - surface_z[None, :]) / max(float(nz - 1), 1.0)
    context = np.stack((np.clip(signed_depth, -1.0, 1.0), solid.astype(np.float32)))
    return surface_z, context.astype(np.float32), solid


def create_model(in_channels, output_shape, source_count, frequency_count, config):
    student = EikonalProgressiveUNet(
        in_channels,
        output_shape,
        source_count=source_count,
        frequency_count=frequency_count,
        travel_time_scale_s=config["travel_time_scale_s"],
        dropout=config["dropout"],
    )
    teacher = EnhancedProgressiveUNet(
        in_channels, output_shape, dropout=config["dropout"]
    )
    return TrainableTeacherPhaseBackgroundUNet(
        student,
        teacher,
        in_channels,
        maximum_log_correction=config["maximum_log_correction"],
    )


def predict(model, features, context, statistics, solid, device):
    observations = torch.from_numpy(np.transpose(features, (2, 0, 1))[None]).float().to(device)
    surface = torch.from_numpy(context[None]).float().to(device)
    model.eval()
    with torch.inference_mode():
        normalized_output = model_prediction(model(observations, surface))
        velocity = target_to_vs(normalized_output, statistics)[0, 0]
    velocity = velocity.cpu().numpy().astype(np.float32)
    return np.where(solid, velocity, 0.0).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-file", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--normalization", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--clip-sigma", type=float, default=5.0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    for path in (args.feature_file, args.checkpoint, args.normalization, args.config):
        if not path.is_file():
            raise FileNotFoundError(path)

    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    features = load_feature(args.feature_file)
    statistics = load_statistics(args.normalization)
    with np.load(args.feature_file, allow_pickle=False) as data:
        required = {"surface_z", "propagation_time_s", "frequency_hz"}
        missing = required.difference(data.files)
        if missing:
            raise KeyError(f"Feature file is missing required arrays: {sorted(missing)}")
        surface_input = np.asarray(data["surface_z"], dtype=np.float32)
        source_count = int(np.asarray(data["propagation_time_s"]).shape[0])
        frequency_count = int(np.asarray(data["frequency_hz"]).size)
    if features.shape[-1] != statistics["input_mean"].size:
        raise ValueError("Feature-channel count does not match normalization statistics")

    surface_z, context, solid = build_surface_context(
        surface_input, statistics["output_shape"]
    )
    normalized = (
        features - statistics["input_mean"][None, None, :]
    ) / statistics["input_std"][None, None, :]
    clipped = np.clip(normalized, -args.clip_sigma, args.clip_sigma).astype(np.float32)

    model = create_model(
        features.shape[-1],
        statistics["output_shape"],
        source_count,
        frequency_count,
        read_model_config(args.config),
    ).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint.get("model_state", checkpoint), strict=True)
    velocity = predict(model, clipped, context, statistics, solid, device)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output_dir / "proposed_prediction.npz",
        vs_model=velocity,
        surface_z=surface_z,
        solid_mask=solid,
        checkpoint=np.asarray(str(args.checkpoint)),
    )
    savemat(
        args.output_dir / "proposed_prediction.mat",
        {"vs_model": velocity, "surface_z": surface_z, "solid_mask": solid},
    )
    shown = np.ma.masked_where(~solid, velocity)
    fig, axis = plt.subplots(figsize=(8.2, 4.4))
    image = axis.imshow(shown, origin="upper", cmap="turbo", aspect="auto")
    axis.set_xlabel("Distance (m)")
    axis.set_ylabel("Depth (m)")
    colorbar = fig.colorbar(image, ax=axis)
    colorbar.set_label("Shear-wave velocity (m/s)")
    fig.tight_layout()
    fig.savefig(args.output_dir / "proposed_prediction.png", dpi=300)
    plt.close(fig)
    print(f"Prediction written to: {args.output_dir}")


if __name__ == "__main__":
    main()
