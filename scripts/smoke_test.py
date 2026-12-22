"""Minimal import, construction and forward-pass test without research data."""

from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from models import EnhancedProgressiveUNet, EikonalProgressiveUNet  # noqa: E402
from teacher_student import TrainableTeacherPhaseBackgroundUNet  # noqa: E402


def main():
    in_channels = 40
    output_shape = (140, 280)
    student = EikonalProgressiveUNet(
        in_channels,
        output_shape,
        source_count=7,
        frequency_count=6,
        travel_time_scale_s=2.5,
        dropout=0.18,
    )
    teacher = EnhancedProgressiveUNet(in_channels, output_shape, dropout=0.18)
    model = TrainableTeacherPhaseBackgroundUNet(
        student, teacher, in_channels, maximum_log_correction=0.02
    ).eval()
    observations = torch.zeros(1, in_channels, 7, 7)
    surface_context = torch.zeros(1, 2, *output_shape)
    surface_context[:, 1] = 1.0
    with torch.inference_mode():
        output = model(observations, surface_context)
    assert output["velocity"].shape == (1, 1, *output_shape)
    assert output["background"].shape == (1, 1, *output_shape)
    assert output["anomaly"].shape == (1, 1, *output_shape)
    assert output["travel_time_fields"].shape == (1, 7, 6, *output_shape)
    assert output["rayleigh_factors"].shape == (6,)
    assert output["teacher_velocity"].shape == (1, 1, *output_shape)
    print("Smoke test passed: imports, model construction, and forward shapes are valid.")


if __name__ == "__main__":
    main()
