"""Phase-background wrapper with supervised teacher pretraining and later freezing."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class TrainableTeacherPhaseBackgroundUNet(nn.Module):
    """Use gradients for a trainable teacher and no-grad inference after it is frozen."""

    def __init__(self, student, teacher, in_channels, maximum_log_correction=0.02):
        super().__init__()
        self.student = student
        self.teacher = teacher
        self.maximum_log_correction = float(maximum_log_correction)
        self.background_correction_head = nn.Sequential(
            nn.Conv2d(in_channels + 2, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 1, 1),
        )
        nn.init.zeros_(self.background_correction_head[-1].weight)
        nn.init.zeros_(self.background_correction_head[-1].bias)

    def forward(self, observations, surface_context):
        output = self.student(observations, surface_context)
        small_surface = F.interpolate(
            surface_context,
            size=observations.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        correction = self.background_correction_head(
            torch.cat((observations, small_surface), dim=1)
        )
        correction = F.interpolate(
            correction,
            size=output["velocity"].shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        correction = self.maximum_log_correction * torch.tanh(correction)
        output["background"] = output["background"] + correction
        output["velocity"] = output["velocity"] + correction
        output["background_correction"] = correction

        teacher_trainable = torch.is_grad_enabled() and any(
            parameter.requires_grad for parameter in self.teacher.parameters()
        )
        if teacher_trainable:
            teacher_output = self.teacher(observations, surface_context)
        else:
            self.teacher.eval()
            with torch.no_grad():
                teacher_output = self.teacher(observations, surface_context)

        output["teacher_velocity"] = teacher_output["velocity"]
        output["teacher_output"] = teacher_output
        return output
