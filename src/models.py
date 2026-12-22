"""Neural-network components for the proposed slope Vs inversion framework."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0):
        super().__init__()
        groups = 8 if out_channels >= 8 else 1
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.GroupNorm(groups, out_channels),
            nn.GELU(),
            nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(groups, out_channels),
        )
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1)
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.block(values) + self.skip(values))


class ProgressiveStage(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0):
        super().__init__()
        self.refine = nn.Sequential(
            ResidualBlock(in_channels + 2, out_channels, dropout),
            ResidualBlock(out_channels, out_channels, dropout),
        )

    def forward(
        self,
        values: torch.Tensor,
        surface_context: torch.Tensor,
        output_size: tuple[int, int],
    ) -> torch.Tensor:
        values = F.interpolate(values, size=output_size, mode="bilinear", align_corners=False)
        surface = F.interpolate(
            surface_context, size=output_size, mode="bilinear", align_corners=False
        )
        return self.refine(torch.cat((values, surface), dim=1))


class _ProgressiveVelocityBackbone(nn.Module):
    """Shared progressive encoder-decoder used by student and teacher."""

    def __init__(self, in_channels: int, output_shape: tuple[int, int], dropout: float):
        super().__init__()
        self.output_shape = tuple(output_shape)
        self.encoder1 = ResidualBlock(in_channels, 64, dropout)
        self.encoder2 = ResidualBlock(64, 128, dropout)
        self.bottleneck = nn.Sequential(
            ResidualBlock(128, 224, dropout),
            ResidualBlock(224, 224, dropout),
        )
        self.pool = nn.MaxPool2d(2)
        self.seed_fusion = ResidualBlock(224 + 128 + 64 + 2, 224, dropout)
        self.stage1 = ProgressiveStage(224, 192, dropout)
        self.stage2 = ProgressiveStage(192, 144, dropout)
        self.stage3 = ProgressiveStage(144, 112, dropout)
        self.stage4 = ProgressiveStage(112, 80, dropout * 0.5)
        self.full_resolution_refinement = nn.Sequential(
            ResidualBlock(80, 80, dropout * 0.5),
            ResidualBlock(80, 56, 0.0),
        )
        self.background_head = nn.Sequential(
            nn.Conv2d(56, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 1, 1),
        )
        self.anomaly_head = nn.Sequential(
            nn.Conv2d(56, 48, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(48, 24, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(24, 1, 1),
        )
        nn.init.constant_(self.anomaly_head[-1].bias, -4.0)

    def decode_features(
        self, observations: torch.Tensor, surface_context: torch.Tensor
    ) -> torch.Tensor:
        skip1 = self.encoder1(observations)
        skip2 = self.encoder2(self.pool(skip1))
        bottleneck = self.bottleneck(self.pool(skip2))
        seed_size = (9, 18)
        seed = torch.cat(
            (
                F.interpolate(bottleneck, size=seed_size, mode="bilinear", align_corners=False),
                F.interpolate(skip2, size=seed_size, mode="bilinear", align_corners=False),
                F.interpolate(skip1, size=seed_size, mode="bilinear", align_corners=False),
                F.interpolate(surface_context, size=seed_size, mode="bilinear", align_corners=False),
            ),
            dim=1,
        )
        values = self.seed_fusion(seed)
        values = self.stage1(values, surface_context, (18, 35))
        values = self.stage2(values, surface_context, (35, 70))
        values = self.stage3(values, surface_context, (70, 140))
        values = self.stage4(values, surface_context, self.output_shape)
        return self.full_resolution_refinement(values)

    def velocity_outputs(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        background = self.background_head(features)
        anomaly = -0.5 * torch.sigmoid(self.anomaly_head(features))
        return {
            "velocity": background + anomaly,
            "background": background,
            "anomaly": anomaly,
        }


class EnhancedProgressiveUNet(_ProgressiveVelocityBackbone):
    """Teacher network with velocity, background and anomaly outputs."""

    def __init__(self, in_channels, output_shape, dropout=0.1):
        super().__init__(in_channels, output_shape, dropout)

    def forward(self, observations, surface_context):
        return self.velocity_outputs(self.decode_features(observations, surface_context))


class EikonalProgressiveUNet(_ProgressiveVelocityBackbone):
    """Student network with velocity and source-frequency travel-time fields."""

    def __init__(
        self,
        in_channels,
        output_shape,
        source_count=7,
        frequency_count=6,
        travel_time_scale_s=2.5,
        dropout=0.1,
    ):
        super().__init__(in_channels, output_shape, dropout)
        self.source_count = int(source_count)
        self.frequency_count = int(frequency_count)
        self.travel_time_scale_s = float(travel_time_scale_s)
        self.travel_time_head = nn.Sequential(
            nn.Conv2d(56, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, self.source_count * self.frequency_count, 1),
        )
        nn.init.constant_(self.travel_time_head[-1].bias, -1.5)
        initial_factor = (0.92 - 0.70) / 0.30
        initial_logit = math.log(initial_factor / (1.0 - initial_factor))
        self.rayleigh_factor_logits = nn.Parameter(
            torch.full((self.frequency_count,), initial_logit)
        )

    def forward(self, observations, surface_context):
        features = self.decode_features(observations, surface_context)
        output = self.velocity_outputs(features)
        raw_time = self.travel_time_head(features)
        travel_time_fields = F.softplus(raw_time) * self.travel_time_scale_s
        output["travel_time_fields"] = travel_time_fields.reshape(
            observations.shape[0],
            self.source_count,
            self.frequency_count,
            *self.output_shape,
        )
        output["rayleigh_factors"] = 0.70 + 0.30 * torch.sigmoid(
            self.rayleigh_factor_logits
        )
        return output
