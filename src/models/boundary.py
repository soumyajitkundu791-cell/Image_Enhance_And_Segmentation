
import torch
import torch.nn as nn
import torch.nn.functional as F


class BoundaryHead(nn.Module):

    def __init__(self, in_channels=32):
        super().__init__()

        self.boundary_block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                32,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                32,
                16,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                16,
                1,
                kernel_size=1
            )
        )

    def forward(self, feature, output_size=(256, 256)):

        boundary_logits = self.boundary_block(feature)

        boundary_logits = F.interpolate(
            boundary_logits,
            size=output_size,
            mode="bilinear",
            align_corners=False
        )

        return boundary_logits
