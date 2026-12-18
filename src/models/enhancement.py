
import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """Lightweight residual feature block."""

    def __init__(self, channels=32):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                channels, channels,
                kernel_size=3, padding=1, bias=False
            ),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                channels, channels,
                kernel_size=3, padding=1, bias=False
            ),
            nn.BatchNorm2d(channels),
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(x + self.block(x))


class ResidualEnhancementModule(nn.Module):
    """
    Learns a residual correction for the input image.

    Input and output:
        [B, 3, H, W]
    """

    def __init__(self, channels=32, num_blocks=3):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(3, channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        self.residual_blocks = nn.Sequential(
            *[
                ResidualBlock(channels)
                for _ in range(num_blocks)
            ]
        )

        self.output_layer = nn.Conv2d(
            channels, 3,
            kernel_size=3,
            padding=1
        )

        # Start as identity mapping: initially predicts zero correction.
        nn.init.zeros_(self.output_layer.weight)
        nn.init.zeros_(self.output_layer.bias)

    def forward(self, x):
        features = self.stem(x)
        features = self.residual_blocks(features)

        correction = self.output_layer(features)

        enhanced = x + correction

        return enhanced
