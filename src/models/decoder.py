
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class SegmentationDecoder(nn.Module):

    def __init__(self, num_classes=7):
        super().__init__()

        self.conv4 = ConvBlock(1280, 256)
        self.conv3 = ConvBlock(256 + 96, 128)
        self.conv2 = ConvBlock(128 + 32, 64)
        self.conv1 = ConvBlock(64 + 24, 32)

        self.classifier = nn.Conv2d(
            32, num_classes, kernel_size=1
        )

    def forward_features(self, features):

        f1, f2, f3, f4 = features

        x = self.conv4(f4)

        x = F.interpolate(
            x, size=f3.shape[2:],
            mode="bilinear", align_corners=False
        )
        x = self.conv3(torch.cat([x, f3], dim=1))

        x = F.interpolate(
            x, size=f2.shape[2:],
            mode="bilinear", align_corners=False
        )
        x = self.conv2(torch.cat([x, f2], dim=1))

        x = F.interpolate(
            x, size=f1.shape[2:],
            mode="bilinear", align_corners=False
        )
        x = self.conv1(torch.cat([x, f1], dim=1))

        return x

    def forward(self, features):

        decoder_features = self.forward_features(features)

        x = F.interpolate(
            decoder_features,
            scale_factor=4,
            mode="bilinear",
            align_corners=False
        )

        return self.classifier(x)
