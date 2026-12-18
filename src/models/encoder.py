
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights


class MobileNetV2Encoder(nn.Module):

    def __init__(self, pretrained=True):
        super().__init__()

        weights = (
            MobileNet_V2_Weights.DEFAULT
            if pretrained else None
        )

        backbone = mobilenet_v2(weights=weights)

        self.features = backbone.features

        # Multi-scale feature channels
        self.out_channels = [24, 32, 96, 1280]

    def forward(self, x):

        features = []

        for index, layer in enumerate(self.features):

            x = layer(x)

            if index in [3, 6, 13, 18]:
                features.append(x)

        return features
