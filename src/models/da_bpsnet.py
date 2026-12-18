
import torch
import torch.nn as nn

from src.models.enhancement import ResidualEnhancementModule
from src.models.encoder import MobileNetV2Encoder
from src.models.decoder import SegmentationDecoder
from src.models.boundary import BoundaryHead


class DA_BPSNet(nn.Module):

    def __init__(self, num_classes=7, pretrained=True):
        super().__init__()

        self.enhancement = ResidualEnhancementModule(
            channels=32,
            num_blocks=3
        )

        self.encoder = MobileNetV2Encoder(
            pretrained=pretrained
        )

        self.decoder = SegmentationDecoder(
            num_classes=num_classes
        )

        self.boundary_head = BoundaryHead(
            in_channels=32
        )

        # ImageNet normalization
        self.register_buffer(
            "mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )

        self.register_buffer(
            "std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def forward(self, image):

        # Input image must be in [0, 1]
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError(
                "Expected input shape [B, 3, H, W]"
            )

        # Image enhancement
        enhanced = self.enhancement(image)
        enhanced = torch.clamp(enhanced, 0.0, 1.0)

        # Normalize before pretrained encoder
        normalized = (enhanced - self.mean) / self.std

        # Multi-scale feature extraction
        encoder_features = self.encoder(normalized)

        # Decoder features
        decoder_features = self.decoder.forward_features(
            encoder_features
        )

        # Seven-class segmentation logits
        segmentation = self.decoder.classifier(
            nn.functional.interpolate(
                decoder_features,
                size=image.shape[2:],
                mode="bilinear",
                align_corners=False
            )
        )

        # Boundary prediction logits
        boundary = self.boundary_head(
            decoder_features,
            output_size=image.shape[2:]
        )

        return {
            "enhanced": enhanced,
            "segmentation": segmentation,
            "boundary": boundary
        }
