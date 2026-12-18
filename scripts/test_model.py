
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.da_bpsnet import DA_BPSNet


def main():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = DA_BPSNet(
        num_classes=7,
        pretrained=True
    ).to(device)

    model.eval()

    images = torch.rand(
        2, 3, 256, 256,
        device=device
    )

    with torch.no_grad():
        outputs = model(images)

    print("========== DA-BPSNet TEST ==========")
    print("Device:", device)
    print("Input:", images.shape)
    print("Enhanced:", outputs["enhanced"].shape)
    print("Segmentation:", outputs["segmentation"].shape)
    print("Boundary:", outputs["boundary"].shape)

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    trainable_params = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print("Total parameters:", total_params)
    print("Trainable parameters:", trainable_params)

    print("Enhanced range:",
          outputs["enhanced"].min().item(),
          outputs["enhanced"].max().item())

    print("\nDA-BPSNet TEST COMPLETE")


if __name__ == "__main__":
    main()
