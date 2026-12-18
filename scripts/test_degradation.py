
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.degradation import SyntheticDegradation


def main():
    print("========== DEGRADATION TEST ==========")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)

    clean_images = torch.rand(
        2, 3, 256, 256,
        device=device
    )

    degradation = SyntheticDegradation().to(device)

    degraded_images = degradation(clean_images)

    print("Clean shape:", clean_images.shape)
    print("Degraded shape:", degraded_images.shape)

    print(
        "Clean range:",
        clean_images.min().item(),
        clean_images.max().item()
    )

    print(
        "Degraded range:",
        degraded_images.min().item(),
        degraded_images.max().item()
    )

    difference = torch.mean(
        torch.abs(clean_images - degraded_images)
    )

    print("Mean absolute difference:", difference.item())

    assert clean_images.shape == degraded_images.shape
    assert degraded_images.min() >= 0
    assert degraded_images.max() <= 1
    assert difference > 0

    print("\nDEGRADATION TEST PASS")


if __name__ == "__main__":
    main()
