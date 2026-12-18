
import sys
from pathlib import Path
import numpy as np

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.losses.combined_loss import DABPSNetLoss

class_weights = np.load(PROJECT_ROOT / "outputs" / "metrics" / "class_weights.npy")

def main():
    print("========== COMPLETE LOSS TEST ==========")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)

    batch_size = 2
    num_classes = 7
    height = 256
    width = 256

    clean_images = torch.rand(
        batch_size, 3, height, width,
        device=device
    )

    enhanced_images = (
        clean_images + torch.randn_like(clean_images) * 0.02
    ).clamp(0, 1).detach().requires_grad_(True)

    outputs = {
        "enhanced": enhanced_images,
        "segmentation": torch.randn(
            batch_size, num_classes, height, width,
            device=device,
            requires_grad=True
        ),
        "boundary": torch.randn(
            batch_size, 1, height, width,
            device=device,
            requires_grad=True
        )
    }

    masks = torch.randint(
        0, num_classes,
        (batch_size, height, width),
        device=device
    )

    # criterion = DABPSNetLoss().to(device)
    criterion = DABPSNetLoss(class_weights=class_weights).to(device)

    losses = criterion(outputs, clean_images, masks)

    print("\nLoss values:")
    for name, value in losses.items():
        print(f"{name}: {value.item():.6f}")
        assert torch.isfinite(value).all()

    losses["total"].backward()

    for key in ["enhanced", "segmentation", "boundary"]:
        assert outputs[key].grad is not None
        print(f"{key.capitalize()} gradients: PASS")

    print("\nCOMPLETE LOSS TEST PASS")

    # Verify Dice loss when only one class exists in the target.
    test_logits = torch.zeros(
        1, 7, 16, 16,
        device=device,
        requires_grad=True
    )

    test_targets = torch.ones(
        1, 16, 16,
        dtype=torch.long,
        device=device
    )

    test_loss = criterion.segmentation_loss(
        test_logits,
        test_targets
    )

    test_loss["total"].backward()

    assert torch.isfinite(test_loss["total"])
    assert torch.isfinite(test_logits.grad).all()

    print("\nAbsent-class Dice test: PASS")
    print("Single-class segmentation loss:", test_loss["total"].item())




if __name__ == "__main__":
    main()
