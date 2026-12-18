
import sys
from pathlib import Path

import torch
import numpy as np
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.deepglobe_dataset import DeepGlobeDataset
from src.datasets.degradation import SyntheticDegradation
from src.models.da_bpsnet import DA_BPSNet
from src.losses.combined_loss import DABPSNetLoss


MANIFEST = (
    r"D:\DeepGlobe\patches\all_patches\train_patch_manifest.csv"
)

CHECKPOINT = (
    PROJECT_ROOT
    / "checkpoints"
    / "pixel_balanced_experiment"
    / "best_model.pth"
)

CLASS_NAMES = [
    "Urban", "Agriculture", "Rangeland",
    "Forest", "Water", "Barren", "Unknown"
]

NUM_CLASSES = 7


def get_gradient_norm(module):

    squared_norm = 0.0
    parameter_count = 0

    for parameter in module.parameters():

        if parameter.grad is not None:

            grad_norm = parameter.grad.detach().float().norm(2).item()

            squared_norm += grad_norm ** 2
            parameter_count += parameter.numel()

    return squared_norm ** 0.5, parameter_count


def main():

    print("========== MODEL GRADIENT DIAGNOSTIC ==========")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    if not CHECKPOINT.exists():
        raise FileNotFoundError(CHECKPOINT)

    dataset = DeepGlobeDataset(
        MANIFEST,
        augment=False
    )

    # Fixed reproducible training sample
    rng = np.random.default_rng(42)

    indices = rng.choice(
        len(dataset),
        size=1,
        replace=False
    ).tolist()

    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=1,
        shuffle=False,
        num_workers=0
    )

    clean_images, masks = next(iter(loader))

    clean_images = clean_images.to(device)
    masks = masks.to(device)

    print("Input shape:", tuple(clean_images.shape))
    print("Mask shape:", tuple(masks.shape))

    model = DA_BPSNet(
        num_classes=NUM_CLASSES,
        pretrained=False
    ).to(device)

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.train()
    model.zero_grad(set_to_none=True)

    degradation = SyntheticDegradation().to(device)

    # Fix degradation randomness for reproducibility
    torch.manual_seed(12345)

    degraded_images = degradation(clean_images)

    # Forward pass
    outputs = model(degraded_images)

    enhanced = outputs["enhanced"]
    correction = enhanced - degraded_images

    # Output statistics
    print("\n========== ENHANCEMENT DIAGNOSTIC ==========")

    print(
        "Correction mean absolute:",
        correction.abs().mean().item()
    )

    print(
        "Correction maximum absolute:",
        correction.abs().max().item()
    )

    print(
        "Enhanced min:",
        enhanced.min().item()
    )

    print(
        "Enhanced max:",
        enhanced.max().item()
    )

    saturation = (
        (enhanced <= 0.0001) |
        (enhanced >= 0.9999)
    ).float().mean() * 100

    print(
        "Clamp saturation:",
        saturation.item(),
        "%"
    )

    # Boundary distribution
    from src.losses.boundary_targets import generate_boundary_targets

    boundary_targets = generate_boundary_targets(masks)

    boundary_ratio = boundary_targets.float().mean() * 100

    boundary_predictions = (
        torch.sigmoid(outputs["boundary"]) >= 0.5
    )

    predicted_boundary_ratio = (
        boundary_predictions.float().mean() * 100
    )

    print("\n========== BOUNDARY DIAGNOSTIC ==========")

    print(
        "Actual boundary pixels:",
        boundary_ratio.item(),
        "%"
    )

    print(
        "Predicted boundary pixels:",
        predicted_boundary_ratio.item(),
        "%"
    )

    # Class prediction distribution
    predictions = outputs["segmentation"].argmax(dim=1)

    print("\n========== SEGMENTATION DISTRIBUTION ==========")

    total_pixels = predictions.numel()

    for class_id, class_name in enumerate(CLASS_NAMES):

        actual_ratio = (
            (masks == class_id).sum().item()
            / total_pixels * 100
        )

        predicted_ratio = (
            (predictions == class_id).sum().item()
            / total_pixels * 100
        )

        print(
            f"{class_name:12s} | "
            f"Actual: {actual_ratio:8.3f}% | "
            f"Predicted: {predicted_ratio:8.3f}%"
        )

    # Loss and backward pass
    class_weights_path = (
        PROJECT_ROOT
        / "outputs"
        / "metrics"
        / "class_weights.npy"
    )

    class_weights = np.load(class_weights_path)

    criterion = DABPSNetLoss(
        class_weights=class_weights,
        dice_weight=1.0,
        restoration_weight=1.0,
        boundary_weight=0.5
    ).to(device)

    losses = criterion(
        outputs,
        clean_images,
        masks
    )

    print("\n========== LOSS VALUES ==========")

    for key, value in losses.items():
        print(f"{key:18s}: {value.detach().item():.6f}")

    losses["total"].backward()

    # Gradient norms
    print("\n========== GRADIENT DIAGNOSTIC ==========")

    modules = {
        "Enhancement": model.enhancement,
        "Encoder": model.encoder,
        "Decoder": model.decoder,
        "Boundary Head": model.boundary_head
    }

    for name, module in modules.items():

        grad_norm, parameter_count = get_gradient_norm(module)

        print(
            f"{name:18s} | "
            f"Gradient norm: {grad_norm:.8f} | "
            f"Parameters: {parameter_count:,}"
        )

    print("\nDIAGNOSTIC COMPLETE")


if __name__ == "__main__":
    main()
