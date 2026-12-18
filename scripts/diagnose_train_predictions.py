
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.deepglobe_dataset import DeepGlobeDataset
from src.models.da_bpsnet import DA_BPSNet

CLASS_NAMES = [
    "Urban", "Agriculture", "Rangeland",
    "Forest", "Water", "Barren", "Unknown"
]

NUM_CLASSES = 7

EXPERIMENTS = {
    "baseline": PROJECT_ROOT / "checkpoints" / "best_model.pth",

    "balanced": (
        PROJECT_ROOT
        / "checkpoints"
        / "balanced_experiment"
        / "best_model.pth"
    ),

    "pixel_balanced": (
        PROJECT_ROOT
        / "checkpoints"
        / "pixel_balanced_experiment"
        / "best_model.pth"
    ),
}


def evaluate_model(checkpoint_path, loader, device):

    model = DA_BPSNet(
        num_classes=NUM_CLASSES,
        pretrained=False
    ).to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    confusion = np.zeros(
        (NUM_CLASSES, NUM_CLASSES),
        dtype=np.int64
    )

    with torch.inference_mode():

        for images, masks in loader:

            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)
            predictions = outputs["segmentation"].argmax(dim=1)

            encoded = (
                masks.reshape(-1) * NUM_CLASSES
                + predictions.reshape(-1)
            )

            batch_matrix = torch.bincount(
                encoded,
                minlength=NUM_CLASSES * NUM_CLASSES
            ).reshape(NUM_CLASSES, NUM_CLASSES)

            confusion += batch_matrix.cpu().numpy()

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return confusion


def print_results(name, confusion):

    total = confusion.sum()
    correct = np.trace(confusion)
    accuracy = correct / total

    print(f"\n{'=' * 65}")
    print(f"EXPERIMENT: {name.upper()}")
    print(f"{'=' * 65}")

    print(f"Training subset OA: {accuracy:.4f}")

    print("\nClass-wise results:")
    print(
        f"{'Class':12s} | {'Actual %':>10s} | "
        f"{'Predicted %':>12s} | {'IoU':>10s}"
    )
    print("-" * 58)

    for i, class_name in enumerate(CLASS_NAMES):

        actual = confusion[i, :].sum() / total * 100
        predicted = confusion[:, i].sum() / total * 100

        true_positive = confusion[i, i]
        false_positive = confusion[:, i].sum() - true_positive
        false_negative = confusion[i, :].sum() - true_positive

        denominator = (
            true_positive + false_positive + false_negative
        )

        iou = (
            true_positive / denominator
            if denominator > 0 else 0.0
        )

        print(
            f"{class_name:12s} | "
            f"{actual:9.3f}% | "
            f"{predicted:11.3f}% | "
            f"{iou:10.4f}"
        )

    print("\nConfusion matrix (actual rows, predicted columns):")
    print(confusion)


def main():

    print("========== TRAINING SUBSET DIAGNOSTIC ==========")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    manifest = (
        r"D:\DeepGlobe\patches\all_patches\train_patch_manifest.csv"
    )

    dataset = DeepGlobeDataset(
        manifest,
        augment=False
    )

    rng = np.random.default_rng(42)

    indices = rng.choice(
        len(dataset),
        size=min(512, len(dataset)),
        replace=False
    ).tolist()

    print("Total training patches:", len(dataset))
    print("Diagnostic patches:", len(indices))

    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    for experiment_name, checkpoint_path in EXPERIMENTS.items():

        if not checkpoint_path.exists():
            print(f"\nWARNING: Missing checkpoint: {checkpoint_path}")
            continue

        print(f"\nEvaluating: {experiment_name}")

        confusion = evaluate_model(
            checkpoint_path,
            loader,
            device
        )

        print_results(
            experiment_name,
            confusion
        )

    print("\n========== DIAGNOSTIC COMPLETE ==========")


if __name__ == "__main__":
    main()
