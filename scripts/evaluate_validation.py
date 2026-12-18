
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.deepglobe_dataset import DeepGlobeDataset
from src.models.da_bpsnet import DA_BPSNet


CLASS_NAMES = [
    "Urban",
    "Agriculture",
    "Rangeland",
    "Forest",
    "Water",
    "Barren",
    "Unknown"
]

NUM_CLASSES = 7
BATCH_SIZE = 1


def calculate_metrics(confusion_matrix):

    matrix = confusion_matrix.astype(np.float64)

    true_positive = np.diag(matrix)
    actual = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)

    union = actual + predicted - true_positive

    iou = np.divide(
        true_positive,
        union,
        out=np.zeros_like(true_positive),
        where=union != 0
    )

    f1 = np.divide(
        2 * true_positive,
        actual + predicted,
        out=np.zeros_like(true_positive),
        where=(actual + predicted) != 0
    )

    accuracy = (
        true_positive.sum() / matrix.sum()
        if matrix.sum() > 0 else 0.0
    )

    return iou, f1, accuracy


def main():

    print("========== VALIDATION EVALUATION ==========")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    manifest_path = (
        r"D:\DeepGlobe\patches\all_patches\validation_patch_manifest.csv"
    )

    checkpoint_path = (
        PROJECT_ROOT / "checkpoints" / "best_model.pth"
    )

    output_dir = PROJECT_ROOT / "outputs" / "metrics"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not Path(manifest_path).exists():
        raise FileNotFoundError(manifest_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    dataset = DeepGlobeDataset(
        manifest_path,
        augment=False
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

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

    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Validation patches:", len(dataset))

    confusion_matrix = np.zeros(
        (NUM_CLASSES, NUM_CLASSES),
        dtype=np.int64
    )

    with torch.inference_mode():

        for images, masks in loader:

            images = images.to(
                device,
                non_blocking=True
            )

            masks = masks.to(
                device,
                non_blocking=True
            )

            outputs = model(images)

            predictions = torch.argmax(
                outputs["segmentation"],
                dim=1
            )

            encoded = (
                masks.reshape(-1) * NUM_CLASSES
                + predictions.reshape(-1)
            )

            batch_matrix = torch.bincount(
                encoded,
                minlength=NUM_CLASSES * NUM_CLASSES
            ).reshape(NUM_CLASSES, NUM_CLASSES)

            confusion_matrix += (
                batch_matrix.cpu().numpy()
            )

    iou, f1, accuracy = calculate_metrics(confusion_matrix)

    print("\n========== CONFUSION MATRIX ==========")
    print(confusion_matrix)

    print("\n========== PIXEL DISTRIBUTION ==========")

    total_pixels = confusion_matrix.sum()

    for index, name in enumerate(CLASS_NAMES):

        actual_pixels = confusion_matrix[index, :].sum()
        predicted_pixels = confusion_matrix[:, index].sum()

        actual_percent = 100 * actual_pixels / total_pixels
        predicted_percent = 100 * predicted_pixels / total_pixels

        print(
            f"{name:12s} | "
            f"Actual: {actual_percent:7.3f}% | "
            f"Predicted: {predicted_percent:7.3f}%"
        )

    mean_iou = np.mean(iou)
    mean_f1 = np.mean(f1)

    print("\n========== PER-CLASS RESULTS ==========")

    for index, name in enumerate(CLASS_NAMES):

        print(
            f"{name:12s} | "
            f"IoU: {iou[index]:.4f} | "
            f"F1: {f1[index]:.4f}"
        )

    print("\n========== OVERALL RESULTS ==========")

    print(f"Overall Accuracy: {accuracy:.4f}")
    print(f"Mean IoU:         {mean_iou:.4f}")
    print(f"Mean F1:          {mean_f1:.4f}")

    np.save(
        output_dir / "validation_confusion_matrix.npy",
        confusion_matrix
    )

    np.savez(
        output_dir / "validation_metrics.npz",
        iou=iou,
        f1=f1,
        accuracy=accuracy,
        mean_iou=mean_iou,
        mean_f1=mean_f1,
        confusion_matrix=confusion_matrix
    )

    print("\nSaved:")
    print(output_dir / "validation_confusion_matrix.npy")
    print(output_dir / "validation_metrics.npz")

    print("\nVALIDATION EVALUATION COMPLETE")


if __name__ == "__main__":
    main()
