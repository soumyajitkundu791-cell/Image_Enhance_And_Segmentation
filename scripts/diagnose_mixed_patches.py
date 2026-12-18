
import sys
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.deepglobe_dataset import DeepGlobeDataset
from src.datasets.degradation import SyntheticDegradation
from src.models.da_bpsnet import DA_BPSNet


CLASS_NAMES = [
    "Urban", "Agriculture", "Rangeland",
    "Forest", "Water", "Barren", "Unknown"
]

NUM_CLASSES = 7
EVAL_SEED = 12345
BATCH_SIZE = 1

MANIFEST = (
    r"D:\DeepGlobe\patches\all_patches"
    r"\mixed_class_diagnostic_manifest.csv"
)

CHECKPOINTS = {
    "baseline": PROJECT_ROOT / "checkpoints" / "best_model.pth",
    "balanced": (
        PROJECT_ROOT / "checkpoints"
        / "balanced_experiment" / "best_model.pth"
    ),
    "pixel_balanced": (
        PROJECT_ROOT / "checkpoints"
        / "pixel_balanced_experiment" / "best_model.pth"
    )
}

OUTPUT_DIR = (
    PROJECT_ROOT / "outputs" / "metrics"
    / "mixed_patch_diagnostic"
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def calculate_metrics(matrix):

    matrix = matrix.astype(np.float64)

    tp = np.diag(matrix)
    actual = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)

    union = actual + predicted - tp

    iou = np.divide(
        tp, union,
        out=np.zeros_like(tp),
        where=union != 0
    )

    f1 = np.divide(
        2 * tp,
        actual + predicted,
        out=np.zeros_like(tp),
        where=(actual + predicted) != 0
    )

    oa = tp.sum() / matrix.sum()

    return iou, f1, oa


def calculate_boundary_metrics(predictions, masks):

    pred_boundary = torch.zeros_like(
        predictions, dtype=torch.bool
    )

    true_boundary = torch.zeros_like(
        masks, dtype=torch.bool
    )

    pred_horizontal = (
        predictions[:, :, 1:] != predictions[:, :, :-1]
    )

    true_horizontal = (
        masks[:, :, 1:] != masks[:, :, :-1]
    )

    pred_boundary[:, :, 1:] |= pred_horizontal
    pred_boundary[:, :, :-1] |= pred_horizontal

    true_boundary[:, :, 1:] |= true_horizontal
    true_boundary[:, :, :-1] |= true_horizontal

    pred_vertical = (
        predictions[:, 1:, :] != predictions[:, :-1, :]
    )

    true_vertical = (
        masks[:, 1:, :] != masks[:, :-1, :]
    )

    pred_boundary[:, 1:, :] |= pred_vertical
    pred_boundary[:, :-1, :] |= pred_vertical

    true_boundary[:, 1:, :] |= true_vertical
    true_boundary[:, :-1, :] |= true_vertical

    tp = (pred_boundary & true_boundary).sum().item()
    fp = (pred_boundary & ~true_boundary).sum().item()
    fn = (~pred_boundary & true_boundary).sum().item()

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return precision, recall, f1


def evaluate_model(
    checkpoint_path,
    loader,
    device,
    degradation=None
):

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

    matrix = np.zeros(
        (NUM_CLASSES, NUM_CLASSES),
        dtype=np.int64
    )

    boundary_tp = 0
    boundary_fp = 0
    boundary_fn = 0

    actual_pixels = np.zeros(NUM_CLASSES, dtype=np.int64)
    predicted_pixels = np.zeros(NUM_CLASSES, dtype=np.int64)

    set_seed(EVAL_SEED)

    with torch.inference_mode():

        for images, masks in loader:

            images = images.to(device)
            masks = masks.to(device)

            if degradation is not None:
                images = degradation(images)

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

            matrix += batch_matrix.cpu().numpy()

            actual_pixels += torch.bincount(
                masks.reshape(-1),
                minlength=NUM_CLASSES
            ).cpu().numpy()

            predicted_pixels += torch.bincount(
                predictions.reshape(-1),
                minlength=NUM_CLASSES
            ).cpu().numpy()

            pred_boundary = torch.zeros_like(
                predictions, dtype=torch.bool
            )
            true_boundary = torch.zeros_like(
                masks, dtype=torch.bool
            )

            ph = predictions[:, :, 1:] != predictions[:, :, :-1]
            th = masks[:, :, 1:] != masks[:, :, :-1]

            pred_boundary[:, :, 1:] |= ph
            pred_boundary[:, :, :-1] |= ph

            true_boundary[:, :, 1:] |= th
            true_boundary[:, :, :-1] |= th

            pv = predictions[:, 1:, :] != predictions[:, :-1, :]
            tv = masks[:, 1:, :] != masks[:, :-1, :]

            pred_boundary[:, 1:, :] |= pv
            pred_boundary[:, :-1, :] |= pv

            true_boundary[:, 1:, :] |= tv
            true_boundary[:, :-1, :] |= tv

            boundary_tp += (pred_boundary & true_boundary).sum().item()
            boundary_fp += (pred_boundary & ~true_boundary).sum().item()
            boundary_fn += (~pred_boundary & true_boundary).sum().item()

    iou, f1, oa = calculate_metrics(matrix)

    precision = (
        boundary_tp / (boundary_tp + boundary_fp)
        if boundary_tp + boundary_fp else 0.0
    )

    recall = (
        boundary_tp / (boundary_tp + boundary_fn)
        if boundary_tp + boundary_fn else 0.0
    )

    boundary_f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    result = {
        "iou": iou,
        "f1": f1,
        "oa": oa,
        "mean_iou": iou.mean(),
        "mean_f1": f1.mean(),
        "matrix": matrix,
        "actual_pixels": actual_pixels,
        "predicted_pixels": predicted_pixels,
        "boundary_precision": precision,
        "boundary_recall": recall,
        "boundary_f1": boundary_f1,
        "epoch": checkpoint["epoch"]
    }

    del model, checkpoint

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return result


def print_result(model_name, condition, result):

    print(f"\n========== {model_name.upper()} | {condition.upper()} ==========")
    print("Checkpoint epoch:", result["epoch"])

    print("\nClass-wise metrics:")

    for i, name in enumerate(CLASS_NAMES):

        actual = result["actual_pixels"][i]
        predicted = result["predicted_pixels"][i]

        total = result["actual_pixels"].sum()

        print(
            f"{name:12s} | "
            f"IoU={result['iou'][i]:.4f} | "
            f"F1={result['f1'][i]:.4f} | "
            f"Actual={100 * actual / total:.3f}% | "
            f"Predicted={100 * predicted / total:.3f}%"
        )

    print("\nOverall Accuracy:", f"{result['oa']:.4f}")
    print("Mean IoU:", f"{result['mean_iou']:.4f}")
    print("Mean F1:", f"{result['mean_f1']:.4f}")

    print("\nBoundary metrics:")
    print("Precision:", f"{result['boundary_precision']:.4f}")
    print("Recall:   ", f"{result['boundary_recall']:.4f}")
    print("F1:       ", f"{result['boundary_f1']:.4f}")


def main():

    print("========== MIXED PATCH DIAGNOSTIC ==========")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    if not Path(MANIFEST).exists():
        raise FileNotFoundError(MANIFEST)

    for name, path in CHECKPOINTS.items():

        if not path.exists():
            raise FileNotFoundError(
                f"{name} checkpoint not found: {path}"
            )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    dataset = DeepGlobeDataset(
        MANIFEST,
        augment=False
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    print("Diagnostic patches:", len(dataset))

    degradation = SyntheticDegradation().to(device)

    all_results = {}

    for model_name, checkpoint_path in CHECKPOINTS.items():

        all_results[model_name] = {}

        for condition in ["clean", "degraded"]:

            print(
                f"\nEvaluating {model_name} - {condition}"
            )

            current_degradation = (
                degradation if condition == "degraded"
                else None
            )

            result = evaluate_model(
                checkpoint_path,
                loader,
                device,
                degradation=current_degradation
            )

            all_results[model_name][condition] = result

            print_result(model_name, condition, result)

    save_data = {}

    for model_name, conditions in all_results.items():

        for condition, result in conditions.items():

            prefix = f"{model_name}_{condition}"

            for key, value in result.items():
                save_data[f"{prefix}_{key}"] = value

    output_path = OUTPUT_DIR / "mixed_patch_results.npz"

    np.savez(output_path, **save_data)

    print("\nSaved:", output_path)
    print("\nMIXED PATCH DIAGNOSTIC COMPLETE")


if __name__ == "__main__":
    main()
