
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


# ---------------- CONFIGURATION ----------------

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
EVAL_SEED = 12345

MANIFEST = Path(
    r"D:\DeepGlobe\patches\all_patches\validation_patch_manifest.csv"
)

CHECKPOINTS = {
    "baseline": (
        PROJECT_ROOT / "checkpoints" / "best_model.pth"
    ),
    "balanced": (
        PROJECT_ROOT / "checkpoints"
        / "balanced_experiment" / "best_model.pth"
    ),
    "pixel_balanced": (
        PROJECT_ROOT / "checkpoints"
        / "pixel_balanced_experiment" / "best_model.pth"
    ),
    "extended": (
        PROJECT_ROOT / "checkpoints"
        / "extended_experiment" / "best_model.pth"
    )
}

OUTPUT_DIR = (
    PROJECT_ROOT / "outputs" / "metrics"
    / "validation_comparison"
)

OUTPUT_PATH = (
    OUTPUT_DIR / "four_model_comparison.npz"
)


# ---------------- REPRODUCIBILITY ----------------

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------- METRICS ----------------

def calculate_metrics(confusion_matrix):

    matrix = confusion_matrix.astype(np.float64)

    true_positive = np.diag(matrix)
    actual = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)

    union = actual + predicted - true_positive

    # Exclude classes absent from both ground truth and predictions.
    valid_iou = union > 0

    iou = np.divide(
        true_positive,
        union,
        out=np.zeros_like(true_positive),
        where=valid_iou
    )

    f1_denominator = actual + predicted

    valid_f1 = f1_denominator > 0

    f1 = np.divide(
        2 * true_positive,
        f1_denominator,
        out=np.zeros_like(true_positive),
        where=valid_f1
    )

    accuracy = (
        true_positive.sum() / matrix.sum()
        if matrix.sum() > 0 else 0.0
    )

    mean_iou = (
        iou[valid_iou].mean()
        if valid_iou.any() else 0.0
    )

    mean_f1 = (
        f1[valid_f1].mean()
        if valid_f1.any() else 0.0
    )

    return {
        "iou": iou,
        "f1": f1,
        "accuracy": accuracy,
        "mean_iou": mean_iou,
        "mean_f1": mean_f1,
        "actual_pixels": actual.astype(np.int64),
        "predicted_pixels": predicted.astype(np.int64)
    }


# ---------------- MODEL EVALUATION ----------------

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

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    confusion_matrix = np.zeros(
        (NUM_CLASSES, NUM_CLASSES),
        dtype=np.int64
    )

    # Reset RNG before each model evaluation.
    # This gives every model the same synthetic degradation sequence.
    set_seed(EVAL_SEED)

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

            if degradation is not None:
                images = degradation(images)

            outputs = model(images)

            predictions = outputs["segmentation"].argmax(dim=1)

            valid = (
                (masks >= 0) &
                (masks < NUM_CLASSES)
            )

            if not valid.all():
                raise ValueError(
                    "Ground-truth mask contains invalid class IDs."
                )

            encoded = (
                masks.reshape(-1) * NUM_CLASSES
                + predictions.reshape(-1)
            )

            batch_matrix = torch.bincount(
                encoded,
                minlength=NUM_CLASSES * NUM_CLASSES
            ).reshape(
                NUM_CLASSES,
                NUM_CLASSES
            )

            confusion_matrix += batch_matrix.cpu().numpy()

    metrics = calculate_metrics(confusion_matrix)

    result = {
        **metrics,
        "confusion_matrix": confusion_matrix,
        "epoch": checkpoint.get("epoch", -1)
    }

    del model
    del checkpoint

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return result


# ---------------- REPORTING ----------------

def print_results(model_name, condition, result):

    print(
        f"\n========== {model_name.upper()} | "
        f"{condition.upper()} =========="
    )

    print("Checkpoint epoch:", result["epoch"])

    print("\nPer-class metrics:")

    for index, name in enumerate(CLASS_NAMES):

        print(
            f"{name:12s} | "
            f"IoU: {result['iou'][index]:.4f} | "
            f"F1: {result['f1'][index]:.4f} | "
            f"Predicted: "
            f"{result['predicted_pixels'][index]:,}"
        )

    print("\nOverall Accuracy:", f"{result['accuracy']:.4f}")
    print("Mean IoU:        ", f"{result['mean_iou']:.4f}")
    print("Mean F1:         ", f"{result['mean_f1']:.4f}")

    total = result["confusion_matrix"].sum()

    print("\nPredicted pixel distribution:")

    for index, name in enumerate(CLASS_NAMES):

        predicted = result["predicted_pixels"][index]

        percentage = (
            100 * predicted / total
            if total > 0 else 0.0
        )

        print(f"{name:12s}: {percentage:.3f}%")


# ---------------- MAIN ----------------

def main():

    print(
        "========== FOUR-MODEL VALIDATION COMPARISON =========="
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    if not MANIFEST.exists():
        raise FileNotFoundError(MANIFEST)

    for name, path in CHECKPOINTS.items():

        if not path.exists():
            raise FileNotFoundError(
                f"{name} checkpoint not found: {path}"
            )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    dataset = DeepGlobeDataset(
        str(MANIFEST),
        augment=False
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    print("Validation patches:", len(dataset))

    degradation = SyntheticDegradation().to(device)

    all_results = {}

    for model_name, checkpoint_path in CHECKPOINTS.items():

        all_results[model_name] = {}

        for condition in ["clean", "degraded"]:

            print(
                f"\nEvaluating {model_name}: "
                f"{condition.upper()} INPUT"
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

            print_results(
                model_name,
                condition,
                result
            )

    # ---------------- SAVE RESULTS ----------------

    save_data = {
        "class_names": np.array(CLASS_NAMES),
        "validation_patch_count": np.array(len(dataset)),
        "evaluation_seed": np.array(EVAL_SEED)
    }

    for model_name in all_results:

        for condition in ["clean", "degraded"]:

            result = all_results[model_name][condition]

            prefix = f"{model_name}_{condition}"

            for key in [
                "iou",
                "f1",
                "accuracy",
                "mean_iou",
                "mean_f1",
                "confusion_matrix",
                "actual_pixels",
                "predicted_pixels",
                "epoch"
            ]:

                save_data[f"{prefix}_{key}"] = result[key]

    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"Output already exists: {OUTPUT_PATH}\n"
            "Rename the output file before running again."
        )

    np.savez(
        OUTPUT_PATH,
        **save_data
    )

    # ---------------- FINAL COMPARISON ----------------

    print("\n========== FINAL COMPARISON ==========")

    print(
        f"{'Model':18s} | {'Condition':10s} | "
        f"{'OA':>8s} | {'mIoU':>8s} | {'Mean F1':>8s}"
    )

    print("-" * 75)

    for model_name in CHECKPOINTS:

        for condition in ["clean", "degraded"]:

            result = all_results[model_name][condition]

            print(
                f"{model_name:18s} | "
                f"{condition:10s} | "
                f"{result['accuracy']:8.4f} | "
                f"{result['mean_iou']:8.4f} | "
                f"{result['mean_f1']:8.4f}"
            )

    print("\nSaved comparison:", OUTPUT_PATH)

    print(
        "\nFOUR-MODEL VALIDATION COMPARISON COMPLETE"
    )


if __name__ == "__main__":
    main()
