
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MANIFEST_PATH = Path(
    r"D:\DeepGlobe\patches\all_patches\train_patch_manifest.csv"
)

NUM_CLASSES = 7
MAX_WEIGHT = 5.0

CLASS_NAMES = [
    "Urban",
    "Agriculture",
    "Rangeland",
    "Forest",
    "Water",
    "Barren",
    "Unknown"
]


def main():

    print("========== CLASS WEIGHT CALCULATION ==========")

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(MANIFEST_PATH)

    df = pd.read_csv(MANIFEST_PATH)

    if "mask_path" not in df.columns:
        raise ValueError("Manifest missing mask_path column")

    pixel_counts = np.zeros(NUM_CLASSES, dtype=np.int64)

    for mask_path in tqdm(df["mask_path"], desc="Reading masks"):

        mask = cv2.imread(
            str(mask_path),
            cv2.IMREAD_UNCHANGED
        )

        if mask is None:
            raise FileNotFoundError(mask_path)

        if mask.ndim != 2:
            raise ValueError(f"Invalid mask: {mask_path}")

        if mask.min() < 0 or mask.max() >= NUM_CLASSES:
            raise ValueError(f"Invalid class IDs: {mask_path}")

        counts = np.bincount(
            mask.ravel(),
            minlength=NUM_CLASSES
        )

        pixel_counts += counts

    total_pixels = pixel_counts.sum()

    if total_pixels == 0 or np.any(pixel_counts == 0):
        raise ValueError("Empty dataset or missing class detected")

    frequencies = pixel_counts / total_pixels

    # Inverse square-root frequency weighting
    weights = 1.0 / np.sqrt(frequencies)

    # Cap extreme weights
    weights = np.minimum(weights, MAX_WEIGHT)

    # Normalize weights to mean 1
    weights = weights / weights.mean()

    print("\nClass statistics:")

    for i in range(NUM_CLASSES):
        print(
            f"{CLASS_NAMES[i]:12s} "
            f"Pixels: {pixel_counts[i]:12,d} "
            f"Frequency: {frequencies[i] * 100:8.4f}% "
            f"Weight: {weights[i]:.4f}"
        )

    output_dir = PROJECT_ROOT / "outputs" / "metrics"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "class_weights.npy"

    np.save(output_path, weights.astype(np.float32))

    print("\nClass weights:", weights.tolist())
    print("Saved to:", output_path)
    print("\nCLASS WEIGHT CALCULATION COMPLETE")


if __name__ == "__main__":
    main()
