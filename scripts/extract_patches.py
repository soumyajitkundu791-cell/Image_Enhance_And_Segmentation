
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import (
    TRAIN_MANIFEST,
    VAL_MANIFEST,
    TEST_MANIFEST,
    PATCH_ROOT,
    PATCH_SIZE,
    PATCH_STRIDE,
    CLASS_COLORS,
)

MANIFESTS = {
    "train": TRAIN_MANIFEST,
    "validation": VAL_MANIFEST,
    "test": TEST_MANIFEST,
}


def get_positions(length, patch_size, stride):
    """Generate regular positions and align the final patch to the edge."""
    if length < patch_size:
        raise ValueError(
            f"Image dimension {length} is smaller than patch size {patch_size}"
        )

    positions = list(range(0, length - patch_size + 1, stride))
    final_position = length - patch_size

    if positions[-1] != final_position:
        positions.append(final_position)

    return positions


def convert_mask(mask_rgb, image_id):
    """Convert RGB segmentation colors into integer class IDs."""
    class_mask = np.full(
        mask_rgb.shape[:2], 255, dtype=np.uint8
    )

    for color, class_id in CLASS_COLORS.items():
        matches = np.all(mask_rgb == color, axis=2)
        class_mask[matches] = class_id

    invalid = class_mask == 255

    if np.any(invalid):
        unknown_colors = np.unique(mask_rgb[invalid].reshape(-1, 3), axis=0)
        raise ValueError(
            f"Unexpected mask colors in image {image_id}: "
            f"{unknown_colors[:10].tolist()}"
        )

    return class_mask


def process_split(split, manifest_path):
    df = pd.read_csv(manifest_path)

    required_columns = {"image_id", "image_path", "mask_path"}
    if not required_columns.issubset(df.columns):
        raise ValueError(f"Missing columns in {manifest_path}")

    image_dir = PATCH_ROOT / split / "images"
    mask_dir = PATCH_ROOT / split / "masks"

    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    records = []
    total_patches = 0

    print(f"\nProcessing {split}: {len(df)} original images")

    for row in tqdm(df.itertuples(index=False), total=len(df)):
        image_id = str(row.image_id)
        image_path = Path(row.image_path)
        mask_path = Path(row.mask_path)

        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        mask_bgr = cv2.imread(str(mask_path), cv2.IMREAD_COLOR)

        if image_bgr is None:
            raise FileNotFoundError(f"Cannot read image: {image_path}")

        if mask_bgr is None:
            raise FileNotFoundError(f"Cannot read mask: {mask_path}")

        if image_bgr.shape[:2] != mask_bgr.shape[:2]:
            raise ValueError(
                f"Image-mask dimensions mismatch: {image_id}"
            )

        # OpenCV reads BGR; convert mask to RGB for class mapping.
        mask_rgb = cv2.cvtColor(mask_bgr, cv2.COLOR_BGR2RGB)
        class_mask = convert_mask(mask_rgb, image_id)

        height, width = image_bgr.shape[:2]

        y_positions = get_positions(height, PATCH_SIZE, PATCH_STRIDE)
        x_positions = get_positions(width, PATCH_SIZE, PATCH_STRIDE)

        for y in y_positions:
            for x in x_positions:
                image_patch = image_bgr[
                    y:y + PATCH_SIZE,
                    x:x + PATCH_SIZE
                ]

                mask_patch = class_mask[
                    y:y + PATCH_SIZE,
                    x:x + PATCH_SIZE
                ]

                patch_name = f"{image_id}_{y}_{x}"

                image_file = image_dir / f"{patch_name}.jpg"
                mask_file = mask_dir / f"{patch_name}.png"

                if not cv2.imwrite(
                    str(image_file),
                    image_patch,
                    [cv2.IMWRITE_JPEG_QUALITY, 95]
                ):
                    raise IOError(f"Failed to save {image_file}")

                if not cv2.imwrite(str(mask_file), mask_patch):
                    raise IOError(f"Failed to save {mask_file}")

                records.append({
                    "patch_id": patch_name,
                    "image_id": image_id,
                    "image_path": str(image_file),
                    "mask_path": str(mask_file),
                    "split": split,
                    "x": x,
                    "y": y,
                })

                total_patches += 1

    manifest_output = PATCH_ROOT / f"{split}_patch_manifest.csv"
    pd.DataFrame(records).to_csv(manifest_output, index=False)

    print(f"{split} patches: {total_patches}")
    print(f"Manifest: {manifest_output}")

    return total_patches


def main():
    PATCH_ROOT.mkdir(parents=True, exist_ok=True)

    total = 0

    for split, manifest in MANIFESTS.items():
        if not manifest.exists():
            raise FileNotFoundError(f"Manifest missing: {manifest}")

        total += process_split(split, manifest)

    print("\n========== EXTRACTION COMPLETE ==========")
    print(f"Total patches: {total}")
    print(f"Output directory: {PATCH_ROOT}")


if __name__ == "__main__":
    main()
