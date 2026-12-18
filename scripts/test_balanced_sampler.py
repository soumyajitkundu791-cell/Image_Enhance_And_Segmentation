
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.balanced_sampler import ClassBalancedPatchSampler

MANIFEST = PROJECT_ROOT.parent / "patches" / "all_patches" / "train_patch_manifest.csv"

CLASS_NAMES = [
    "Urban", "Agriculture", "Rangeland",
    "Forest", "Water", "Barren", "Unknown"
]


def main():
    print("========== PIXEL BALANCE VERIFICATION ==========")

    builder = ClassBalancedPatchSampler(
        manifest_path=MANIFEST,
        num_samples=10000,
        seed=42
    )

    sampler = builder.create_sampler()

    manifest = builder.manifest
    sampled_counts = np.zeros(7, dtype=np.int64)

    for i, idx in enumerate(sampler):
        mask_path = manifest.iloc[idx]["mask_path"]

        with Image.open(mask_path) as img:
            mask = np.array(img, dtype=np.uint8)

        sampled_counts += np.bincount(
            mask.ravel(),
            minlength=7
        )

        if (i + 1) % 2000 == 0:
            print(f"Processed {i + 1}/10000 patches")

    sampled_percentages = (
        sampled_counts / sampled_counts.sum() * 100
    )

    print("\n========== SAMPLED PIXEL DISTRIBUTION ==========")

    for name, percentage in zip(CLASS_NAMES, sampled_percentages):
        print(f"{name:12s}: {percentage:8.4f}%")

    print("\n========== ORIGINAL VS SAMPLED ==========")

    original_counts = np.zeros(7, dtype=np.int64)

    for mask_path in manifest["mask_path"]:
        with Image.open(mask_path) as img:
            mask = np.array(img, dtype=np.uint8)

        original_counts += np.bincount(
            mask.ravel(),
            minlength=7
        )

    original_percentages = (
        original_counts / original_counts.sum() * 100
    )

    for name, before, after in zip(
        CLASS_NAMES,
        original_percentages,
        sampled_percentages
    ):
        print(
            f"{name:12s} | Original: {before:8.4f}%"
            f" | Sampled: {after:8.4f}%"
        )

    print("\nPIXEL BALANCE VERIFICATION COMPLETE")


if __name__ == "__main__":
    main()
