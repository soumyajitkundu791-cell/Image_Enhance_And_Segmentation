
import random
import sys
from pathlib import Path

from matplotlib.pylab import indices


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from config import PATCH_ROOT

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config import TRAIN_MANIFEST, VAL_MANIFEST
from src.datasets.deepglobe_dataset import DeepGlobeDataset


def main():

    train_dataset = DeepGlobeDataset(
        PATCH_ROOT / "train_patch_manifest.csv",
        augment=True
    )

    val_dataset = DeepGlobeDataset(
        PATCH_ROOT / "validation_patch_manifest.csv",
        augment=False
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=2,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=2,
        shuffle=False,
        num_workers=0
    )

    images, masks = next(iter(train_loader))

    print("========== TRAIN DATASET ==========")
    print("Dataset size:", len(train_dataset))
    print("Image shape:", images.shape)
    print("Mask shape:", masks.shape)
    print("Image dtype:", images.dtype)
    print("Mask dtype:", masks.dtype)
    print("Mask classes:", torch.unique(masks).tolist())
    print("Image device:", images.device)

    val_images, val_masks = next(iter(val_loader))

    print("\n========== VALIDATION DATASET ==========")
    print("Dataset size:", len(val_dataset))
    print("Image shape:", val_images.shape)
    print("Mask shape:", val_masks.shape)
    print("Mask classes:", torch.unique(val_masks).tolist())

    print("\nDATASET LOADER TEST COMPLETE")

    import random

    print("\n========== RANDOM PATCH CLASS CHECK ==========")

    random.seed(42)
    indices = random.sample(range(len(train_dataset)), 128)

    class_pixels = torch.zeros(7, dtype=torch.long)

    for idx in indices:
        _, mask = train_dataset[idx]

        counts = torch.bincount(
            mask.flatten(),
            minlength=7
        )

        class_pixels += counts

    for class_id, count in enumerate(class_pixels.tolist()):
        print(f"Class {class_id}: {count:,} pixels")

    print("Classes found:", (class_pixels > 0).sum().item())


if __name__ == "__main__":
    main()
