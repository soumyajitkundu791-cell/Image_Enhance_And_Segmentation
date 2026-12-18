from PIL import Image
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

MANIFEST = Path(
    r"D:\DeepGlobe\patches\all_patches\train_patch_manifest.csv"
)

CLASS_NAMES = [
    "Urban", "Agriculture", "Rangeland",
    "Forest", "Water", "Barren", "Unknown"
]

NUM_CLASSES = 7



def main():

    print("========== SELECTED TRAINING SUBSET ==========")

    df = pd.read_csv(MANIFEST)

    rng = np.random.default_rng(42)

    indices = rng.choice(
        len(df),
        size=min(512, len(df)),
        replace=False
    )

    selected = df.iloc[indices]

    pixel_counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    patch_presence = np.zeros(NUM_CLASSES, dtype=np.int64)

    for mask_path in tqdm(selected["mask_path"], desc="Analyzing 512 patches"):

        with Image.open(mask_path) as img:
            mask = np.array(img)

        counts = np.bincount(
            mask.reshape(-1),
            minlength=NUM_CLASSES
        )[:NUM_CLASSES]

        pixel_counts += counts
        patch_presence += (counts > 0).astype(np.int64)

    total_pixels = pixel_counts.sum()

    print("\nSelected patches:", len(selected))
    print("\n========== CLASS DISTRIBUTION ==========")

    for i, name in enumerate(CLASS_NAMES):

        percentage = pixel_counts[i] / total_pixels * 100

        print(
            f"{name:12s} | "
            f"Present in: {patch_presence[i]:4d}/512 patches | "
            f"Pixels: {percentage:7.3f}%"
        )

    print("\nSUBSET ANALYSIS COMPLETE")



if __name__ == "__main__":
    main()
