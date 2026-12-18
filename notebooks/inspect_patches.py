
import sys
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config import PATCH_ROOT, CLASS_COLORS

random.seed(42)

# Select 6 random training patches
manifest = PATCH_ROOT / "train_patch_manifest.csv"
df = pd.read_csv(manifest)
samples = df.sample(6, random_state=42)

# Class ID to RGB color
class_colors = np.zeros((7, 3), dtype=np.uint8)

for rgb, class_id in CLASS_COLORS.items():
    class_colors[class_id] = rgb

fig, axes = plt.subplots(6, 3, figsize=(15, 25))

for row_idx, row in enumerate(samples.itertuples(index=False)):
    image = cv2.imread(row.image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    mask = cv2.imread(row.mask_path, cv2.IMREAD_UNCHANGED)
    colored_mask = class_colors[mask]

    overlay = cv2.addWeighted(
        image, 0.6,
        colored_mask, 0.4,
        0
    )

    axes[row_idx, 0].imshow(image)
    axes[row_idx, 0].set_title(f"Image: {row.patch_id}")

    axes[row_idx, 1].imshow(colored_mask)
    axes[row_idx, 1].set_title("Ground Truth Mask")

    axes[row_idx, 2].imshow(overlay)
    axes[row_idx, 2].set_title("Overlay")

    for ax in axes[row_idx]:
        ax.axis("off")

plt.tight_layout()

output_dir = PROJECT_ROOT / "outputs" / "predictions"
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / "patch_visual_inspection.png"

plt.savefig(output_path, dpi=150, bbox_inches="tight")
plt.close()

print("Visual inspection image saved:")
print(output_path)
print("\nSelected patch IDs:")
print(samples["patch_id"].tolist())
