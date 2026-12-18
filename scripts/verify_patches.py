import sys
import random
from pathlib import Path

import cv2
import pandas as pd

# Add project root to Python import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config import PATCH_ROOT

random.seed(42)

splits = ["train", "validation", "test"]

for split in splits:
    manifest = PATCH_ROOT / f"{split}_patch_manifest.csv"
    df = pd.read_csv(manifest)

    print(f"\n========== {split.upper()} ==========")
    print("Manifest rows:", len(df))
    print("Duplicate patch IDs:", df["patch_id"].duplicated().sum())

    missing = 0
    for path in df["image_path"].tolist() + df["mask_path"].tolist():
        if not Path(path).is_file():
            missing += 1

    print("Missing files:", missing)

    sample = df.sample(min(30, len(df)), random_state=42)
    errors = []

    for row in sample.itertuples(index=False):
        image = cv2.imread(row.image_path, cv2.IMREAD_COLOR)
        mask = cv2.imread(row.mask_path, cv2.IMREAD_UNCHANGED)

        if image is None or mask is None:
            errors.append(row.patch_id)
            continue

        if image.shape[:2] != (256, 256):
            errors.append(row.patch_id)

        if mask.shape != (256, 256):
            errors.append(row.patch_id)
            continue

        if not set(mask.flatten().tolist()).issubset(set(range(7))):
            errors.append(row.patch_id)

    print("Sample checked:", len(sample))
    print("Sample errors:", len(errors))

    if missing == 0 and len(errors) == 0:
        print("STATUS: PASS")
    else:
        print("STATUS: CHECK REQUIRED")
