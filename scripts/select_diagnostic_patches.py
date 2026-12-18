
from pathlib import Path

import numpy as np
import pandas as pd
import cv2



PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT.parent

MANIFEST_PATH = (
    DATA_ROOT
    / "patches"
    / "all_patches"
    / "train_patch_manifest.csv"
)

OUTPUT_PATH = (
    DATA_ROOT
    / "patches"
    / "all_patches"
    / "mixed_class_diagnostic_manifest.csv"
)




# PROJECT_ROOT = Path(__file__).resolve().parents[1]

# MANIFEST_PATH = (
#     PROJECT_ROOT
#     / "patches"
#     / "all_patches"
#     / "train_patch_manifest.csv"
# )

# OUTPUT_PATH = (
#     PROJECT_ROOT
#     / "patches"
#     / "all_patches"
#     / "mixed_class_diagnostic_manifest.csv"
# )


NUM_CANDIDATES = 5000
NUM_PATCHES = 32
RANDOM_SEED = 42
NUM_CLASSES = 7

CLASS_NAMES = [
    "Urban",
    "Agriculture",
    "Rangeland",
    "Forest",
    "Water",
    "Barren",
    "Unknown",
]


def main():

    print("========== SELECTING DIAGNOSTIC PATCHES ==========")

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(MANIFEST_PATH)

    df = pd.read_csv(MANIFEST_PATH)

    rng = np.random.default_rng(RANDOM_SEED)

    candidate_count = min(NUM_CANDIDATES, len(df))

    candidate_indices = rng.choice(
        len(df),
        size=candidate_count,
        replace=False
    )

    candidates = df.iloc[candidate_indices].copy()
    candidates.reset_index(drop=True, inplace=True)

    print(f"Total training patches : {len(df)}")
    print(f"Candidate patches      : {len(candidates)}")

    fractions = []
    valid_rows = []

    for i, row in candidates.iterrows():

        mask_path = str(row["mask_path"])

        mask = cv2.imread(
            mask_path,
            cv2.IMREAD_UNCHANGED
        )

        if mask is None:
            continue

        if mask.ndim != 2:
            continue

        if not np.isin(mask, np.arange(NUM_CLASSES)).all():
            continue

        counts = np.bincount(
            mask.reshape(-1),
            minlength=NUM_CLASSES
        )

        pixel_fractions = counts / counts.sum()

        # Ignore Unknown when measuring useful class diversity.
        non_unknown_classes = np.count_nonzero(
            pixel_fractions[:6] > 0.01
        )

        # Keep patches containing at least two meaningful classes.
        if non_unknown_classes < 2:
            continue

        valid_rows.append(row)
        fractions.append(pixel_fractions)

        if len(valid_rows) % 100 == 0:
            print(
                f"Mixed-class candidates found: {len(valid_rows)}"
            )

    if len(valid_rows) < NUM_PATCHES:
        raise RuntimeError(
            f"Only {len(valid_rows)} mixed-class patches found. "
            "Increase NUM_CANDIDATES and run again."
        )

    valid_df = pd.DataFrame(valid_rows).reset_index(drop=True)
    fractions = np.asarray(fractions)

    print("\nMixed-class candidate pool:", len(valid_df))

    # Greedy selection:
    # Prefer patches that contain classes not yet well represented.
    selected = []
    class_coverage = np.zeros(6, dtype=np.float64)

    for _ in range(NUM_PATCHES):

        best_index = None
        best_score = -1

        for i in range(len(valid_df)):

            if i in selected:
                continue

            class_fraction = fractions[i, :6]

            # Give more priority to underrepresented classes.
            rarity = 1.0 / np.sqrt(class_coverage + 0.05)

            score = np.sum(
                np.sqrt(class_fraction) * rarity
            )

            # Prefer patches with multiple meaningful classes.
            diversity = np.count_nonzero(
                class_fraction > 0.01
            )

            score += 0.25 * diversity

            if score > best_score:
                best_score = score
                best_index = i

        if best_index is None:
            break

        selected.append(best_index)
        class_coverage += fractions[best_index, :6]

    selected_df = valid_df.iloc[selected].copy()

    selected_df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\n========== SELECTED PATCH DISTRIBUTION ==========")

    total_counts = np.zeros(NUM_CLASSES, dtype=np.float64)

    for index in selected:
        total_counts += fractions[index] * 256 * 256

    total_pixels = total_counts.sum()

    for class_id, class_name in enumerate(CLASS_NAMES):

        percentage = (
            total_counts[class_id] / total_pixels
        ) * 100

        print(
            f"{class_name:12s}: {percentage:8.4f}%"
        )

    print("\nSelected patches:", len(selected_df))
    print("Saved manifest:", OUTPUT_PATH)
    print("\nDiagnostic patch selection completed.")


if __name__ == "__main__":
    main()
