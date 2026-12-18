
import numpy as np
import pandas as pd
import torch

from torch.utils.data import WeightedRandomSampler
from PIL import Image


class ClassBalancedPatchSampler:

    def __init__(
        self,
        manifest_path,
        num_samples=None,
        seed=42,
        unknown_class_id=6
    ):

        self.manifest_path = manifest_path
        self.num_samples = num_samples
        self.seed = seed
        self.unknown_class_id = unknown_class_id

        self.manifest = pd.read_csv(manifest_path)

        self.class_names = [
            "Urban",
            "Agriculture",
            "Rangeland",
            "Forest",
            "Water",
            "Barren",
            "Unknown"
        ]

        self.num_classes = len(self.class_names)

    def create_sampler(self):

        print("========== BUILDING PIXEL-AWARE SAMPLER ==========")

        num_patches = len(self.manifest)

        pixel_counts = np.zeros(
            self.num_classes,
            dtype=np.int64
        )

        patch_fractions = np.zeros(
            (num_patches, self.num_classes),
            dtype=np.float64
        )

        # Calculate actual pixel distribution.
        for index, mask_path in enumerate(
            self.manifest["mask_path"]
        ):

            with Image.open(mask_path) as img:
                mask = np.array(img)

            if mask.ndim != 2:
                raise ValueError(
                    f"Expected single-channel mask: {mask_path}"
                )

            if mask.min() < 0 or mask.max() >= self.num_classes:
                raise ValueError(
                    f"Invalid class ID in mask: {mask_path}"
                )

            counts = np.bincount(
                mask.reshape(-1),
                minlength=self.num_classes
            )

            pixel_counts += counts

            patch_fractions[index] = (
                counts / mask.size
            )

        # Exclude Unknown from sampling calculations.
        known_pixel_counts = pixel_counts.copy()
        known_pixel_counts[self.unknown_class_id] = 0

        total_known_pixels = known_pixel_counts.sum()

        if total_known_pixels == 0:
            raise RuntimeError(
                "No valid land-cover pixels found."
            )

        class_frequencies = (
            known_pixel_counts / total_known_pixels
        )

        # Inverse square-root class weighting.
        class_weights = np.zeros(
            self.num_classes,
            dtype=np.float64
        )

        valid_classes = (
            known_pixel_counts > 0
        )

        class_weights[valid_classes] = (
            1.0 / np.sqrt(class_frequencies[valid_classes])
        )

        # Normalize maximum class weight to 1.
        class_weights /= class_weights.max()

        # Calculate pixel-aware patch weights.
        sample_weights = (
            patch_fractions @ class_weights
        )

        if (
            not np.all(np.isfinite(sample_weights))
            or np.any(sample_weights < 0)
            or sample_weights.sum() <= 0
        ):
            raise RuntimeError(
                "Invalid sampling weights detected."
            )

        zero_weight_count = np.sum(
            sample_weights == 0
        )

        print("Zero-weight patches excluded:", zero_weight_count)

        # WeightedRandomSampler accepts zero-weight entries.
        sample_weights = torch.as_tensor(
            sample_weights,
            dtype=torch.double
        )

        generator = torch.Generator()
        generator.manual_seed(self.seed)

        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=(
                self.num_samples
                if self.num_samples is not None
                else num_patches
            ),
            replacement=True,
            generator=generator
        )

        print("\nOriginal pixel distribution:")

        for class_id, name in enumerate(self.class_names):

            percentage = (
                100.0 * pixel_counts[class_id]
                / pixel_counts.sum()
            )

            print(
                f"{name:12s}: "
                f"{percentage:8.4f}%"
            )

        print("\nSampling class weights:")

        for class_id, name in enumerate(self.class_names):

            print(
                f"{name:12s}: "
                f"{class_weights[class_id]:.6f}"
            )

        print("\nPixel-aware sampler created.")
        print("Training pool:", num_patches)
        print("Number of samples:", len(sampler))

        return sampler
