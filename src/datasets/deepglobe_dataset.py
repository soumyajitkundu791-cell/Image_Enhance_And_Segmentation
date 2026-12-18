
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class DeepGlobeDataset(Dataset):

    def __init__(self, manifest_path, augment=False):
        self.manifest_path = Path(manifest_path)
        self.augment = augment

        if not self.manifest_path.exists():
            raise FileNotFoundError(
                f"Manifest not found: {self.manifest_path}"
            )

        self.data = pd.read_csv(self.manifest_path)

        required_columns = {"image_path", "mask_path"}
        if not required_columns.issubset(self.data.columns):
            raise ValueError("Manifest is missing required columns.")

        # ImageNet normalization for pretrained MobileNetV2
        self.mean = torch.tensor(
            [0.485, 0.456, 0.406],
            dtype=torch.float32
        ).view(3, 1, 1)

        self.std = torch.tensor(
            [0.229, 0.224, 0.225],
            dtype=torch.float32
        ).view(3, 1, 1)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        image_path = str(row["image_path"])
        mask_path = str(row["mask_path"])

        # Read image and convert BGR to RGB
        image = cv2.imread(image_path, cv2.IMREAD_COLOR)

        if image is None:
            raise FileNotFoundError(image_path)

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Read integer class mask
        mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)

        if mask is None:
            raise FileNotFoundError(mask_path)

        if mask.ndim != 2:
            raise ValueError(
                f"Mask must be single-channel: {mask_path}"
            )

        if image.shape[:2] != mask.shape:
            raise ValueError(
                f"Image-mask size mismatch: {image_path}"
            )

        # Validate class IDs
        if not np.isin(mask, np.arange(7)).all():
            raise ValueError(
                f"Invalid class IDs found in {mask_path}"
            )

        # Synchronized augmentation
        if self.augment:

            if np.random.random() < 0.5:
                image = np.fliplr(image)
                mask = np.fliplr(mask)

            if np.random.random() < 0.5:
                image = np.flipud(image)
                mask = np.flipud(mask)

        # Convert to contiguous arrays
        image = np.ascontiguousarray(image)
        mask = np.ascontiguousarray(mask)

        # Convert image to float tensor [C, H, W]
        image = torch.from_numpy(image).permute(2, 0, 1)
        image = image.float() / 255.0

        # Normalize image
        # image = (image - self.mean) / self.std


        # Convert mask to LongTensor [H, W]
        mask = torch.from_numpy(mask.astype(np.int64))

        return image, mask
