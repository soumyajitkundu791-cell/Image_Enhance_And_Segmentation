
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))



import argparse
import random
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

from config import (
    VAL_MANIFEST,
    CLASS_NAMES,
    NUM_CLASSES,
    CLASS_COLORS,
)
from src.models.da_bpsnet import DA_BPSNet
from src.datasets.degradation import SyntheticDegradation


CHECKPOINT_PATH = Path(
    "checkpoints/extended_experiment/best_model.pth"
)

OUTPUT_DIR = Path("outputs/demo")


def save_rgb(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image.astype(np.uint8)).save(path)


def colorize_mask(mask):
    """Convert class IDs into the project's RGB class colors."""
    output = np.zeros(
        (mask.shape[0], mask.shape[1], 3),
        dtype=np.uint8
    )

    for rgb, class_id in CLASS_COLORS.items():
        output[mask == class_id] = rgb

    return output


def make_comparison(images, output_path):
    """Create a labeled comparison image."""
    panels = []

    for label, image in images:
        panel = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        panel = cv2.copyMakeBorder(
            panel, 35, 0, 0, 0,
            cv2.BORDER_CONSTANT,
            value=(35, 35, 35)
        )

        cv2.putText(
            panel,
            label,
            (8, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )
        panels.append(panel)

    comparison = cv2.hconcat(panels)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), comparison)


def main():
    parser = argparse.ArgumentParser(
        description="DA-BPSNet terminal demonstration"
    )

    parser.add_argument(
        "--image-index",
        type=int,
        default=0,
        help="Row index from validation manifest"
    )

    parser.add_argument(
        "--crop-size",
        type=int,
        default=256
    )

    parser.add_argument(
        "--x",
        type=int,
        default=None,
        help="Optional crop left coordinate"
    )

    parser.add_argument(
        "--y",
        type=int,
        default=None,
        help="Optional crop top coordinate"
    )

    args = parser.parse_args()

    # Reproducible synthetic degradation
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print("\n========== DA-BPSNet DEMONSTRATION ==========")
    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # 1. Load validation image
    manifest = pd.read_csv(VAL_MANIFEST)

    if not 0 <= args.image_index < len(manifest):
        raise IndexError(
            f"Image index must be between 0 and {len(manifest)-1}"
        )

    row = manifest.iloc[args.image_index]

    image_path = Path(row["image_path"])
    mask_path = Path(row["mask_path"])

    print("\nValidation image:", image_path.name)

    image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

    if image_bgr is None:
        raise FileNotFoundError(image_path)

    image_rgb = cv2.cvtColor(
        image_bgr, cv2.COLOR_BGR2RGB
    )

    mask = cv2.imread(
        str(mask_path), cv2.IMREAD_UNCHANGED
    )

    if mask is None:
        raise FileNotFoundError(mask_path)

    # Convert original RGB/BGR color mask into class IDs.
    if mask.ndim == 3:

        if mask.shape[2] == 4:
            mask_rgb = cv2.cvtColor(mask, cv2.COLOR_BGRA2RGB)
        elif mask.shape[2] == 3:
            mask_rgb = cv2.cvtColor(mask, cv2.COLOR_BGR2RGB)
        else:
            raise ValueError(
                f"Unsupported mask channels: {mask.shape}"
            )

        class_mask = np.full(
            mask_rgb.shape[:2],
            255,
            dtype=np.uint8
        )

        for rgb_color, class_id in CLASS_COLORS.items():
            matches = np.all(
                mask_rgb == np.array(rgb_color, dtype=np.uint8),
                axis=2
            )
            class_mask[matches] = class_id

        invalid_pixels = class_mask == 255

        if invalid_pixels.any():
            unknown_colors = np.unique(
                mask_rgb[invalid_pixels].reshape(-1, 3),
                axis=0
            )

            raise ValueError(
                f"Unmapped RGB mask colors: {unknown_colors[:20].tolist()}"
            )

        mask = class_mask

    elif mask.ndim == 2:
        if not np.isin(mask, np.arange(NUM_CLASSES)).all():
            raise ValueError("Invalid class IDs in indexed mask")

    else:
        raise ValueError(f"Unsupported mask shape: {mask.shape}")


    if image_rgb.shape[:2] != mask.shape:
        raise ValueError("Image and mask dimensions do not match")

    height, width = mask.shape
    crop_size = args.crop_size

    if crop_size > height or crop_size > width:
        raise ValueError("Crop size exceeds image dimensions")

    # 2. Select the same crop from image and ground truth
    x = (
        args.x if args.x is not None
        else (width - crop_size) // 2
    )

    y = (
        args.y if args.y is not None
        else (height - crop_size) // 2
    )

    if x < 0 or y < 0:
        raise ValueError("Crop coordinates cannot be negative")

    if x + crop_size > width or y + crop_size > height:
        raise ValueError("Requested crop exceeds image dimensions")

    original = image_rgb[
        y:y + crop_size,
        x:x + crop_size
    ].copy()

    ground_truth = mask[
        y:y + crop_size,
        x:x + crop_size
    ].copy()

    if not np.isin(ground_truth, np.arange(NUM_CLASSES)).all():
        raise ValueError("Invalid class ID in ground-truth mask")

    print("Crop coordinates: x={}, y={}".format(x, y))
    print("Crop size:", original.shape)

    # 3. Convert image to [1, 3, H, W], range [0, 1]
    image_tensor = (
        torch.from_numpy(original.copy())
        .permute(2, 0, 1)
        .float()
        .div(255.0)
        .unsqueeze(0)
        .to(device)
    )

    # 4. Apply the same synthetic degradation module
    degradation = SyntheticDegradation().to(device)
    degradation.eval()

    degraded_tensor = degradation(image_tensor)

    # 5. Load trained model
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(CHECKPOINT_PATH)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False
    )

    model = DA_BPSNet(
        num_classes=NUM_CLASSES,
        pretrained=False
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("\nCheckpoint:", CHECKPOINT_PATH)
    print("Checkpoint epoch:", checkpoint.get("epoch", "Unknown"))
    print("Model parameters loaded successfully.")

    # 6. Run inference
    if device.type == "cuda":
        torch.cuda.synchronize()

    start_time = time.perf_counter()

    with torch.inference_mode():
        predictions = model(degraded_tensor)

    if device.type == "cuda":
        torch.cuda.synchronize()

    inference_time = time.perf_counter() - start_time

    enhanced_tensor = predictions["enhanced"]
    segmentation_logits = predictions["segmentation"]
    boundary_logits = predictions["boundary"]

    # 7. Convert predictions to visual outputs
    enhanced = (
        enhanced_tensor[0]
        .clamp(0, 1)
        .permute(1, 2, 0)
        .cpu()
        .numpy() * 255
    ).round().astype(np.uint8)

    degraded = (
        degraded_tensor[0]
        .clamp(0, 1)
        .permute(1, 2, 0)
        .cpu()
        .numpy() * 255
    ).round().astype(np.uint8)

    probabilities = torch.softmax(
        segmentation_logits, dim=1
    )

    predicted_mask = (
        probabilities.argmax(dim=1)[0]
        .cpu()
        .numpy()
        .astype(np.uint8)
    )

    boundary_probability = torch.sigmoid(
        boundary_logits
    )[0, 0].cpu().numpy()

    boundary_gray = (
        boundary_probability * 255
    ).clip(0, 255).astype(np.uint8)

    boundary_heatmap = cv2.applyColorMap(
        boundary_gray,
        cv2.COLORMAP_JET
    )

    boundary_heatmap = cv2.cvtColor(
        boundary_heatmap,
        cv2.COLOR_BGR2RGB
    )

    segmentation_rgb = colorize_mask(predicted_mask)
    ground_truth_rgb = colorize_mask(ground_truth)

    # 8. Create segmentation overlay
    overlay = (
        original.astype(np.float32) * 0.55
        + segmentation_rgb.astype(np.float32) * 0.45
    ).clip(0, 255).astype(np.uint8)

    # 9. Save outputs
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    save_rgb(OUTPUT_DIR / "01_original.png", original)
    save_rgb(OUTPUT_DIR / "02_degraded.png", degraded)
    save_rgb(OUTPUT_DIR / "03_enhanced.png", enhanced)
    save_rgb(OUTPUT_DIR / "04_ground_truth.png", ground_truth_rgb)
    save_rgb(OUTPUT_DIR / "05_segmentation.png", segmentation_rgb)
    save_rgb(OUTPUT_DIR / "06_overlay.png", overlay)
    save_rgb(OUTPUT_DIR / "07_boundary_probability.png", boundary_gray)
    save_rgb(OUTPUT_DIR / "08_boundary_heatmap.png", boundary_heatmap)

    make_comparison(
        [
            ("Original", original),
            ("Degraded", degraded),
            ("Enhanced", enhanced),
            ("Prediction", segmentation_rgb),
        ],
        OUTPUT_DIR / "09_comparison.png"
    )

    # 10. Print predicted class distribution
    print("\n========== PREDICTED LAND-COVER DISTRIBUTION ==========")

    total_pixels = predicted_mask.size

    for class_id, class_name in enumerate(CLASS_NAMES):
        count = int((predicted_mask == class_id).sum())
        percentage = 100.0 * count / total_pixels

        print(
            "{:<14} : {:>8} pixels ({:>6.2f}%)".format(
                class_name,
                count,
                percentage
            )
        )

    # 11. Print inference information
    print("\n========== INFERENCE SUMMARY ==========")
    print("Input shape:", tuple(image_tensor.shape))
    print("Segmentation output:", tuple(segmentation_logits.shape))
    print("Boundary output:", tuple(boundary_logits.shape))
    print("Inference time: {:.4f} seconds".format(inference_time))
    print("Output directory:", OUTPUT_DIR.resolve())

    print("\nDemo completed successfully.")


if __name__ == "__main__":
    main()
