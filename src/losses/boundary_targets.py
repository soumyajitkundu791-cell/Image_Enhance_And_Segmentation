
import torch
import torch.nn.functional as F


def generate_boundary_targets(masks):
    """
    Generate binary boundaries from semantic segmentation masks.

    Args:
        masks: [B, H, W] integer class masks.

    Returns:
        boundaries: [B, 1, H, W] binary boundary masks.
    """

    if masks.ndim != 3:
        raise ValueError("Expected masks with shape [B, H, W]")

    masks = masks.long()

    # Compare horizontally and vertically adjacent pixels.
    horizontal_diff = masks[:, :, 1:] != masks[:, :, :-1]
    vertical_diff = masks[:, 1:, :] != masks[:, :-1, :]

    boundaries = torch.zeros_like(masks, dtype=torch.float32)

    boundaries[:, :, 1:] += horizontal_diff.float()
    boundaries[:, :, :-1] += horizontal_diff.float()

    boundaries[:, 1:, :] += vertical_diff.float()
    boundaries[:, :-1, :] += vertical_diff.float()

    boundaries = (boundaries > 0).float()

    return boundaries.unsqueeze(1)
