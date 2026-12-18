
import torch.nn as nn

from src.losses.segmentation_loss import CombinedSegmentationLoss
from src.losses.boundary_loss import BoundaryLoss
from src.losses.boundary_targets import generate_boundary_targets


class DABPSNetLoss(nn.Module):

    def __init__(
        self,
        class_weights=None,
        dice_weight=1.0,
        restoration_weight=1.0,
        boundary_weight=0.5
    ):
        super().__init__()

        self.segmentation_loss = CombinedSegmentationLoss(
            class_weights=class_weights,
            dice_weight=dice_weight
        )

        self.boundary_loss = BoundaryLoss()
        self.restoration_loss = nn.L1Loss()

        self.restoration_weight = restoration_weight
        self.boundary_weight = boundary_weight

    def forward(self, outputs, clean_images, masks):

        # 1. Restoration loss
        restoration = self.restoration_loss(
            outputs["enhanced"],
            clean_images
        )

        # 2. Segmentation loss
        seg_losses = self.segmentation_loss(
            outputs["segmentation"],
            masks
        )

        # 3. Ground-truth boundary generation
        boundary_targets = generate_boundary_targets(masks)

        # 4. Boundary loss
        boundary = self.boundary_loss(
            outputs["boundary"],
            boundary_targets
        )

        # 5. Combined objective
        total = (
            self.restoration_weight * restoration
            + seg_losses["total"]
            + self.boundary_weight * boundary
        )

        return {
            "total": total,
            "restoration": restoration,
            "segmentation": seg_losses["total"],
            "cross_entropy": seg_losses["cross_entropy"],
            "dice": seg_losses["dice"],
            "boundary": boundary
        }
