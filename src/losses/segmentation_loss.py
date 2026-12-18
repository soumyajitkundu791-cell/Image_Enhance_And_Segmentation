
import torch
import torch.nn as nn
import torch.nn.functional as F


class CombinedSegmentationLoss(nn.Module):

    def __init__(self, class_weights=None, dice_weight=1.0):
        super().__init__()

        if class_weights is not None:
            class_weights = torch.tensor(
                class_weights, dtype=torch.float32
            )

        self.register_buffer("class_weights", class_weights)
        self.dice_weight = dice_weight

    def forward(self, predictions, targets):
        """
        predictions: [B, C, H, W] raw logits
        targets:     [B, H, W] class indices
        """

        ce_loss = F.cross_entropy(
            predictions,
            targets,
            weight=self.class_weights
        )

        probabilities = torch.softmax(predictions, dim=1)

        num_classes = predictions.shape[1]

        targets_one_hot = F.one_hot(
            targets.long(),
            num_classes=num_classes
        ).permute(0, 3, 1, 2).float()

        intersection = torch.sum(
            probabilities * targets_one_hot,
            dim=(0, 2, 3)
        )

        union = torch.sum(
            probabilities + targets_one_hot,
            dim=(0, 2, 3)
        )

        dice_score = (2 * intersection + 1e-6) / (union + 1e-6)

        # Calculate Dice only for classes present in the target batch.
        present_classes = targets_one_hot.sum(dim=(0, 2, 3)) > 0

        dice_loss = 1 - dice_score[present_classes].mean()

        total_loss = ce_loss + self.dice_weight * dice_loss

        return {
            "total": total_loss,
            "cross_entropy": ce_loss,
            "dice": dice_loss
        }
