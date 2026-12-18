
import torch
import torch.nn as nn
import torch.nn.functional as F


class BoundaryLoss(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, predictions, targets):
        """
        predictions: [B, 1, H, W] raw boundary logits
        targets:     [B, 1, H, W] binary boundary mask
        """

        if predictions.shape != targets.shape:
            targets = F.interpolate(
                targets.float(),
                size=predictions.shape[2:],
                mode="nearest"
            )

        return F.binary_cross_entropy_with_logits(
            predictions,
            targets.float()
        )
