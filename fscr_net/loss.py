import torch
from torch import nn
from torch.nn import functional as F


class ReliabilityWeightedRobustLoss(nn.Module):
    """Reliability-weighted pixel BCE with an inconsistency penalty."""

    def __init__(self, alpha=5.0, penalty=0.10):
        super().__init__()
        self.alpha = alpha
        self.penalty = penalty

    def forward(self, prediction, target, inconsistency):
        inconsistency = F.interpolate(
            inconsistency, size=prediction.shape[-2:], mode="bilinear", align_corners=False
        )
        pixel_bce = F.binary_cross_entropy(prediction, target, reduction="none")
        return (torch.exp(-self.alpha * inconsistency) * pixel_bce
                + self.penalty * inconsistency).sum()
