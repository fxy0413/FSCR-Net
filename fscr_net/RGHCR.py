import torch
from torch import nn
from torch.nn import functional as F


class ReconstructionBlock(nn.Module):
    """Fuse change evidence and refine the decoded feature at one scale."""

    def __init__(self, channels, structure_channels):
        super().__init__()
        self.phi = nn.Conv2d(2 * channels, channels, 3, padding=1, bias=False)
        self.psi = nn.Sequential(
            nn.Conv2d(structure_channels, channels, 1, bias=False),
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, first, second, change, inconsistency, structure_difference, previous):
        first = self.phi(torch.cat((first, change), dim=1))
        second = self.phi(torch.cat((second, change), dim=1))
        fused = (1 - inconsistency) * (change + first + second) + self.psi(structure_difference)

        if previous is not None:
            upsampled = F.interpolate(
                previous, size=fused.shape[-2:], mode="bilinear", align_corners=False
            )
            # Each decoder channel modulates its group of native structural channels.
            structural_groups = structure_difference.unflatten(1, (fused.shape[1], -1))
            boundary_guided = upsampled.unsqueeze(2) * (1 + structural_groups)
            fused = fused + boundary_guided.mean(dim=2)

        return self.refine(fused)


class RGHCR(nn.Module):
    """Reconstruct one change logit per pixel from coarse to fine."""

    def __init__(self, channels, structure_channels):
        super().__init__()
        self.blocks = nn.ModuleList(
            ReconstructionBlock(channels, width) for width in structure_channels
        )
        self.final = nn.Sequential(
            nn.Conv2d(channels, channels // 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 2, 1, 1),
        )

    def forward(self, scales):
        decoded = None
        for block, scale in zip(self.blocks, scales, strict=True):
            decoded = block(*scale, previous=decoded)
        return self.final(decoded)
