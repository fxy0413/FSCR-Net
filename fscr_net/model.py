import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18

from .BCR import BCR
from .EFSD import EFSD
from .RGHCR import RGHCR


class FSCRNet(nn.Module):
    """Shared ResNet-18 encoder with EFSD, BCR, and RGHCR."""

    def __init__(self, *, gamma=1.5, pretrained_backbone=False):
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained_backbone else None
        self.backbone = resnet18(weights=weights)
        self.backbone.fc = nn.Identity()

        channels = (512, 256, 128, 64)
        self.efsd = nn.ModuleList(EFSD(width) for width in channels)
        self.bcr = nn.ModuleList(BCR(width, gamma=gamma) for width in channels)
        decoder_width = 64
        self.transitions = nn.ModuleList(
            nn.ModuleDict({
                "temporal": nn.Sequential(
                    nn.Conv2d(width, decoder_width, 1, bias=False),
                    nn.BatchNorm2d(decoder_width),
                    nn.ReLU(inplace=True),
                ),
                "change": nn.Sequential(
                    nn.Conv2d(width, decoder_width, 1, bias=False),
                    nn.BatchNorm2d(decoder_width),
                    nn.ReLU(inplace=True),
                ),
            })
            for width in channels
        )
        self.decoder = RGHCR(decoder_width, channels)

    def _encode(self, image):
        backbone = self.backbone
        stem = backbone.relu(backbone.bn1(backbone.conv1(image)))
        fine = backbone.layer1(backbone.maxpool(stem))
        middle = backbone.layer2(fine)
        coarse = backbone.layer3(middle)
        deepest = backbone.layer4(coarse)
        return deepest, coarse, middle, fine

    def forward(self, first, second, *, gate_off=False):
        """Return the change probability mask and the four inconsistency maps."""
        scales = []
        inconsistency_maps = []
        for efsd, bcr, project, x1, x2 in zip(
            self.efsd, self.bcr, self.transitions,
            self._encode(first), self._encode(second), strict=True,
        ):
            y1, y2, structure1, structure2 = efsd(x1, x2)
            structure_difference = (structure1 - structure2).abs()
            change, inconsistency = bcr(y1, y2, structure_difference)
            inconsistency_maps.append(inconsistency)
            scales.append((
                project["temporal"](y1),
                project["temporal"](y2),
                project["change"](change),
                torch.zeros_like(inconsistency) if gate_off else inconsistency,
                structure_difference,
            ))

        logits = F.interpolate(
            self.decoder(scales), size=first.shape[-2:], mode="bilinear", align_corners=False
        )
        return logits.sigmoid(), inconsistency_maps
