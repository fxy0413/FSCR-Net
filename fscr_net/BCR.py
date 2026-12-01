import torch
from torch import nn
from torch.nn import functional as F


class BCR(nn.Module):
    """Estimate directional inconsistency and refine each change feature."""

    def __init__(self, channels, *, gamma=1.5, structure_scale=0.10):
        super().__init__()
        self.gamma = gamma
        self.structure_scale = structure_scale

        self.interaction = nn.Sequential(
            nn.Conv2d(2 * channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.projection = nn.Conv2d(channels, 1, 1, bias=False)
        self.inconsistency_mlp = nn.Sequential(
            nn.Linear(1, 16),
            nn.ReLU(inplace=True),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )
        self.residual = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, first, second, structure_difference):
        forward = self.interaction(torch.cat((first, second), dim=1))
        backward = self.interaction(torch.cat((second, first), dim=1))
        consistency_residual = torch.linalg.vector_norm(forward + backward, dim=1, keepdim=True)
        discrepancy = F.relu(
            self.projection(forward.abs()) - self.gamma * self.projection(structure_difference)
        )
        mlp_input = consistency_residual * torch.exp(self.structure_scale * discrepancy)
        inconsistency = self.inconsistency_mlp(mlp_input.movedim(1, -1)).movedim(-1, 1)
        return (1 - inconsistency) * forward + self.residual(forward), inconsistency
