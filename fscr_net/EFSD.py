import torch
from torch import nn
from torch.nn import functional as F


class EFSD(nn.Module):
    """Calibrate the two spectra and reconstruct their structural priors."""

    def __init__(self, channels):
        super().__init__()
        hidden = channels // 4
        self.bandwidth = nn.Sequential(
            nn.Linear(channels, channels // 2),
            nn.ReLU(inplace=True),
            nn.Linear(channels // 2, 1),
            nn.Softplus(),
        )
        self.attention = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),
            nn.Sigmoid(),
        )
        self.refine = nn.Conv2d(channels, channels, 3, padding=1, bias=False)

    @staticmethod
    def _calibrate(feature):
        # Scaling the complex coefficients preserves their original phase.
        spectrum = torch.fft.fftshift(
            torch.fft.fft2(feature, norm="ortho"), dim=(-2, -1)
        )
        mean_amplitude = spectrum.abs().mean(dim=(-2, -1), keepdim=True)
        return spectrum / torch.log1p(mean_amplitude).clamp_min(1e-6)

    def _reconstruct(self, feature, spectrum, gate):
        structure = torch.fft.ifft2(
            torch.fft.ifftshift(spectrum * gate, dim=(-2, -1)), norm="ortho"
        ).real
        descriptor = structure.mean(dim=(-2, -1)) + structure.amax(dim=(-2, -1))
        weight = self.attention(descriptor)[:, :, None, None]
        return self.refine(feature * weight + feature), structure

    def forward(self, first, second):
        first_spectrum = self._calibrate(first)
        second_spectrum = self._calibrate(second)
        first_descriptor = first_spectrum.abs().mean(dim=(-2, -1))
        second_descriptor = second_spectrum.abs().mean(dim=(-2, -1))
        bandwidth = self.bandwidth((first_descriptor + second_descriptor) * 0.5)
        bandwidth = bandwidth.clamp_min(1e-6)[:, :, None, None]

        height, width = first.shape[-2:]
        y = torch.arange(height, device=first.device, dtype=first.dtype) - height / 2
        x = torch.arange(width, device=first.device, dtype=first.dtype) - width / 2
        distance_squared = y[:, None].square() + x[None, :].square()
        gate = -torch.expm1(-distance_squared / (2 * bandwidth.square()))

        first_calibrated, first_structure = self._reconstruct(first, first_spectrum, gate)
        second_calibrated, second_structure = self._reconstruct(second, second_spectrum, gate)
        return first_calibrated, second_calibrated, first_structure, second_structure
