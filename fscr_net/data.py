from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import ColorJitter
from torchvision.transforms import functional as TF


DATASETS = ("CLCD", "GoogleBuilding", "LEV", "BCDD", "DSIFN", "SECOND")
IMAGE_EXTENSIONS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}


def _files_by_stem(folder):
    files = {}
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            if path.stem in files:
                raise ValueError(f"Duplicate sample stem {path.stem!r} in {folder}")
            files[path.stem] = path
    return files


class ChangeDataset(Dataset):
    """Load matched RGB image pairs and binary change masks."""

    def __init__(self, split_dir, *, image_size=512, augment=False):
        split_dir = Path(split_dir)
        first, second, masks = (
            _files_by_stem(split_dir / name) for name in ("A", "B", "label")
        )
        if not first or first.keys() != second.keys() or first.keys() != masks.keys():
            counts = (len(first), len(second), len(masks))
            raise ValueError(f"Expected matching A/B/label stems in {split_dir}. Found {counts}.")
        self.samples = [(first[stem], second[stem], masks[stem]) for stem in first]
        self.size = (image_size, image_size)
        self.augment = augment
        self.color_jitter = ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        first_path, second_path, mask_path = self.samples[index]
        with Image.open(first_path) as image:
            first = image.convert("RGB").resize(self.size, Image.Resampling.BILINEAR)
        with Image.open(second_path) as image:
            second = image.convert("RGB").resize(self.size, Image.Resampling.BILINEAR)
        with Image.open(mask_path) as image:
            mask = image.resize(self.size, Image.Resampling.NEAREST)
        if self.augment:
            if torch.rand(()) < 0.5:
                first, second, mask = [TF.hflip(item) for item in (first, second, mask)]
            if torch.rand(()) < 0.5:
                first, second, mask = [TF.vflip(item) for item in (first, second, mask)]

        pair = torch.stack([TF.to_tensor(first), TF.to_tensor(second)])
        if self.augment:
            pair = self.color_jitter(pair)
        pair = pair.mul_(2).sub_(1)

        pixels = np.asarray(mask)
        binary = pixels != 0
        if pixels.ndim != 2 or not (np.all((pixels == 0) | (pixels == 1))
                                   or np.all((pixels == 0) | (pixels == 255))):
            raise ValueError(f"Expected a single-channel binary mask (0/1 or 0/255) at {mask_path}")
        target = torch.from_numpy(binary).unsqueeze(0).float()
        return pair[0], pair[1], target, first_path.stem
