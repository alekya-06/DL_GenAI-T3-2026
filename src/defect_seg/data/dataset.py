"""PyTorch datasets: training/validation (image + 4 masks) and test (image only)."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF

from .. import DEFECT_TYPES, IMAGENET_MEAN, IMAGENET_STD
from .rle import rle_decode


def build_transform(mean=IMAGENET_MEAN, std=IMAGENET_STD):
    """PIL image -> normalised float tensor (3, H, W)."""
    return transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)])


class SurfaceDefectDataset(Dataset):
    """Returns (image tensor (3,H,W), mask tensor (4,H,W)) for one image.

    Augmentations (train only) follow the experiments:
    horizontal flip (image + mask), and brightness / contrast jitter (image only).
    """

    def __init__(self, image_ids, annotations: pd.DataFrame, image_dir, transform=None,
                 augment: bool = False, hflip_p: float = 0.5, vflip_p: float = 0.0,
                 brightness=(0.90, 1.10), contrast=(0.90, 1.10)):
        self.image_ids = [str(i) for i in image_ids]
        self.image_dir = Path(image_dir)
        self.transform = transform or build_transform()
        self.augment = augment
        self.hflip_p, self.vflip_p = hflip_p, vflip_p
        self.brightness, self.contrast = brightness, contrast

        self.rle_lookup = annotations.set_index(["image_id", "defect_type"])["mask_rle"].to_dict()
        missing = {(i, d) for i in self.image_ids for d in DEFECT_TYPES} - self.rle_lookup.keys()
        if missing:
            raise ValueError(f"Missing {len(missing)} image/defect annotations.")

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        with Image.open(self.image_dir / f"{image_id}.jpg") as img:
            image = img.convert("RGB")
        width, height = image.size
        mask = np.stack([rle_decode(self.rle_lookup[(image_id, d)], height, width) for d in DEFECT_TYPES])

        if self.augment:
            if random.random() < self.hflip_p:
                image = TF.hflip(image)
                mask = np.flip(mask, axis=2).copy()
            if random.random() < self.vflip_p:
                image = TF.vflip(image)
                mask = np.flip(mask, axis=1).copy()
            if self.brightness:
                image = TF.adjust_brightness(image, random.uniform(*self.brightness))
            if self.contrast:
                image = TF.adjust_contrast(image, random.uniform(*self.contrast))

        return self.transform(image), torch.from_numpy(mask).float()


class TestImageDataset(Dataset):
    """Returns (image tensor, image_id) for inference."""

    def __init__(self, image_ids, image_dir, transform=None):
        self.image_ids = [str(i) for i in image_ids]
        self.image_dir = Path(image_dir)
        self.transform = transform or build_transform()

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        with Image.open(self.image_dir / f"{image_id}.jpg") as img:
            return self.transform(img.convert("RGB")), image_id
