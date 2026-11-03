from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from torchvision.transforms import functional as TF

from utils import DEFECT_TYPES, rle_decode, build_area_aware_weights


# Keep augmentation settings in one place for easy experiment changes.
BRIGHTNESS_RANGE = (0.90, 1.10)
CONTRAST_RANGE = (0.90, 1.10)
HORIZONTAL_FLIP_PROB = 0.5
VERTICAL_FLIP_PROB = 0.0


class SurfaceDefectDataset(Dataset):
    """Loads one image and its four defect masks."""

    def __init__(self, image_ids, annotations_df, image_dir, transform=None,
                 augment=False):
        self.image_ids = list(image_ids)
        self.image_dir = Path(image_dir)
        self.transform = transform
        self.augment = augment
        self.rle_lookup = annotations_df.set_index(
            ["image_id", "defect_type"]
        )["mask_rle"].to_dict()

        expected_keys = {
            (image_id, defect_type)
            for image_id in self.image_ids
            for defect_type in DEFECT_TYPES
        }
        missing = expected_keys - self.rle_lookup.keys()
        if missing:
            raise ValueError(f"Missing {len(missing)} image/category annotations.")

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        image_path = self.image_dir / f"{image_id}.jpg"
        with Image.open(image_path) as img:
            image = img.convert("RGB")

        width, height = image.size
        masks = [
            rle_decode(self.rle_lookup[(image_id, defect_type)], height, width)
            for defect_type in DEFECT_TYPES
        ]
        mask = np.stack(masks, axis=0)

        if self.augment:
            if random.random() < HORIZONTAL_FLIP_PROB:
                image = TF.hflip(image)
                mask = np.flip(mask, axis=2).copy()
            if random.random() < VERTICAL_FLIP_PROB:
                image = TF.vflip(image)
                mask = np.flip(mask, axis=1).copy()

            image = TF.adjust_brightness(
                image, random.uniform(*BRIGHTNESS_RANGE)
            )
            image = TF.adjust_contrast(
                image, random.uniform(*CONTRAST_RANGE)
            )

        if self.transform is not None:
            image = self.transform(image)
        else:
            image = transforms.ToTensor()(image)

        return image, torch.from_numpy(mask).float()


def make_loaders(
    train_ids,
    val_ids,
    annotations_df,
    image_dir,
    train_transform,
    val_transform,
    batch_size=8,
    oversample_a_b=False,
    a_oversample_factor=2.0, # is 2.0
    b_oversample_factor=3.0, # is 3.0
    area_aware_sampling=False, # is true
    small_component_max_area=100, 
    small_ab_bonus=2.0,
    max_sample_weight=5.0,
    num_workers=0,
):
    """
    Build train/validation loaders.

    Sampling options:
      - area_aware_sampling=True: area-aware A/B sampling
      - oversample_a_b=True: existing A/B presence oversampling
      - both False: ordinary shuffled training

    Area-aware sampling takes precedence if both flags are True.
    """

    train_ds = SurfaceDefectDataset(
        train_ids,
        annotations_df,
        image_dir,
        transform=train_transform,
        augment=True,
    )

    val_ds = SurfaceDefectDataset(
        val_ids,
        annotations_df,
        image_dir,
        transform=val_transform,
        augment=False,
    )

    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": False,
    }

    if area_aware_sampling:
        weights = build_area_aware_weights(
            train_ids=train_ids,
            annotations_df=annotations_df,
            a_oversample_factor=a_oversample_factor,
            b_oversample_factor=b_oversample_factor,
            small_ab_bonus=small_ab_bonus,
            small_component_max_area=small_component_max_area,
            max_sample_weight=max_sample_weight,
        )

        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(
                weights,
                dtype=torch.double,
            ),
            num_samples=len(train_ids),
            replacement=True,
        )

        train_loader = DataLoader(
            train_ds,
            sampler=sampler,
            **loader_kwargs,
        )

        print("Using area-aware sampling")
        print(f"Small component threshold: {small_component_max_area} pixels")
        print(f"Small A/B bonus: {small_ab_bonus}")
        print(f"Sampling weight range: {weights.min():.2f} - {weights.max():.2f}")

    elif oversample_a_b:
        train_presence = (
            annotations_df[
                annotations_df["image_id"].isin(train_ids)
            ]
            .assign(
                is_positive=lambda df: (
                    df["mask_rle"]
                    .fillna("")
                    .astype(str)
                    .str.strip()
                    .ne("")
                )
            )
            .pivot_table(
                index="image_id",
                columns="defect_type",
                values="is_positive",
                aggfunc="max",
                fill_value=False,
            )
            .reindex(
                index=train_ids,
                columns=DEFECT_TYPES,
                fill_value=False,
            )
            .astype(bool)
        )

        weights = np.ones(len(train_ids), dtype=np.float64)

        weights += (
            a_oversample_factor - 1.0
        ) * train_presence["defect_a"].to_numpy()

        weights += (
            b_oversample_factor - 1.0
        ) * train_presence["defect_b"].to_numpy()

        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(weights, dtype=torch.double),
            num_samples=len(train_ids),
            replacement=True,
        )

        train_loader = DataLoader(
            train_ds,
            sampler=sampler,
            **loader_kwargs,
        )

        print("Using existing A/B presence oversampling")

    else:
        train_loader = DataLoader(
            train_ds,
            shuffle=True,
            **loader_kwargs,
        )

        print("Using ordinary shuffled training")

    val_loader = DataLoader(
        val_ds,
        shuffle=False,
        **loader_kwargs,
    )

    return train_ds, val_ds, train_loader, val_loader
