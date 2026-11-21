import random
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import functional as TF

from .utils import rle_decode

DEFECT_TYPES = ["defect_a", "defect_b", "defect_c", "defect_d"]
IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

# augmentation settings
BRIGHTNESS_RANGE, CONTRAST_RANGE, HFLIP_PROB = (0.90, 1.10), (0.90, 1.10), 0.5
AFFINE_PROB, SCALE_RANGE, SHIFT_FRAC = 0.7, (0.85, 1.15), 0.10
GAMMA_PROB, GAMMA_RANGE = 0.5, (0.80, 1.25)
NOISE_PROB, NOISE_STD, BLUR_PROB = 0.3, 6.0, 0.2


def image_transform():
    return transforms.Compose([transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def make_split(train_csv, seed=42, test_size=0.20):
    """Stratified train/validation split of IMAGE ids by which defect types they contain.
    seed 42 gives the 9114 / 2279 split used by every run."""
    presence = (train_csv.assign(has=train_csv["mask_rle"].notna())
                .pivot(index="image_id", columns="defect_type", values="has")
                .reindex(columns=DEFECT_TYPES).fillna(False).astype(int))
    strata = presence.astype(str).agg("".join, axis=1)
    counts = strata.value_counts()
    can_stratify = len(counts) > 1 and int(counts.min()) >= 2
    return train_test_split(presence.index.to_numpy(), test_size=test_size, random_state=seed,
                            stratify=strata if can_stratify else None)


def has_small_component(rle, height, width, max_area=100):
    """True if the mask has a connected component of at most max_area pixels."""
    if not isinstance(rle, str) or not rle.strip():
        return False
    mask = rle_decode(rle, int(height), int(width))
    if mask.sum() == 0:
        return False
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    return bool(np.any(stats[1:, cv2.CC_STAT_AREA] <= max_area))


def build_area_aware_weights(train_ids, annotations, a_factor=1.5, b_factor=1.5,
                             small_bonus=2.0, small_area=100, max_weight=5.0):
    """Sampling weight per image: 1, +0.5 per defect A or B present, +2 per small A/B component, capped at 5."""
    train_ids = list(train_ids)
    weights = {i: 1.0 for i in train_ids}
    rows = annotations[annotations["image_id"].isin(set(train_ids)) & annotations["defect_type"].isin(["defect_a", "defect_b"])]
    for r in rows.itertuples(index=False):
        if not isinstance(r.mask_rle, str) or not r.mask_rle.strip():
            continue
        weights[r.image_id] += (a_factor if r.defect_type == "defect_a" else b_factor) - 1.0
        if has_small_component(r.mask_rle, r.height, r.width, small_area):
            weights[r.image_id] += small_bonus
    return np.clip(np.array([weights[i] for i in train_ids], dtype=np.float64), 1.0, max_weight)


def masks_to_class_ids(masks):
    """(N, 4, H, W) binary masks -> (N, H, W) labels 0..4 (0 = background). Fails if two masks overlap."""
    binary = masks >= 0.5
    if torch.any(binary.sum(dim=1) > 1):
        raise ValueError("Overlapping defect masks: softmax needs mutually exclusive labels.")
    ids = torch.zeros(masks.shape[0], *masks.shape[2:], dtype=torch.long, device=masks.device)
    for c in range(4):
        ids[binary[:, c]] = c + 1
    return ids


def random_affine(image_np, mask_np):
    """Random scale + shift applied identically to the image (linear) and the masks (nearest neighbour)."""
    h, w = image_np.shape[:2]
    s = random.uniform(*SCALE_RANGE)
    tx, ty = random.uniform(-SHIFT_FRAC, SHIFT_FRAC) * w, random.uniform(-SHIFT_FRAC, SHIFT_FRAC) * h
    M = np.array([[s, 0, (1 - s) * w / 2 + tx], [0, s, (1 - s) * h / 2 + ty]], dtype=np.float32)
    img = cv2.warpAffine(image_np, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    msk = np.stack([cv2.warpAffine(m, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                    for m in mask_np])
    return img, msk


class SurfaceDefectDataset(Dataset):
    """One item = (image (3, H, W) float, masks (4, H, W) float), one mask channel per defect type.
    augment=True: flip, brightness, contrast. strong=True adds scale/shift, noise, blur and gamma."""

    def __init__(self, image_ids, annotations, image_dir, transform=None, augment=False, strong=False):
        self.image_ids = list(image_ids)
        self.image_dir = Path(image_dir)
        self.transform = transform or image_transform()
        self.augment, self.strong = augment, strong
        self.rle = annotations.set_index(["image_id", "defect_type"])["mask_rle"].to_dict()
        missing = {(i, d) for i in self.image_ids for d in DEFECT_TYPES} - self.rle.keys()
        if missing:
            raise ValueError(f"{len(missing)} image/defect annotations are missing")

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        with Image.open(self.image_dir / f"{image_id}.jpg") as im:
            image = im.convert("RGB")
        w, h = image.size
        mask = np.stack([rle_decode(self.rle[(image_id, d)], h, w) for d in DEFECT_TYPES])

        if self.augment:
            img = np.array(image)
            if random.random() < HFLIP_PROB:                      # geometry: image AND mask
                img, mask = np.ascontiguousarray(img[:, ::-1]), np.ascontiguousarray(mask[:, :, ::-1])
            if self.strong:
                if random.random() < AFFINE_PROB:
                    img, mask = random_affine(img, mask)
                if random.random() < NOISE_PROB:                  # pixel values: image only
                    img = np.clip(img.astype(np.float32) + np.random.normal(0, NOISE_STD, img.shape), 0, 255).astype(np.uint8)
                if random.random() < BLUR_PROB:
                    img = cv2.GaussianBlur(img, (3, 3), 0.8)
            image = Image.fromarray(img)
            image = TF.adjust_brightness(image, random.uniform(*BRIGHTNESS_RANGE))
            image = TF.adjust_contrast(image, random.uniform(*CONTRAST_RANGE))
            if self.strong and random.random() < GAMMA_PROB:
                image = TF.adjust_gamma(image, random.uniform(*GAMMA_RANGE))

        return self.transform(image), torch.from_numpy(np.ascontiguousarray(mask)).float()