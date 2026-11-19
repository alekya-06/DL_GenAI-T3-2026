"""Per-image sampling weights for WeightedRandomSampler (class-imbalance handling)."""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from .. import DEFECT_TYPES
from .rle import rle_decode


def has_small_component(rle, height: int, width: int, max_area: int = 100) -> bool:
    """True if the mask has at least one 8-connected component with <= max_area pixels."""
    if not isinstance(rle, str) or not rle.strip():
        return False
    mask = rle_decode(rle, int(height), int(width))
    if mask.sum() == 0:
        return False
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    return bool(np.any(stats[1:, cv2.CC_STAT_AREA] <= max_area))


def build_area_aware_weights(
    train_ids,
    annotations: pd.DataFrame,
    a_oversample_factor: float = 1.5,
    b_oversample_factor: float = 1.5,
    small_ab_bonus: float = 2.0,
    small_component_max_area: int = 100,
    max_sample_weight: float = 5.0,
) -> np.ndarray:
    """Weight = 1 + (A factor - 1)[A present] + (B factor - 1)[B present]
                  + small_ab_bonus for each A/B mask with a small component,
    clipped to [1, max_sample_weight]. Order follows `train_ids`."""
    for col in ("height", "width"):
        if col not in annotations.columns:
            raise ValueError(f"annotations need a '{col}' column for area-aware sampling")

    train_ids = list(train_ids)
    weights = {image_id: 1.0 for image_id in train_ids}
    rows = annotations[
        annotations["image_id"].isin(set(train_ids))
        & annotations["defect_type"].isin(["defect_a", "defect_b"])
    ]
    for row in rows.itertuples(index=False):
        if not isinstance(row.mask_rle, str) or not row.mask_rle.strip():
            continue
        factor = a_oversample_factor if row.defect_type == "defect_a" else b_oversample_factor
        weights[row.image_id] += factor - 1.0
        if has_small_component(row.mask_rle, row.height, row.width, small_component_max_area):
            weights[row.image_id] += small_ab_bonus

    out = np.clip(np.asarray([weights[i] for i in train_ids], dtype=np.float64), 1.0, max_sample_weight)
    if not np.isfinite(out).all() or (out <= 0).any():
        raise ValueError("Sampling weights must be finite and positive.")
    return out


def build_ab_presence_weights(train_ids, annotations: pd.DataFrame,
                              a_oversample_factor: float = 2.0,
                              b_oversample_factor: float = 3.0) -> np.ndarray:
    """Simpler variant: weight = 1 + (A-1)[A present] + (B-1)[B present]."""
    presence = (
        annotations[annotations["image_id"].isin(set(train_ids))]
        .assign(pos=lambda df: df["mask_rle"].fillna("").astype(str).str.strip().ne(""))
        .pivot_table(index="image_id", columns="defect_type", values="pos", aggfunc="max", fill_value=False)
        .reindex(index=list(train_ids), columns=DEFECT_TYPES, fill_value=False)
        .astype(bool)
    )
    w = np.ones(len(train_ids), dtype=np.float64)
    w += (a_oversample_factor - 1.0) * presence["defect_a"].to_numpy()
    w += (b_oversample_factor - 1.0) * presence["defect_b"].to_numpy()
    return w
