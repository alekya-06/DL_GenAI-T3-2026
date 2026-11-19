"""Stratified train/validation split on image IDs (never on annotation rows).

Every experiment in this project uses the same split: 80/20, random_state=42,
stratified on the 4-bit defect-presence combination of each image.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .. import DEFECT_TYPES


def presence_table(annotations: pd.DataFrame) -> pd.DataFrame:
    """One row per image, one 0/1 column per defect type."""
    return (
        annotations.assign(has_defect=annotations["mask_rle"].notna())
        .pivot(index="image_id", columns="defect_type", values="has_defect")
        .reindex(columns=DEFECT_TYPES)
        .fillna(False)
        .astype(int)
    )


def stratified_split(annotations: pd.DataFrame, val_size: float = 0.20, seed: int = 42):
    """Return (train_ids, val_ids) as numpy arrays of image IDs."""
    presence = presence_table(annotations)
    strata = presence.astype(str).agg("".join, axis=1)
    counts = strata.value_counts()
    can_stratify = len(counts) > 1 and int(counts.min()) >= 2
    if not can_stratify:
        warnings.warn("A defect combination has < 2 images; falling back to an unstratified split.")

    train_ids, val_ids = train_test_split(
        presence.index.to_numpy(),
        test_size=val_size,
        random_state=seed,
        stratify=strata if can_stratify else None,
    )
    assert not set(train_ids) & set(val_ids), "train/val overlap"
    return train_ids, val_ids


def save_split(train_ids, val_ids, out_dir: str | Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.Series(train_ids, name="image_id").to_csv(out_dir / "train_ids.csv", index=False)
    pd.Series(val_ids, name="image_id").to_csv(out_dir / "val_ids.csv", index=False)


def load_split(split_dir: str | Path):
    split_dir = Path(split_dir)
    train_ids = pd.read_csv(split_dir / "train_ids.csv")["image_id"].astype(str).to_numpy()
    val_ids = pd.read_csv(split_dir / "val_ids.csv")["image_id"].astype(str).to_numpy()
    return train_ids, val_ids


def get_split(annotations: pd.DataFrame, split_dir=None, val_size=0.20, seed=42):
    """Load a saved split if it exists, otherwise compute it (deterministically)."""
    if split_dir is not None and (Path(split_dir) / "train_ids.csv").exists():
        return load_split(split_dir)
    return stratified_split(annotations, val_size=val_size, seed=seed)


__all__ = ["presence_table", "stratified_split", "save_split", "load_split", "get_split"]
