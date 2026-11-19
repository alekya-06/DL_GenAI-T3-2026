"""Preprocessing: build the fixed train/validation split and a per-image annotation summary.

    python scripts/make_splits.py --data-dir data/raw/public --out data/splits

Writes train_ids.csv, val_ids.csv and image_summary.csv (defect presence, area, small-component
flags). Every training run reads the same split from here, so results are comparable.
"""

import argparse

import _bootstrap  # noqa: F401
import pandas as pd

from defect_seg import DEFECT_TYPES
from defect_seg.data import presence_table, rle_decode, save_split, stratified_split
from defect_seg.data.sampling import has_small_component


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/raw/public")
    ap.add_argument("--out", default="data/splits")
    ap.add_argument("--val-size", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    ann = pd.read_csv(f"{args.data_dir}/train.csv")
    train_ids, val_ids = stratified_split(ann, val_size=args.val_size, seed=args.seed)
    save_split(train_ids, val_ids, args.out)

    presence = presence_table(ann)
    area = {d: {} for d in DEFECT_TYPES}
    small = {d: {} for d in DEFECT_TYPES}
    for r in ann.itertuples(index=False):
        m = rle_decode(r.mask_rle, int(r.height), int(r.width))
        area[r.defect_type][r.image_id] = int(m.sum())
        small[r.defect_type][r.image_id] = has_small_component(r.mask_rle, r.height, r.width)
    summary = presence.rename(columns=lambda c: f"has_{c}")
    for d in DEFECT_TYPES:
        summary[f"area_{d}"] = pd.Series(area[d])
        summary[f"small_{d}"] = pd.Series(small[d])
    summary["split"] = "train"
    summary.loc[summary.index.isin(set(val_ids)), "split"] = "val"
    summary.to_csv(f"{args.out}/image_summary.csv")

    print(f"train={len(train_ids)} val={len(val_ids)} -> {args.out}")
    print("prevalence (train / val):")
    print(pd.DataFrame({"train": presence.loc[train_ids].mean(), "val": presence.loc[val_ids].mean()}).round(4))


if __name__ == "__main__":
    main()
