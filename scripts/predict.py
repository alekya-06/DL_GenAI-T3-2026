"""Inference: write a Kaggle submission, or score the identical pipeline on the validation split.

    # submission from an ensemble (or single-model) config
    python scripts/predict.py --config configs/ensembles/best_lb.yaml

    # same pipeline on the validation images -> competition score (checks the submission path)
    python scripts/predict.py --config configs/ensembles/best_lb.yaml --split val

Paths in the ensemble config can be overridden, e.g. --set data_dir=/kaggle/input/... output=submission.csv
"""

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from defect_seg import DEFECT_TYPES
from defect_seg.data import SurfaceDefectDataset, TestImageDataset, get_split, rle_decode, rle_encode
from defect_seg.inference import decide, group_probs, load_members
from defect_seg.metrics import pair_stats, score_from_pairs
from defect_seg.postprocess import apply_min_area
from defect_seg.utils import get_device, load_config

REPO_ROOT = _bootstrap.REPO_ROOT


def postprocess(masks: torch.Tensor, cfg: dict) -> np.ndarray:
    masks = masks.cpu().numpy().astype(np.uint8)
    min_area = cfg.get("min_area", 0)
    if min_area:
        masks = np.stack([apply_min_area(m, min_area) for m in masks])
    return masks


def run_test(cfg, members, device):
    data_dir = Path(cfg["data_dir"])
    sample = pd.read_csv(data_dir / "sample_submission.csv", dtype=str, keep_default_na=False)
    columns = ["ID", "image_id", "defect_type", "mask_rle"]
    assert sample.columns.tolist() == columns, sample.columns.tolist()
    ids = sample["image_id"].unique()
    loader = DataLoader(TestImageDataset(ids, data_dir / "test"), batch_size=cfg.get("batch_size", 8),
                        num_workers=cfg.get("num_workers", 2))
    cache = {}
    for images, batch_ids in loader:
        masks = postprocess(decide(group_probs(members, images.to(device)), cfg), cfg)
        cache.update(zip(batch_ids, masks))
        if len(cache) % 500 < len(batch_ids):
            print(f"  {len(cache)}/{len(ids)} images")

    channel = {d: i for i, d in enumerate(DEFECT_TYPES)}
    empty = cfg.get("empty_token", " ")     # a single space survives CSV round-trips as non-null
    sample["mask_rle"] = [rle_encode(cache[r.image_id][channel[r.defect_type]]) or empty
                          for r in sample.itertuples(index=False)]
    out = Path(cfg.get("output", "submission.csv"))
    sample[columns].to_csv(out, index=False)

    check = pd.read_csv(out, dtype=str, keep_default_na=False)
    assert len(check) == len(sample) and (check.groupby("image_id").size() == 4).all()
    assert not check.duplicated(["image_id", "defect_type"]).any()
    nonempty = (check["mask_rle"].str.strip() != "").groupby(check["defect_type"]).mean().round(4)
    print(f"saved {out} {check.shape}; non-empty rate per class: {nonempty.to_dict()}")


def run_val(cfg, members, device):
    data_dir = Path(cfg["data_dir"])
    ann = pd.read_csv(data_dir / "train.csv")
    ann["image_id"] = ann["image_id"].astype(str)
    _, val_ids = get_split(ann, cfg.get("split_dir"))
    loader = DataLoader(SurfaceDefectDataset(val_ids, ann, data_dir / "train"),
                        batch_size=cfg.get("batch_size", 8), num_workers=cfg.get("num_workers", 2))
    pa, ta, it = [], [], []
    rle_errors = 0
    for images, gt in loader:
        masks = postprocess(decide(group_probs(members, images.to(device)), cfg), cfg)
        for m in masks:                                   # check the RLE round trip like the submission does
            for c in range(4):
                rle_errors += int((rle_decode(rle_encode(m[c]), *m[c].shape) != m[c]).any())
        p, t, i = pair_stats(torch.from_numpy(masks), gt)
        pa.append(p); ta.append(t); it.append(i)
    metrics = score_from_pairs(np.concatenate(pa), np.concatenate(ta), np.concatenate(it), n_pixels=128 * 800)
    print(json.dumps({k: round(v, 5) for k, v in metrics.items()}, indent=2))
    print(f"VAL competition score = {metrics['competition_score']:.5f} | RLE round-trip errors: {rle_errors}")
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="configs/ensembles/*.yaml")
    ap.add_argument("--split", choices=["test", "val"], default="test")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    device = get_device()
    members = load_members(cfg, device, REPO_ROOT)
    with torch.inference_mode():
        (run_val if args.split == "val" else run_test)(cfg, members, device)


if __name__ == "__main__":
    main()
