"""Tune per-class thresholds (and the softmax/sigmoid blend weight) on the validation split.

    python scripts/tune_postprocess.py --config configs/ensembles/best_lb.yaml \
        --blend-grid 0.5 0.6 0.7 0.8 0.9 1.0

No probability maps are stored: for every batch the pair statistics are accumulated for
each (blend weight, threshold) candidate, so memory stays small. Results are printed and
written to reports/tuning/<config name>.json; copy the winners into the ensemble config.
"""

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from defect_seg.data import SurfaceDefectDataset, get_split
from defect_seg.inference import blended_probs, group_probs, load_members
from defect_seg.postprocess import threshold_grid_stats, tune_thresholds
from defect_seg.utils import get_device, load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--threshold-grid", type=float, nargs="*",
                    default=[round(x, 2) for x in np.arange(0.20, 0.81, 0.05)])
    ap.add_argument("--blend-grid", type=float, nargs="*", default=None,
                    help="softmax weight candidates (sigmoid weight = 1 - w); needs both groups")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    device = get_device()
    members = load_members(cfg, device, _bootstrap.REPO_ROOT)
    data_dir = Path(cfg["data_dir"])
    ann = pd.read_csv(data_dir / "train.csv")
    ann["image_id"] = ann["image_id"].astype(str)
    _, val_ids = get_split(ann, cfg.get("split_dir"))
    loader = DataLoader(SurfaceDefectDataset(val_ids, ann, data_dir / "train"),
                        batch_size=cfg.get("batch_size", 8), num_workers=cfg.get("num_workers", 2))

    groups_present = {m.mode for m in members}
    if args.blend_grid and groups_present != {"softmax", "sigmoid"}:
        raise SystemExit("--blend-grid needs both softmax and sigmoid members")
    blend_grid = args.blend_grid or [None]

    stats = {w: [] for w in blend_grid}
    with torch.inference_mode():
        for images, gt in loader:
            groups = group_probs(members, images.to(device))
            for w in blend_grid:
                weights = cfg.get("blend", {"softmax": 1.0, "sigmoid": 1.0}) if w is None \
                    else {"softmax": w, "sigmoid": 1.0 - w}
                probs = blended_probs(groups, weights)
                # reduce to pair statistics right away: only one batch of probabilities is ever held
                stats[w].append(threshold_grid_stats([(probs, gt.to(device))], args.threshold_grid))

    results = []
    for w in blend_grid:
        pa = np.concatenate([s[0] for s in stats[w]])
        ta = np.concatenate([s[1] for s in stats[w]])
        it = np.concatenate([s[2] for s in stats[w]])
        thr, best, at_half = tune_thresholds(pa, ta, it, args.threshold_grid, n_pixels=128 * 800)
        results.append({"softmax_weight": w, "thresholds": thr, "score": best, "score_at_0.5": at_half})
        print(f"blend={w}: score@0.5={at_half:.5f} tuned={best:.5f} thresholds={thr}")

    best = max(results, key=lambda r: r["score"])
    print("BEST:", best)
    out = Path("reports/tuning") / f"{Path(args.config).stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"results": results, "best": best}, indent=2))
    print("written", out)
    print("Note: thresholds tuned on the validation split are optimistic on that same split.")


if __name__ == "__main__":
    main()
