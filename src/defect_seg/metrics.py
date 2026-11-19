"""Competition metric and per-class diagnostics.

    score = 0.70 * ForegroundDice + 0.20 * FalsePositiveScore + 0.10 * EmptyAccuracy

  ForegroundDice     mean Dice over (image, defect) pairs whose ground truth is NON-empty
  FalsePositiveScore 1 - mean predicted-area fraction over pairs whose ground truth is EMPTY
  EmptyAccuracy      fraction of empty-ground-truth pairs predicted completely empty

Everything is computed from three (N_images, 4) arrays per pair: predicted area,
true area and intersection. That keeps validation memory-light (no full masks kept).
"""

from __future__ import annotations

import numpy as np
import torch

from . import DEFECT_TYPES


def logits_to_probs(logits: torch.Tensor, mode: str) -> torch.Tensor:
    """-> (N, 4, H, W) defect probabilities. Softmax mode drops the background channel."""
    if mode == "sigmoid":
        return torch.sigmoid(logits)
    if mode == "softmax":
        return torch.softmax(logits, dim=1)[:, 1:]
    raise ValueError(f"Unknown mode {mode!r}")


def logits_to_masks(logits: torch.Tensor, mode: str, thresholds=0.5) -> torch.Tensor:
    """-> (N, 4, H, W) bool masks. Sigmoid: per-class thresholds. Softmax: argmax over 5 classes."""
    if mode == "sigmoid":
        thr = torch.as_tensor(thresholds, device=logits.device, dtype=torch.float32)
        thr = thr.view(1, -1, 1, 1) if thr.ndim else thr
        return torch.sigmoid(logits) >= thr
    if mode == "softmax":
        class_ids = logits.argmax(dim=1)
        return torch.stack([class_ids == c for c in range(1, logits.shape[1])], dim=1)
    raise ValueError(f"Unknown mode {mode!r}")


def pair_stats(pred: torch.Tensor, target: torch.Tensor):
    """Per (image, class) predicted area, true area and intersection, as (N, 4) numpy arrays."""
    pred, target = pred.bool(), target >= 0.5
    pa = pred.sum(dim=(2, 3))
    ta = target.sum(dim=(2, 3))
    it = (pred & target).sum(dim=(2, 3))
    return pa.cpu().numpy(), ta.cpu().numpy(), it.cpu().numpy()


def score_from_pairs(pa, ta, it, n_pixels: int, sample_weights=None) -> dict:
    """Competition score plus per-class Dice and pixel precision/recall/F1/IoU."""
    pa, ta, it = (np.asarray(a, dtype=np.float64) for a in (pa, ta, it))
    w = np.ones(len(pa)) if sample_weights is None else np.asarray(sample_weights, dtype=np.float64)
    W = np.repeat(w[:, None], pa.shape[1], axis=1)
    nonempty, empty = ta > 0, ta == 0
    dice = 2.0 * it / np.maximum(pa + ta, 1)

    fg_dice = float((W * dice)[nonempty].sum() / W[nonempty].sum()) if nonempty.any() else 0.0
    fp_score = float(1 - (W * pa / n_pixels)[empty].sum() / W[empty].sum()) if empty.any() else 1.0
    empty_acc = float((W * (pa == 0))[empty].sum() / W[empty].sum()) if empty.any() else 1.0

    out = {
        "competition_score": 0.70 * fg_dice + 0.20 * fp_score + 0.10 * empty_acc,
        "dice_score": fg_dice,
        "fp_score": fp_score,
        "empty_accuracy": empty_acc,
        "naive_dice": float(np.where(empty, (pa == 0).astype(float), dice).mean()),
    }
    for c, name in enumerate(DEFECT_TYPES):
        m = nonempty[:, c]
        tp = it[:, c].sum()
        fp = pa[:, c].sum() - tp
        fn = ta[:, c].sum() - tp
        out[f"dice_{name}"] = float(dice[m, c].mean()) if m.any() else 0.0
        out[f"pixel_precision_{name}"] = float(tp / (tp + fp)) if tp + fp else 0.0
        out[f"pixel_recall_{name}"] = float(tp / (tp + fn)) if tp + fn else 0.0
        out[f"pixel_f1_{name}"] = float(2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else 0.0
        out[f"pixel_iou_{name}"] = float(tp / (tp + fp + fn)) if tp + fp + fn else 0.0
        out[f"false_alarm_rate_{name}"] = float((pa[~m, c] > 0).mean()) if (~m).any() else 0.0
    out["macro_pixel_f1"] = float(np.mean([out[f"pixel_f1_{d}"] for d in DEFECT_TYPES]))
    return out


def competition_score_from_probs(probs, targets, thresholds=(0.5, 0.5, 0.5, 0.5)) -> float:
    """NumPy version on full arrays (N, 4, H, W); used for per-class threshold tuning."""
    probs, targets = np.asarray(probs), np.asarray(targets).astype(bool)
    pred = probs >= np.asarray(thresholds, dtype=float)[None, :, None, None]
    pa, ta = pred.sum(axis=(2, 3)), targets.sum(axis=(2, 3))
    it = (pred & targets).sum(axis=(2, 3))
    return score_from_pairs(pa, ta, it, n_pixels=probs.shape[-2] * probs.shape[-1])["competition_score"]
