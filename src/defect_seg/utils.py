"""Helper functions: RLE, metrics, test-time augmentation, post-processing, seeding."""
import random

import numpy as np
import torch
from scipy import ndimage


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------- run-length encoding (column-major, 1-based starts) ----------------
def rle_decode(rle, height, width):
    """RLE string -> binary (height, width) uint8 mask. Empty / NaN -> all zeros."""
    mask = np.zeros(height * width, dtype=np.uint8)
    if isinstance(rle, str) and rle.strip():
        values = np.asarray(rle.split(), dtype=np.int64)
        for start, length in zip(values[0::2] - 1, values[1::2]):
            mask[start:start + length] = 1
    return mask.reshape((height, width), order="F")


def rle_encode(mask):
    """Binary mask -> RLE string. An empty mask gives '' (write ' ' in the submission)."""
    pixels = np.asarray(mask, dtype=np.uint8).flatten(order="F")
    pixels = np.concatenate(([0], pixels, [0]))
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(map(str, runs))


# ---------------- metrics ----------------
def dice_score(pred, true, eps=1e-7):
    pred, true = np.asarray(pred, bool), np.asarray(true, bool)
    return (2 * (pred & true).sum() + eps) / (pred.sum() + true.sum() + eps)


def iou_score(pred, true, eps=1e-7):
    pred, true = np.asarray(pred, bool), np.asarray(true, bool)
    inter = (pred & true).sum()
    return (inter + eps) / (pred.sum() + true.sum() - inter + eps)


def score_from_pairs(pred_area, true_area, inter, image_pixels=128 * 800):
    """Competition score from per-(image, defect) pixel counts, each array of shape (N, 4).
    Returns (score, foreground_dice, fp_score, empty_accuracy)."""
    pa, ta, it = (np.asarray(a, dtype=float) for a in (pred_area, true_area, inter))
    nonempty, empty = ta > 0, ta == 0
    dice = (2.0 * it[nonempty] / np.maximum(pa[nonempty] + ta[nonempty], 1)).mean()
    fp = 1.0 - (pa[empty] / image_pixels).mean()
    empty_acc = (pa[empty] == 0).mean()
    return 0.7 * dice + 0.2 * fp + 0.1 * empty_acc, dice, fp, empty_acc


# ---------------- inference helpers ----------------
@torch.no_grad()
def softmax_tta(model, x, flip=True):
    """Class probabilities (B, C, H, W); with flip=True averages the image and its horizontal mirror."""
    p = torch.softmax(model(x), dim=1)
    if flip:
        p = 0.5 * (p + torch.softmax(model(x.flip(-1)), dim=1).flip(-1))
    return p


def filter_small_components(mask, min_area=10):
    """Remove connected components (8-connectivity) smaller than min_area pixels."""
    mask = np.asarray(mask).astype(bool)
    labels, n = ndimage.label(mask, structure=np.ones((3, 3)))
    if n == 0:
        return mask.astype(np.uint8)
    keep = np.bincount(labels.ravel()) >= min_area
    keep[0] = False
    return keep[labels].astype(np.uint8)