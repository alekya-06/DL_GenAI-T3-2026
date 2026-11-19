"""Loss functions. Every loss here has the signature  loss(logits, masks) -> scalar tensor,
where `masks` is always the (N, 4, H, W) binary target. Softmax losses convert the masks
to class IDs internally, so the training loop never needs to know which head is used.

Pick a loss by name in the config (`loss.name`), see LOSSES at the bottom.
"""

from __future__ import annotations

from functools import partial

import torch
import torch.nn.functional as F


# ----------------------------------------------------------------------------- targets
def masks_to_class_ids(masks: torch.Tensor, overlap_tolerance: int = 0) -> torch.Tensor:
    """(N, 4, H, W) binary masks -> (N, H, W) labels in 0..4 (0 = background).

    Valid because the EDA found zero pixel-level overlap between defect classes."""
    binary = masks >= 0.5
    if torch.any(binary.sum(dim=1) > 1 + overlap_tolerance):
        raise ValueError("Overlapping defect masks: softmax needs mutually exclusive labels.")
    class_ids = torch.zeros(masks.shape[0], masks.shape[2], masks.shape[3], dtype=torch.long, device=masks.device)
    for c in range(masks.shape[1]):
        class_ids[binary[:, c]] = c + 1
    return class_ids


# ----------------------------------------------------------------------------- sigmoid (4-channel) losses
def bce_dice_weighted(logits, masks, class_weights=(2.0, 2.0, 1.0, 1.0),
                      bce_weight=0.5, dice_weight=0.5, eps=1e-7):
    """Per-class BCE + batch-level soft Dice, combined with class weights (A and B up-weighted)."""
    masks = masks.float()
    bce = F.binary_cross_entropy_with_logits(logits, masks, reduction="none").mean(dim=(0, 2, 3))
    probs = torch.sigmoid(logits)
    inter = (probs * masks).sum(dim=(0, 2, 3))
    denom = probs.sum(dim=(0, 2, 3)) + masks.sum(dim=(0, 2, 3))
    dice_loss = 1 - (2 * inter + eps) / (denom + eps)
    w = torch.as_tensor(class_weights, device=logits.device, dtype=logits.dtype)
    w = w / w.sum()
    return (w * (bce_weight * bce + dice_weight * dice_loss)).sum()


def bce_dice(logits, masks, bce_weight=0.5, dice_weight=0.5, smooth=1.0, mode="batch"):
    """BCE + soft Dice.

    mode="image": Dice per (image, class) pair, averaged over all pairs.
    mode="batch": Dice per class over the whole batch, averaged over classes present in the batch.
    """
    masks = masks.float()
    bce = F.binary_cross_entropy_with_logits(logits, masks)
    probs = torch.sigmoid(logits)
    if mode == "image":
        dims = (2, 3)
        dice = (2 * (probs * masks).sum(dims) + smooth) / (probs.sum(dims) + masks.sum(dims) + smooth)
        dice_loss = (1 - dice).mean()
    elif mode == "batch":
        dims = (0, 2, 3)
        pos = masks.sum(dims)
        dice = (2 * (probs * masks).sum(dims) + smooth) / (probs.sum(dims) + pos + smooth)
        present = pos > 0
        dice_loss = (1 - dice)[present].mean() if bool(present.any()) else logits.sum() * 0.0
    else:
        raise ValueError(f"Unknown Dice mode {mode!r}")
    return bce_weight * bce + dice_weight * dice_loss


def competition_surrogate(logits, masks, smooth=1e-6, bce_weight=0.05):
    """Differentiable stand-in for the 0.7 FG-Dice + 0.2 FP + 0.1 empty-accuracy metric."""
    masks = masks.float()
    probs = torch.sigmoid(logits)
    gt_area = masks.sum(dim=(-2, -1))
    nonempty, empty = gt_area > 0, gt_area == 0
    inter = (probs * masks).sum(dim=(-2, -1))
    dice = (2 * inter + smooth) / (probs.sum(dim=(-2, -1)) + gt_area + smooth)
    zero = logits.sum() * 0.0
    fg = 1 - dice[nonempty].mean() if nonempty.any() else zero
    fp_mean = probs.mean(dim=(-2, -1))[empty].mean() if empty.any() else zero
    fp_max = probs.amax(dim=(-2, -1))[empty].mean() if empty.any() else zero
    bce = F.binary_cross_entropy_with_logits(logits, masks)
    return 0.70 * fg + 0.20 * fp_mean + 0.10 * fp_max + bce_weight * bce


def _focal_per_class(logits, masks, alpha=(0.75, 0.75, 0.5, 0.5), gamma=2.0, min_norm=100.0):
    masks = masks.float()
    bce = F.binary_cross_entropy_with_logits(logits, masks, reduction="none")
    p = torch.sigmoid(logits)
    p_t = p * masks + (1 - p) * (1 - masks)
    a = torch.as_tensor(alpha, device=logits.device, dtype=logits.dtype).view(1, -1, 1, 1)
    a_t = a * masks + (1 - a) * (1 - masks)
    focal = a_t * (1 - p_t) ** gamma * bce
    return focal.sum(dim=(0, 2, 3)) / masks.sum(dim=(0, 2, 3)).clamp(min=min_norm)


def _tversky_per_class(logits, masks, alpha=(0.3, 0.3, 0.5, 0.5), beta=(0.7, 0.7, 0.5, 0.5),
                       gamma=1.0, smooth=1.0):
    masks = masks.float()
    p = torch.sigmoid(logits)
    tp = (p * masks).sum(dim=(0, 2, 3))
    fp = (p * (1 - masks)).sum(dim=(0, 2, 3))
    fn = ((1 - p) * masks).sum(dim=(0, 2, 3))
    a = torch.as_tensor(alpha, device=logits.device, dtype=logits.dtype)
    b = torch.as_tensor(beta, device=logits.device, dtype=logits.dtype)
    return (1.0 - (tp + smooth) / (tp + a * fp + b * fn + smooth)) ** gamma


def focal_tversky(logits, masks, class_weights=(2.0, 2.0, 1.0, 1.0), focal_weight=0.5, tversky_weight=0.5):
    """Focal loss + Tversky loss (beta > alpha penalises missed A/B pixels more than false alarms)."""
    w = torch.as_tensor(class_weights, device=logits.device, dtype=logits.dtype)
    w = w / w.sum()
    return (w * (focal_weight * _focal_per_class(logits, masks)
                 + tversky_weight * _tversky_per_class(logits, masks))).sum()


# ----------------------------------------------------------------------------- softmax (5-channel) losses
def _softmax_parts(logits, masks):
    class_ids = masks_to_class_ids(masks)
    ce = F.cross_entropy(logits, class_ids)
    probs = torch.softmax(logits, dim=1)[:, 1:]                                   # drop background
    one_hot = F.one_hot(class_ids, num_classes=logits.shape[1]).permute(0, 3, 1, 2)[:, 1:].float()
    return ce, probs, one_hot


def ce_dice(logits, masks, dice_weight=0.5, eps=1e-7):
    """5-class cross-entropy + batch-level foreground soft Dice (mean over the 4 defect classes)."""
    ce, probs, one_hot = _softmax_parts(logits, masks)
    inter = (probs * one_hot).sum(dim=(0, 2, 3))
    denom = probs.sum(dim=(0, 2, 3)) + one_hot.sum(dim=(0, 2, 3))
    dice_loss = 1.0 - ((2.0 * inter + eps) / (denom + eps)).mean()
    return (1.0 - dice_weight) * ce + dice_weight * dice_loss


def ce_pairdice(logits, masks, dice_weight=0.5, eps=1e-7):
    """5-class cross-entropy + per-(image, defect) Dice averaged ONLY over non-empty pairs.

    Mirrors the competition's foreground Dice. Empty pairs get no Dice gradient; the
    cross-entropy term is what suppresses false alarms on them."""
    ce, probs, one_hot = _softmax_parts(logits, masks)
    inter = (probs * one_hot).sum(dim=(2, 3))
    true_area = one_hot.sum(dim=(2, 3))
    dice = (2.0 * inter + eps) / (probs.sum(dim=(2, 3)) + true_area + eps)
    nonempty = true_area > 0
    dice_loss = (1.0 - dice[nonempty]).mean() if nonempty.any() else logits.sum() * 0.0
    return (1.0 - dice_weight) * ce + dice_weight * dice_loss


# ----------------------------------------------------------------------------- registry
LOSSES = {
    # sigmoid head
    "bce_dice_weighted": bce_dice_weighted,
    "bce_dice_image": partial(bce_dice, mode="image"),
    "bce_dice_batch": partial(bce_dice, mode="batch"),
    "competition_surrogate": competition_surrogate,
    "focal_tversky": focal_tversky,
    # softmax head
    "ce_dice": ce_dice,
    "ce_pairdice": ce_pairdice,
}
SOFTMAX_LOSSES = {"ce_dice", "ce_pairdice"}


def get_loss(name: str, mode: str, **kwargs):
    if name not in LOSSES:
        raise ValueError(f"Unknown loss {name!r}; choose from {sorted(LOSSES)}")
    if (name in SOFTMAX_LOSSES) != (mode == "softmax"):
        raise ValueError(f"Loss {name!r} does not match a {mode} head")
    fn = partial(LOSSES[name], **kwargs) if kwargs else LOSSES[name]
    return fn
