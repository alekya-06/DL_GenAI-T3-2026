"""Segmentation losses. Logits are (B, C, H, W); targets are class ids (B, H, W) for the softmax losses."""
import torch
import torch.nn.functional as F


def _defect_probs_and_targets(logits, class_targets):
    probs = torch.softmax(logits, dim=1)[:, 1:]                                        # drop background
    one_hot = F.one_hot(class_targets, num_classes=5).permute(0, 3, 1, 2)[:, 1:].float()
    return probs, one_hot


def ce_dice_loss(logits, class_targets, dice_weight=0.5, eps=1e-7):
    """Cross-entropy + foreground Dice pooled over the whole batch, one Dice per defect class."""
    class_targets = class_targets.long()
    ce = F.cross_entropy(logits, class_targets)
    probs, one_hot = _defect_probs_and_targets(logits, class_targets)
    inter = (probs * one_hot).sum(dim=(0, 2, 3))
    denom = probs.sum(dim=(0, 2, 3)) + one_hot.sum(dim=(0, 2, 3))
    dice_loss = 1.0 - ((2.0 * inter + eps) / (denom + eps)).mean()
    return (1.0 - dice_weight) * ce + dice_weight * dice_loss


def ce_pairdice_loss(logits, class_targets, dice_weight=0.5, eps=1e-7):
    """Cross-entropy + Dice per (image, defect) pair, averaged only over pairs whose truth is non-empty.
    This mirrors the competition's foreground Dice."""
    class_targets = class_targets.long()
    ce = F.cross_entropy(logits, class_targets)
    probs, one_hot = _defect_probs_and_targets(logits, class_targets)
    inter = (probs * one_hot).sum(dim=(2, 3))
    true_area = one_hot.sum(dim=(2, 3))
    dice = (2.0 * inter + eps) / (probs.sum(dim=(2, 3)) + true_area + eps)
    nonempty = true_area > 0
    dice_loss = (1.0 - dice[nonempty]).mean() if nonempty.any() else logits.sum() * 0.0
    return (1.0 - dice_weight) * ce + dice_weight * dice_loss


def bce_dice_loss(logits, targets, bce_weight=0.5, dice_weight=0.5, smooth=1e-6):
    """Sigmoid-head loss (4 channels, binary targets (B, 4, H, W)): BCE + per-image Dice.
    smooth must be tiny: with smooth=1.0 the model collapses to predicting nothing."""
    targets = targets.float()
    bce = F.binary_cross_entropy_with_logits(logits, targets)
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum(dim=(2, 3))
    dice = (2.0 * inter + smooth) / (probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3)) + smooth)
    return bce_weight * bce + dice_weight * (1.0 - dice).mean()