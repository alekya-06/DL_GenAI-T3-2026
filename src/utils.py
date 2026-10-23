from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

DEFECT_TYPES = ["defect_a", "defect_b", "defect_c", "defect_d"]


def rle_decode(rle, height: int, width: int) -> np.ndarray:
    """Decode a column-major RLE string into a binary mask."""
    mask = np.zeros(height * width, dtype=np.uint8)
    if not isinstance(rle, str) or not rle.strip():
        return mask.reshape((height, width), order="F")

    values = np.asarray(rle.split(), dtype=np.int64)
    starts = values[0::2] - 1
    lengths = values[1::2]
    ends = starts + lengths
    for start, end in zip(starts, ends):
        mask[start:end] = 1
    return mask.reshape((height, width), order="F")



def bce_dice_loss(
    logits,
    targets,
    class_weights=(2.0, 2.0, 1.0, 1.0),
    bce_weight=0.5,
    dice_weight=0.5,
    eps=1e-7,
):
    
    targets = targets.float()

    # Per-class BCE: (N, C, H, W) -> (C,)
    bce = F.binary_cross_entropy_with_logits(
        logits, targets, reduction="none"
    ).mean(dim=(0, 2, 3))

    # Per-class soft Dice loss
    probs = torch.sigmoid(logits)

    intersection = (probs * targets).sum(dim=(0, 2, 3))
    denominator = (probs.sum(dim=(0, 2, 3)) + targets.sum(dim=(0, 2, 3)))

    dice_loss = 1 - ((2 * intersection + eps) / (denominator + eps))

    weights = torch.as_tensor(
        class_weights,
        device=logits.device,
        dtype=logits.dtype,
    )

    weights = weights / weights.sum()

    total_loss = (
        weights * (
            bce_weight * bce
            + dice_weight * dice_loss
        )
    ).sum()

    return total_loss

@torch.no_grad()
def validate(model, loader, device, criterion=bce_dice_loss, threshold=0.5):
    """Run validation and return loss plus per-class foreground Dice."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    dice_sum = torch.zeros(4, dtype=torch.float32)
    dice_count = torch.zeros(4, dtype=torch.float32)

    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device).float()
        logits = model(images)
        loss = criterion(logits, masks)

        batch_size = images.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

        predictions = torch.sigmoid(logits) >= threshold
        targets = masks >= 0.5
        intersection = (predictions & targets).sum(dim=(-2, -1)).float()
        pred_area = predictions.sum(dim=(-2, -1)).float()
        target_area = targets.sum(dim=(-2, -1)).float()
        denominator = pred_area + target_area
        dice = (2 * intersection + 1e-7) / (denominator + 1e-7)

        # Match the original notebook's diagnostic: exclude empty/empty pairs.
        valid = denominator > 0
        dice_sum += (dice * valid).sum(dim=0).cpu()
        dice_count += valid.sum(dim=0).cpu()

    category_dice = dice_sum / dice_count.clamp(min=1)
    return {
        "val/loss": total_loss / max(total_samples, 1),
        "val/dice_a": category_dice[0].item(),
        "val/dice_b": category_dice[1].item(),
        "val/dice_c": category_dice[2].item(),
        "val/dice_d": category_dice[3].item(),
        "val/dice_mean": category_dice.mean().item(),
    }


def competition_score(probabilities, targets, thresholds=(0.5, 0.5, 0.5, 0.5),
                      return_details=True):
    """
    Compute the notebook's assumed competition metric from probabilities.

    Inputs have shape (N, C, H, W). This is a NumPy metric, not a trainable loss.
    """
    probabilities = np.asarray(probabilities)
    targets = np.asarray(targets)
    if probabilities.shape != targets.shape:
        raise ValueError(f"Shape mismatch: {probabilities.shape} vs {targets.shape}")
    if probabilities.ndim != 4:
        raise ValueError("Expected arrays shaped (N, C, H, W)")

    thresholds = np.asarray(thresholds, dtype=float)
    if thresholds.size != probabilities.shape[1]:
        raise ValueError("Provide one threshold per defect channel")

    predictions = probabilities >= thresholds[None, :, None, None]
    truth = targets.astype(bool)
    intersection = np.logical_and(predictions, truth).sum(axis=(-2, -1))
    pred_area = predictions.sum(axis=(-2, -1))
    true_area = truth.sum(axis=(-2, -1))
    nonempty = true_area > 0
    empty = ~nonempty

    dice_per_pair = 2.0 * intersection / np.maximum(pred_area + true_area, 1)
    dice_score = float(dice_per_pair[nonempty].mean()) if nonempty.any() else 0.0

    pixels_per_pair = probabilities.shape[-2] * probabilities.shape[-1]
    false_positive_fraction = pred_area / pixels_per_pair
    fp_score = float(1.0 - false_positive_fraction[empty].mean()) if empty.any() else 1.0
    empty_accuracy = float((pred_area[empty] == 0).mean()) if empty.any() else 1.0
    score = 0.70 * dice_score + 0.20 * fp_score + 0.10 * empty_accuracy

    if not return_details:
        return score
    return {
        "competition_score": score,
        "foreground_dice": dice_score,
        "false_positive_score": fp_score,
        "empty_accuracy": empty_accuracy,
        "nonempty_pairs": int(nonempty.sum()),
        "empty_pairs": int(empty.sum()),
    }


@torch.no_grad()
def collect_validation_probabilities(model, loader, device):
    """Collect sigmoid probabilities and masks as NumPy arrays."""
    model.eval()
    all_probs, all_targets = [], []
    for images, masks in loader:
        images = images.to(device)
        probs = torch.sigmoid(model(images)).cpu().numpy()
        all_probs.append(probs)
        all_targets.append(masks.numpy())
    return np.concatenate(all_probs, axis=0), np.concatenate(all_targets, axis=0)
