"""Turning probability maps into final masks: thresholds, small-component removal, ensembling."""

from __future__ import annotations

import cv2
import numpy as np
import torch

from . import DEFECT_TYPES
from .metrics import score_from_pairs


# ----------------------------------------------------------------------------- component filtering
def remove_small_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    """Drop 8-connected components smaller than `min_area` pixels (kills speckle false positives)."""
    if min_area <= 0 or not mask.any():
        return mask
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return keep[labels].astype(np.uint8)


def apply_min_area(masks: np.ndarray, min_areas) -> np.ndarray:
    """masks (4, H, W); min_areas: int or one int per class."""
    min_areas = [min_areas] * masks.shape[0] if np.isscalar(min_areas) else list(min_areas)
    return np.stack([remove_small_components(m, a) for m, a in zip(masks, min_areas)])


# ----------------------------------------------------------------------------- threshold tuning
@torch.no_grad()
def threshold_grid_stats(prob_batches, grid):
    """Accumulate pair stats for every candidate threshold without storing probability maps.

    prob_batches yields (probs (N,4,H,W) tensor, masks (N,4,H,W) tensor).
    Returns pa (N,4,K), ta (N,4), it (N,4,K) for K = len(grid)."""
    grid_t = None
    pa_all, ta_all, it_all = [], [], []
    for probs, masks in prob_batches:
        if grid_t is None:
            grid_t = torch.as_tensor(grid, dtype=probs.dtype, device=probs.device).view(1, 1, -1, 1, 1)
        pred = probs.unsqueeze(2) >= grid_t                      # (N,4,K,H,W)
        tgt = (masks >= 0.5).unsqueeze(2)
        pa_all.append(pred.sum(dim=(3, 4)).cpu().numpy())
        it_all.append((pred & tgt).sum(dim=(3, 4)).cpu().numpy())
        ta_all.append((masks >= 0.5).sum(dim=(2, 3)).cpu().numpy())
    return np.concatenate(pa_all), np.concatenate(ta_all), np.concatenate(it_all)


def tune_thresholds(pa, ta, it, grid, n_pixels, rounds: int = 2, start=0.5):
    """Coordinate ascent over per-class thresholds on precomputed grid stats.
    Returns (best thresholds list, best score, start score)."""
    grid = np.asarray(grid, dtype=float)
    idx = [int(np.argmin(np.abs(grid - start)))] * pa.shape[1]

    def score(ix):
        p = np.stack([pa[:, c, ix[c]] for c in range(pa.shape[1])], axis=1)
        i = np.stack([it[:, c, ix[c]] for c in range(pa.shape[1])], axis=1)
        return score_from_pairs(p, ta, i, n_pixels)["competition_score"]

    start_score = best = score(idx)
    for _ in range(rounds):
        changed = False
        for c in range(pa.shape[1]):
            for k in range(len(grid)):
                trial = idx.copy(); trial[c] = k
                s = score(trial)
                if s > best + 1e-9:
                    best, idx, changed = s, trial, True
        print("thresholds", {d: round(float(grid[i]), 3) for d, i in zip(DEFECT_TYPES, idx)}, f"score={best:.5f}")
        if not changed:
            break
    return [float(grid[i]) for i in idx], best, start_score


# ----------------------------------------------------------------------------- ensembling
def blend(group_probs: dict, group_weights: dict) -> torch.Tensor:
    """Weighted sum of per-group (4, H, W) defect probabilities; weights are normalised."""
    total = sum(group_weights[g] for g in group_probs)
    return sum(group_weights[g] * p for g, p in group_probs.items()) / total


def exclusive_masks(probs: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """Keep at most one defect per pixel: the above-threshold class with the highest probability."""
    scored = torch.where(masks, probs, torch.full_like(probs, -1.0))
    winner = scored.argmax(dim=0)
    return masks & (winner.unsqueeze(0) == torch.arange(probs.shape[0], device=probs.device).view(-1, 1, 1))
