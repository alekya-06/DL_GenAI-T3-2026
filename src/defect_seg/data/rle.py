"""Column-major (Fortran order) run-length encoding used by the competition."""

from __future__ import annotations

import numpy as np


def rle_decode(rle, height: int, width: int) -> np.ndarray:
    """Decode an RLE string into a (height, width) uint8 mask. Empty/NaN -> all zeros."""
    mask = np.zeros(height * width, dtype=np.uint8)
    if not isinstance(rle, str) or not rle.strip():
        return mask.reshape((height, width), order="F")

    values = np.asarray(rle.split(), dtype=np.int64)
    starts = values[0::2] - 1          # RLE positions are 1-indexed
    lengths = values[1::2]
    for start, length in zip(starts, lengths):
        mask[start:start + length] = 1
    return mask.reshape((height, width), order="F")


def rle_encode(mask: np.ndarray) -> str:
    """Encode a binary mask as column-major RLE. Returns "" for an empty mask."""
    pixels = np.asarray(mask, dtype=np.uint8).flatten(order="F")
    if not pixels.any():
        return ""
    pixels = np.concatenate(([0], pixels, [0]))
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(map(str, runs))
