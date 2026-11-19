"""Fast sanity tests (CPU, no data, no downloads):  python -m pytest tests -q"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from defect_seg.data import rle_decode, rle_encode                      # noqa: E402
from defect_seg.losses import LOSSES, SOFTMAX_LOSSES, masks_to_class_ids  # noqa: E402
from defect_seg.metrics import logits_to_masks, pair_stats, score_from_pairs  # noqa: E402
from defect_seg.models import build_model                                # noqa: E402
from defect_seg.postprocess import remove_small_components               # noqa: E402

H, W = 128, 800


def test_rle_round_trip():
    rng = np.random.default_rng(0)
    m = (rng.random((H, W)) > 0.97).astype(np.uint8)
    assert (rle_decode(rle_encode(m), H, W) == m).all()
    assert rle_encode(np.zeros((H, W))) == ""
    assert rle_decode(float("nan"), H, W).sum() == 0


def test_rle_is_column_major():
    m = np.zeros((H, W), np.uint8)
    m[0:3, 0] = 1                       # first three pixels of the first column
    assert rle_encode(m) == "1 3"


def test_all_empty_prediction_scores_0_3():
    """Predicting nothing: FG Dice 0, FP score 1, empty accuracy 1 -> 0.2 + 0.1 = 0.3."""
    ta = np.array([[100, 0, 0, 0], [0, 0, 50, 0]])
    zeros = np.zeros_like(ta)
    s = score_from_pairs(zeros, ta, zeros, n_pixels=H * W)
    assert s["competition_score"] == pytest.approx(0.3)


def test_perfect_prediction_scores_1():
    ta = np.array([[100, 0, 0, 0], [0, 0, 50, 0]])
    s = score_from_pairs(ta, ta, ta, n_pixels=H * W)
    assert s["competition_score"] == pytest.approx(1.0)


def test_softmax_masks_are_exclusive():
    logits = torch.randn(2, 5, 16, 16)
    masks = logits_to_masks(logits, "softmax")
    assert masks.shape == (2, 4, 16, 16)
    assert int(masks.sum(dim=1).max()) <= 1


def test_class_ids_rejects_overlap():
    m = torch.zeros(1, 4, 4, 4)
    m[0, 0, 0, 0] = m[0, 1, 0, 0] = 1
    with pytest.raises(ValueError):
        masks_to_class_ids(m)


@pytest.mark.parametrize("name", sorted(LOSSES))
def test_losses_are_finite_and_differentiable(name):
    channels = 5 if name in SOFTMAX_LOSSES else 4
    logits = torch.randn(2, channels, 32, 32, requires_grad=True)
    masks = torch.zeros(2, 4, 32, 32)
    masks[0, 2, 5:10, 5:10] = 1
    loss = LOSSES[name](logits, masks)
    loss.backward()
    assert torch.isfinite(loss) and logits.grad is not None


def test_remove_small_components():
    m = np.zeros((20, 20), np.uint8)
    m[0:2, 0:2] = 1          # 4 px
    m[10:15, 10:15] = 1      # 25 px
    out = remove_small_components(m, 10)
    assert out[0:2, 0:2].sum() == 0 and out[10:15, 10:15].sum() == 25


@pytest.mark.parametrize("cfg,channels", [
    ({"name": "smp", "encoder": "resnet18", "mode": "sigmoid"}, 4),
    ({"name": "smp", "encoder": "resnet18", "mode": "softmax", "input_scale": 2.0}, 5),
    ({"name": "segformer", "pretrained_name": "nvidia/mit-b0", "mode": "softmax"}, 5),
])
def test_models_keep_input_resolution(cfg, channels):
    model = build_model(cfg, pretrained=False).eval()
    with torch.no_grad():
        out = model(torch.zeros(1, 3, H, W))
    assert out.shape == (1, channels, H, W)


def test_pair_stats_shapes():
    pred = torch.zeros(3, 4, 8, 8, dtype=torch.bool)
    tgt = torch.zeros(3, 4, 8, 8)
    pa, ta, it = pair_stats(pred, tgt)
    assert pa.shape == ta.shape == it.shape == (3, 4)
