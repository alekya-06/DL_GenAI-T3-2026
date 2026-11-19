"""SegFormer (Mix Transformer encoder + all-MLP decoder) from Hugging Face transformers."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerConfig, SegformerForSemanticSegmentation

from .. import DEFECT_TYPES

SOFTMAX_ID2LABEL = {0: "background", **{i + 1: d for i, d in enumerate(DEFECT_TYPES)}}

# Architecture hyper-parameters of the public MiT encoders, so a model can be rebuilt for
# inference without downloading anything (Kaggle notebooks with internet off).
MIT_VARIANTS = {
    "nvidia/mit-b0": dict(depths=[2, 2, 2, 2], hidden_sizes=[32, 64, 160, 256], decoder_hidden_size=256),
    "nvidia/mit-b1": dict(depths=[2, 2, 2, 2], hidden_sizes=[64, 128, 320, 512], decoder_hidden_size=256),
    "nvidia/mit-b2": dict(depths=[3, 4, 6, 3], hidden_sizes=[64, 128, 320, 512], decoder_hidden_size=768),
    "nvidia/mit-b3": dict(depths=[3, 4, 18, 3], hidden_sizes=[64, 128, 320, 512], decoder_hidden_size=768),
}


class SegFormerSegmenter(nn.Module):
    """SegFormer with a sigmoid head (4 channels) or a softmax head (background + 4 = 5 channels).

    SegFormer outputs logits at 1/4 resolution; they are upsampled to the input size.
    `pretrained=False` builds the same architecture with random weights and no download
    (used at inference, where the checkpoint supplies the weights, and by the offline tests).
    """

    def __init__(self, pretrained_name: str = "nvidia/mit-b2", mode: str = "softmax",
                 input_scale: float = 1.0, pretrained: bool = True, sigmoid_bias_init: float = -4.6):
        super().__init__()
        assert mode in {"softmax", "sigmoid"}
        self.input_scale = float(input_scale)
        if mode == "softmax":
            label_kwargs = dict(num_labels=5, id2label=SOFTMAX_ID2LABEL,
                                label2id={v: k for k, v in SOFTMAX_ID2LABEL.items()})
        else:
            label_kwargs = dict(num_labels=4)

        if pretrained:
            self.model = SegformerForSemanticSegmentation.from_pretrained(
                pretrained_name, ignore_mismatched_sizes=True, **label_kwargs)
        else:
            if pretrained_name in MIT_VARIANTS:   # same architecture, random weights, no download
                config = SegformerConfig(**MIT_VARIANTS[pretrained_name], **label_kwargs)
            else:
                config = SegformerConfig.from_pretrained(pretrained_name, **label_kwargs)
            self.model = SegformerForSemanticSegmentation(config)

        if mode == "sigmoid":
            # Start with p(defect) ~= 0.01 everywhere so the model is not flooded with false positives.
            with torch.no_grad():
                self.model.decode_head.classifier.bias.fill_(sigmoid_bias_init)

    def forward(self, x):
        out_size = x.shape[-2:]
        if self.input_scale != 1.0:
            x = F.interpolate(x, scale_factor=self.input_scale, mode="bilinear", align_corners=False)
        logits = self.model(pixel_values=x).logits
        return F.interpolate(logits, size=out_size, mode="bilinear", align_corners=False)

