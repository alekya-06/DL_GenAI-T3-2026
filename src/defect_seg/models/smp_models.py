"""Encoder-decoder models from segmentation_models_pytorch (U-Net, U-Net++, FPN, ...).

Used for: U-Net ResNet34 (sigmoid, 4 channels) and U-Net EfficientNet-b3 (softmax, 5 channels).
"""

from __future__ import annotations

import segmentation_models_pytorch as smp
import torch.nn as nn
import torch.nn.functional as F


class SmpSegmenter(nn.Module):
    """Wraps any smp architecture and optionally upsamples the input by `input_scale`.

    Upscaling 128x800 -> 256x1600 (scale 2) gives the encoder more pixels for the
    small A/B defects; logits are resized back to the original size.
    """

    def __init__(self, arch: str = "Unet", encoder: str = "resnet34",
                 encoder_weights: str | None = "imagenet", num_classes: int = 4,
                 input_scale: float = 1.0, in_channels: int = 3):
        super().__init__()
        self.input_scale = float(input_scale)
        self.model = getattr(smp, arch)(
            encoder_name=encoder, encoder_weights=encoder_weights,
            in_channels=in_channels, classes=num_classes, activation=None,
        )

    def forward(self, x):
        out_size = x.shape[-2:]
        if self.input_scale != 1.0:
            x = F.interpolate(x, scale_factor=self.input_scale, mode="bilinear", align_corners=False)
        logits = self.model(x)
        if logits.shape[-2:] != out_size:
            logits = F.interpolate(logits, size=out_size, mode="bilinear", align_corners=False)
        return logits
