"""Model factory and checkpoint loading.

A model config (the `model:` block of a YAML file) looks like:

    model:
      name: smp            # smp | segformer
      mode: sigmoid        # sigmoid (4 channels) | softmax (background + 4 = 5 channels)
      arch: Unet           # smp only
      encoder: resnet34    # smp only
      encoder_weights: imagenet
      pretrained_name: nvidia/mit-b2   # segformer only
      input_scale: 1.0
      pretrained: true     # false = random initialisation (no ImageNet / Hub weights)
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import torch

from .smp_models import SmpSegmenter
from .segformer import SegFormerSegmenter


def build_model(cfg: dict, pretrained: bool = True):
    name = cfg["name"].lower()
    mode = cfg.get("mode", "sigmoid")
    num_classes = 5 if mode == "softmax" else 4
    scale = cfg.get("input_scale", 1.0)
    pretrained = pretrained and cfg.get("pretrained", True)   # `pretrained: false` = random init

    if name == "smp":
        weights = cfg.get("encoder_weights", "imagenet") if pretrained else None
        return SmpSegmenter(arch=cfg.get("arch", "Unet"), encoder=cfg.get("encoder", "resnet34"),
                            encoder_weights=weights, num_classes=num_classes, input_scale=scale)
    if name == "segformer":
        return SegFormerSegmenter(pretrained_name=cfg.get("pretrained_name", "nvidia/mit-b2"),
                                  mode=mode, input_scale=scale, pretrained=pretrained)
    raise ValueError(f"Unknown model name: {cfg['name']!r}")


def _resolve_checkpoint_path(path: Path) -> Path:
    """Kaggle Models unzips a .pth into a folder (data.pkl, data/, version). Rebuild it into a .pth."""
    if path.is_file():
        return path
    hits = list(path.rglob("data.pkl"))
    if not hits:
        raise FileNotFoundError(f"No checkpoint file or unzipped checkpoint folder at {path}")
    src = hits[0].parent
    rebuilt = Path("/tmp") / f"rebuilt_{src.name}.pth"
    with zipfile.ZipFile(rebuilt, "w", compression=zipfile.ZIP_STORED) as z:
        for p in sorted(src.rglob("*")):
            if p.is_file():
                z.write(p, arcname=f"archive/{p.relative_to(src).as_posix()}")
    return rebuilt


def extract_state_dict(checkpoint):
    for key in ("model_state_dict", "state_dict", "model"):
        if isinstance(checkpoint, dict) and key in checkpoint and isinstance(checkpoint[key], dict):
            return checkpoint[key]
    return checkpoint


def load_checkpoint(model: torch.nn.Module, path, map_location="cpu") -> dict:
    """Load weights into `model`; returns the raw checkpoint dict (epoch, score, ...).

    Handles the older checkpoints too: U-Net ResNet34 runs saved a bare `smp.Unet`
    state dict (keys 'encoder.*'), whereas the wrappers here store them under 'model.*'.
    """
    path = _resolve_checkpoint_path(Path(path))
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    state = extract_state_dict(checkpoint)
    expects_prefix = any(k.startswith("model.") for k in model.state_dict())
    has_prefix = any(k.startswith("model.") for k in state)
    if expects_prefix and not has_prefix:
        state = {f"model.{k}": v for k, v in state.items()}
    model.load_state_dict(state)
    return checkpoint if isinstance(checkpoint, dict) else {}


__all__ = ["build_model", "load_checkpoint", "extract_state_dict", "SmpSegmenter", "SegFormerSegmenter"]
